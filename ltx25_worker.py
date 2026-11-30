"""Private isolated worker for the existing Suite LTX sampler. No Comfy imports."""
from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import threading
import traceback
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone


def reference_tokenize(tokenizer, text, max_length=1024):
    """Official LTXGemmaTokenizer semantics, without a Torch dependency.

    The pinned MLX wrapper omits BOS and truncates from the left. The real
    2.5 tokenizer adds no BOS itself. Keep this explicit Lab adapter until
    upstream mirrors official tokenizer.py; do not alter Gemma3/2.3.
    """
    bos = tokenizer.bos_token_id
    if bos is None:
        raise ValueError("LTX Gemma4 tokenizer is missing bos_token_id.")
    ids = list(tokenizer(text.strip(), padding=False, truncation=True, max_length=max_length)["input_ids"])
    if not ids or ids[0] != bos:
        ids = [bos, *ids][:max_length]
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    count = max_length - len(ids)
    return [pad] * count + ids, [0] * count + [1] * len(ids)


def install_tokenizer_adapter():
    import mlx.core as mx
    from ltx_core_mlx.text_encoders.gemma.encoders.gemma4_encoder import Gemma4TextEncoder

    def tokenize(self, text, max_length=1024):
        if self.tokenizer is None:
            raise RuntimeError("Gemma4 tokenizer is not loaded.")
        ids, mask = reference_tokenize(self.tokenizer, text, max_length)
        return mx.array([ids]), mx.array([mask])

    Gemma4TextEncoder.tokenize = tokenize


def verify_runtime(commit):
    # Wheel provenance must point at our exact retained source checkout.
    import importlib.util
    spec = importlib.util.spec_from_file_location("_sdmlx_ltx25_runtime_source", Path(__file__).with_name("ltx25_runtime_source.py"))
    managed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(managed)
    for name in ("ltx-core-mlx", "ltx-pipelines-mlx"):
        dist = importlib.metadata.distribution(name)
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
        from urllib.parse import unquote, urlparse
        source = Path(unquote(urlparse(direct.get("url", "")).path))
        if dist.version != "0.15.12":
            raise RuntimeError("LTX-2.5 worker runtime is not the pinned Lab build.")
        expected = managed.ROOT / "packages" / name
        if source.resolve() == expected.resolve():
            managed.verify_source(commit=commit)
        else:
            actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
            if actual != commit:
                raise RuntimeError("LTX-2.5 worker runtime is not the pinned Lab build.")
            if subprocess.check_output(["git", "-C", str(source), "diff", "HEAD", "--", "src"], text=True):
                raise RuntimeError("LTX-2.5 source checkout has unrecorded changes.")
        for original in (source / "src").rglob("*.py"):
            installed = Path(dist.locate_file(original.relative_to(source / "src")))
            if not installed.is_file() or installed.read_bytes() != original.read_bytes():
                raise RuntimeError(f"LTX-2.5 installed runtime differs from pinned source: {original.name}")


class PromptCache:
    """One exact-text entry, scoped to one immutable package/pipeline identity.

    Defer load until encode so a hit never materializes Gemma. Keep only
    evaluated embeddings; the upstream low-memory free still drops Gemma.
    """
    def __init__(self, encoder, materialize):
        self.encoder = encoder
        self.materialize = materialize
        self.text = None
        self.embeddings = None
        self.hit = False

    def load(self):
        pass

    def __getattr__(self, name):
        return getattr(self.encoder, name)

    def encode(self, text):
        self.hit = self.embeddings is not None and self.text == text
        if not self.hit:
            self.text, self.embeddings = None, None
            self.encoder.load()
            embeddings = self.encoder.encode(text)
            self.materialize(*embeddings)
            self.text, self.embeddings = text, embeddings
        return self.embeddings

    def free(self):
        self.encoder.free()


def execute(request, output, session=None):
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    import mlx.core as mx
    import numpy as np
    from ltx_core_mlx.utils.memory import aggressive_cleanup
    from ltx_core_mlx.model.video_vae.video_vae import _compute_decode_tiling
    from ltx_pipelines_mlx.distilled import DistilledPipeline
    from ltx_pipelines_mlx.utils.args import ImageConditioningInput

    resident = session is not None
    identity = (request["model_dir"], request["runtime_commit"], request.get("package_identity"), request.get("loras", []))
    reused = resident and session.get("identity") == identity and session.get("pipeline") is not None
    if reused:
        pipeline = session["pipeline"]
    else:
        if resident and session:
            raise RuntimeError("Package changed inside resident worker; restart required.")
        verify_runtime(request["runtime_commit"])
        install_tokenizer_adapter()
        pipeline = DistilledPipeline(request["model_dir"], low_memory=True, low_ram_streaming=False)
        if not pipeline._is_25:
            raise RuntimeError("Worker refused a non-2.5 transformer config.")
        pipeline.video_decoder = "conv"
        if request.get("pipeline_contract") == "ltx25_redgraft_reference_v1":
            import types
            from importlib import import_module
            package_name = "_sdmlx_ltx25_worker_support"
            if package_name not in sys.modules:
                package = types.ModuleType(package_name)
                package.__path__ = [str(Path(__file__).parent)]
                sys.modules[package_name] = package
            import_module(package_name + ".ltx25_redgraft").configure(pipeline)
        if request.get("loras"):
            # Import only stateless sibling helpers, without Suite __init__ or
            # activating the 2.3 vendor namespace inside this pinned worker.
            from importlib import import_module
            import types
            package_name = "_sdmlx_ltx25_worker_support"
            if package_name not in sys.modules:
                package = types.ModuleType(package_name)
                package.__path__ = [str(Path(__file__).parent)]
                sys.modules[package_name] = package
            support = import_module(package_name + ".ltx25_lora")
            support.configure_runtime_loras(pipeline, request["loras"])
        if resident:
            pipeline.prompt_encoder = PromptCache(pipeline.prompt_encoder, mx.eval)
            session.update(identity=identity, pipeline=pipeline)
    # Upstream low_memory frees encoder/upscaler but leaves _loaded=True.
    # Re-enter its load guard for those components; it skips the resident DiT.
    pipeline._loaded = False
    mx.reset_peak_memory()
    print(f"LTX25 residency: model_reused={reused}, pid={os.getpid()}", flush=True)
    images = None
    redgraft = request.get("pipeline_contract") == "ltx25_redgraft_reference_v1"
    if redgraft:
        from importlib import import_module
        profile = import_module("_sdmlx_ltx25_worker_support.ltx25_redgraft")
        if request.get("redgraft_reference") != profile.REFERENCE:
            raise ValueError("Redgraft parent/worker reference revision mismatch; restart Comfy.")
        i2v = request.get("redgraft_i2v")
        if request.get("image") and not i2v:
            raise ValueError("Redgraft I2V requires its prepared two-stage image contract.")
        if i2v and i2v.get("contract") != import_module("_sdmlx_ltx25_worker_support.ltx25_i2v").CONTRACT:
            raise ValueError("Unknown Redgraft I2V preparation contract.")
        pipeline._redgraft_i2v = {**i2v, "strength": request["image_strength"]} if i2v else None
        pipeline._redgraft_anchor = None
    if request.get("image") and not redgraft:
        # Match the existing Suite's scoped CRF helper without changing global PATH.
        import imageio_ffmpeg
        from ltx_pipelines_mlx.utils import media_io
        media_io.find_ffmpeg = imageio_ffmpeg.get_ffmpeg_exe
        images = [ImageConditioningInput(path=request["image"], frame_idx=0, strength=request["image_strength"])]
    video, audio = pipeline.generate_two_stage(
        request["prompt"], height=request["height"], width=request["width"],
        num_frames=request["frames"], frame_rate=request["frame_rate"],
        seed=request["seed"], images=images,
    )
    mx.eval(video, audio)
    anchor_error = None
    if redgraft and pipeline._redgraft_i2v:
        actual_anchor = video[:, :, :1].transpose(0, 2, 3, 4, 1).reshape(1, -1, 128)
        anchor_error = float(mx.max(mx.abs(actual_anchor - pipeline._redgraft_anchor)).item())
        if anchor_error != 0:
            raise RuntimeError(f"Redgraft full-strength final anchor drift: {anchor_error}")
        pipeline._redgraft_i2v = None
        pipeline._redgraft_anchor = None
    generated_at = time.perf_counter()
    for name, value in (("video_latent", video), ("audio_latent", audio)):
        array = np.array(value.astype(mx.float32))
        if not np.isfinite(array).all():
            raise RuntimeError(f"Nonfinite {name} before decode")
        np.save(output / f"{name}.npy", array, allow_pickle=False)
    if not resident:
        pipeline.dit = None
    pipeline.vae_encoder = None
    pipeline.upsampler = None
    pipeline.prompt_encoder.free()
    aggressive_cleanup()
    waveform = pipeline.audio_decoder_block(audio)
    mx.eval(waveform)
    np.save(output / "audio.npy", np.array(waveform.astype(mx.float32)), allow_pickle=False)
    del waveform
    pipeline.audio_decoder_block.free()
    decoder = pipeline.video_decoder_block.load()
    tiling = _compute_decode_tiling(video.shape, frame_rate=request["frame_rate"])
    frames = np.lib.format.open_memmap(output / "frames.npy", mode="w+", dtype=np.float32,
                                     shape=(request["frames"], request["height"], request["width"], 3))
    cursor = 0
    for chunk in decoder.tiled_decode(video, tiling_config=tiling):
        mx.eval(chunk)
        array = np.array(chunk.astype(mx.float32))
        if not np.isfinite(array).all():
            raise RuntimeError("Nonfinite ConvVAE output")
        array = np.clip((array[0].transpose(1, 2, 3, 0)+1)*0.5, 0, 1)
        frames[cursor:cursor+len(array)] = array
        cursor += len(array)
    if cursor != request["frames"]:
        raise RuntimeError(f"Decoded {cursor} frames, expected {request['frames']}")
    frames.flush()
    pipeline.video_decoder_block.free()
    del decoder, chunk, video, audio
    aggressive_cleanup()
    metrics = {
        "redgraft_reference": request.get("redgraft_reference"),
        "stage_samplers": request.get("stage_samplers"),
        "i2v_contract": (request.get("redgraft_i2v") or {}).get("contract"),
        "i2v_final_anchor_max_abs": anchor_error,
        "pipeline_contract": request.get("pipeline_contract", "ltx25_lab_native_distilled"),
        "started_at": started_at,
        "runtime_commit": request["runtime_commit"],
        "tokenizer_adapter": "official-bos-right-truncation-v1",
        "residency_contract": "resident-dit-one-prompt-v1" if resident else "one-shot",
        "worker_pid": os.getpid(), "model_reused": reused,
        "prompt_cache_hit": bool(resident and pipeline.prompt_encoder.hit),
        "loras": [{"path": e["path"], "sha256": e["sha256"], "strength": e["strength"],
                   "targets": e["mapped_target_count"]} for e in request.get("loras", [])],
        "generate_including_load_seconds": generated_at - started,
        "decode_and_raw_save_seconds": time.perf_counter() - generated_at,
        "worker_total_seconds": time.perf_counter() - started,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "retained_mlx_bytes": mx.get_active_memory(),
        "video_shape": list(frames.shape), "sample_rate": 48000,
        "dependencies": {name: importlib.metadata.version(name) for name in
                         ("mlx", "mlx-arsenal", "mlx-lm", "transformers", "numpy", "ltx-core-mlx", "ltx-pipelines-mlx")},
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)


def serve():
    # A hard parent crash must not leave a ~20GB orphan holding Metal memory.
    parent = os.getppid()
    def watch_parent():
        while os.getppid() == parent:
            time.sleep(1)
        os._exit(0)
    threading.Thread(target=watch_parent, daemon=True).start()
    session = {}
    for line in sys.stdin:
        path = Path(json.loads(line)).resolve()
        with (path.parent / "worker.log").open("w", buffering=1) as log:
            with redirect_stdout(log), redirect_stderr(log):
                try:
                    execute(json.loads(path.read_text()), path.parent, session)
                    result = {"ok": True}
                except Exception as exc:
                    traceback.print_exc()
                    result = {"ok": False, "error": str(exc)}
        pending = path.parent / "worker-result.partial.json"
        pending.write_text(json.dumps(result))
        pending.replace(path.parent / "worker-result.json")
        if not result["ok"]:
            return


if __name__ == "__main__":
    if sys.argv[1] == "--resident":
        serve()
    else:
        path = Path(sys.argv[1]).resolve()
        execute(json.loads(path.read_text()), path.parent)
