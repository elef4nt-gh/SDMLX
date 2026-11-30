"""Explicit, package-only LTX-2.5 Lab bridge; never imports its MLX runtime here."""
from __future__ import annotations

import json
import atexit
import functools
from contextlib import contextmanager
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import threading

PACKAGE_FORMAT = "sdmlx-ltx25-lab-v1"
COMMUNITY_PACKAGE_FORMAT = "sdmlx-ltx25-community-v1"
SOURCE_REPO = "dgrauet/ltx-2.5-mlx-q8"
SOURCE_REVISION = "746ca9aacb697d2c739f544d68b584214dedcc75"
RUNTIME_COMMIT = "b2b813df18a58dcd11c7d38df399cb92cdc7f395"
RESIDENCY_CONTRACT = "resident-dit-one-prompt-v1"


def runtime_python():
    """Use the Suite-owned isolated runtime, with an explicit expert override."""
    override = os.environ.get("SDMLX_LTX25_PYTHON")
    return Path(override).expanduser() if override else Path(__file__).resolve().parent / ".venv-ltx25" / "bin" / "python3"


# Pinned Hub inventory; only Distilled + Conv, not the unused Dev/DFR/DiffVAE.
SOURCE_FILES = {
    "LICENSE": 34441, "README.md": 2410,
    "audio_vae.safetensors": 106510732,
    "chat_template.jinja": 17466, "connector.safetensors": 4032375032,
    "embedded_config.json": 2557, "generation_config.json": 255,
    "processor_config.json": 1382, "quantize_config.json": 213,
    "spatial_upscaler_x2_v1_0.safetensors": 995745336,
    "spatial_upscaler_x2_v1_0_config.json": 275, "split_model.json": 1028,
    "text_encoder.safetensors": 16013053557,
    "text_encoder_config.json": 4377, "tokenizer.json": 32169626,
    "tokenizer_config.json": 2749,
    "transformer-distilled.safetensors": 20595222296,
    "vae_decoder_conv.safetensors": 814351176,
    "vae_encoder_conv.safetensors": 637887026,
    "vocoder.safetensors": 258315824,
}


def read_json(path):
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"LTX-2.5 requires a JSON object: {path}")
    return result


def is_package(manifest):
    return isinstance(manifest, dict) and manifest.get("package_format") in {PACKAGE_FORMAT, COMMUNITY_PACKAGE_FORMAT}


def inspect_payload(path):
    root = Path(path).expanduser().resolve()
    for name, size in SOURCE_FILES.items():
        file = root / name
        if not file.is_file() or file.stat().st_size != size:
            raise ValueError(f"LTX-2.5 Lab: missing or non-pinned file {name} in {root}")
    config = read_json(root / "embedded_config.json")
    transformer = config.get("transformer", config)
    if config.get("model_version") != "2.5.0" or transformer.get("ff_bias") is not False or transformer.get("num_layers") != 48:
        raise ValueError("LTX-2.5 Lab requires the explicit biasless 48-block transformer config.")
    split = read_json(root / "split_model.json")
    if split.get("recipe") != "ltx-2.5" or split.get("source") != "Lightricks/LTX-2.5":
        raise ValueError("LTX-2.5 Lab requires the verified split-component source contract.")
    if (root / "transformer.safetensors").exists():
        raise ValueError("Ambiguous generic transformer would override the pinned Distilled file.")
    text = read_json(root / "text_encoder_config.json")
    if text.get("gemma_version") != "gemma4-12b-ltx-v1" or text.get("text_config", {}).get("num_hidden_layers") != 48:
        raise ValueError("LTX-2.5 Lab requires the LTX-specific 48-layer Gemma4 tower.")
    quant = read_json(root / "quantize_config.json").get("quantization", {})
    if quant.get("bits") != 8 or quant.get("group_size") != 64:
        raise ValueError("LTX-2.5 Lab requires the pinned MLX Q8/group64 pack.")
    return root


def inspect_package(path):
    root = Path(path).expanduser().resolve()
    manifest = read_json(root / "manifest.json")
    if manifest.get("package_format") == COMMUNITY_PACKAGE_FORMAT:
        from .ltx25_community import inspect_package as inspect_community
        return inspect_community(root)
    if not is_package(manifest) or manifest.get("source") != {
        "repo_id": SOURCE_REPO, "revision": SOURCE_REVISION,
    } or manifest.get("runtime_commit") != RUNTIME_COMMIT:
        raise ValueError("LTX-2.5 Lab requires its pinned, explicitly installed package.")
    if manifest.get("variant") != "distilled" or manifest.get("video_decoder") != "conv":
        raise ValueError("LTX-2.5 Lab currently implements only native Distilled + ConvVAE.")
    return inspect_payload(root)


def package_handles(path, preload=False):
    root = inspect_package(path)
    if preload:
        raise ValueError("LTX-2.5 Lab uses a low-memory worker; disable preload.")
    common = {
        "model_family": "ltx2", "type": "ltx2", "model_version": "2.5",
        "backend": "ltx25-lab-worker", "model_dir": str(root),
        "runtime_commit": RUNTIME_COMMIT,
    }
    model = {**common, "pipeline_contract": read_json(root / "manifest.json").get("profile", "ltx25_lab_native_distilled"), "loras": []}
    from .ltx25_community import WORKFLOW_PROFILE
    if model["pipeline_contract"] == WORKFLOW_PROFILE:
        model["variant"] = "unclassified"
    return (
        model,
        {**common, "external_text_encoder_required": True},
        {**common, "codec_contract": "ltx25_conv_audio_video"},
    )


def clip_handle(path):
    root = inspect_package(path)
    return {
        "model_family": "ltx2", "type": "ltx2", "model_version": "2.5",
        "gemma_model_id": str(root), "text_encoder_architecture": "gemma4-ltx",
        "cache_key": (PACKAGE_FORMAT, SOURCE_REVISION, str(root)),
    }


def encoder_options(root):
    root = Path(root)
    options = {}
    if root.is_dir():
        for manifest_path in root.rglob("*.sdmlx/manifest.json"):
            if any(part.startswith(".") for part in manifest_path.relative_to(root).parts):
                continue
            try:
                if is_package(read_json(manifest_path)):
                    path = inspect_package(manifest_path.parent)
                    options[f"sdmlx/{path.relative_to(root.resolve()).as_posix()} [Gemma4 LTX-2.5 Lab]"] = str(path)
            except (OSError, ValueError):
                continue
    return options


def build_request(model, positive, negative, latent, vae, seed, sampling_mode):
    if not all(isinstance(value, dict) and value.get("model_family") == "ltx2" for value in (model, positive, negative, latent, vae)):
        raise ValueError("LTX-2.5 Lab requires matching LTX handles on every input.")
    from .ltx25_community import PROFILE, WORKFLOW_PROFILE
    if model.get("pipeline_contract") not in {"ltx25_lab_native_distilled", PROFILE, WORKFLOW_PROFILE}:
        raise ValueError("LTX-2.5 Lab requires its native Distilled model handle.")
    root = inspect_package(model.get("model_dir", ""))
    manifest = read_json(root / "manifest.json")
    profile = manifest.get("profile", "ltx25_lab_native_distilled")
    if model.get("pipeline_contract") != profile:
        raise ValueError("LTX25 handle does not match the package sampling profile.")
    if sampling_mode != "model standard" or model.get("runtime_dmd"):
        raise ValueError("LTX-2.5 Lab: only model standard, native 8+3, no DMD.")
    from .ltx25_lora import validate_entries
    loras = validate_entries(model.get("loras") or [])
    if vae.get("model_version") != "2.5" or vae.get("codec_contract") != "ltx25_conv_audio_video" or Path(vae.get("model_dir", "")).resolve() != root:
        raise ValueError("LTX-2.5 requires the matching package-local Conv/audio codec.")
    clip = positive.get("clip") or {}
    if clip.get("model_version") != "2.5" or clip.get("text_encoder_architecture") != "gemma4-ltx" or Path(clip.get("gemma_model_id", "")).resolve() != root:
        raise ValueError("Select this LTX-2.5 package's Gemma4 in SDMLX CLIP Loader (type=ltx2).")
    if str(negative.get("text", "")).strip():
        raise ValueError("LTX-2.5 Distilled has no CFG: leave the negative prompt empty.")
    if latent.get("model_family") != "ltx2" or latent.get("pipeline_contract") != "native_distilled" or latent.get("keyframes"):
        raise ValueError("Use standard LTX-2 Conditioning, not keyframe interpolation, for the 2.5 Lab.")
    width, height, frames = (int(latent[k]) for k in ("width", "height", "frames"))
    fps, strength = float(latent["frame_rate"]), float(latent["image_strength"])
    if min(width, height) < 64 or width % 64 or height % 64 or frames < 9 or (frames-1) % 8:
        raise ValueError("LTX-2.5 two-stage geometry requires a 64-grid and 8k+1 frames.")
    if not math.isfinite(fps) or not 1 <= fps <= 120 or not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Invalid frame rate or image strength.")
    request = dict(model_dir=str(root), prompt=str(positive.get("text", "")), width=width,
                height=height, frames=frames, frame_rate=fps, image_strength=strength,
                seed=int(seed), runtime_commit=RUNTIME_COMMIT,
                source_revision=manifest["source_sha256"] if profile in {PROFILE, WORKFLOW_PROFILE} else SOURCE_REVISION,
                pipeline_contract="ltx25_lab_native_distilled" if profile == WORKFLOW_PROFILE else profile, stage_steps=[8, 3],
                cfg=False, stg=False, video_decoder="conv", low_memory=True,
                low_ram_streaming=False, teacache=False, loras=loras, previews=False)
    if profile == WORKFLOW_PROFILE:
        request.update(source_pipeline_contract=profile, source_variant="unclassified")
    if profile == PROFILE:
        from .ltx25_redgraft import REFERENCE
        request["redgraft_reference"] = REFERENCE
        request["stage_samplers"] = ["euler", "euler"]
    return request


@contextmanager
def artifact_directory():
    import folder_paths
    parent = Path(folder_paths.get_output_directory()) / "LTX25Lab"
    parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    try:
        yield str(root)
    finally:
        # Deliberately retain raw arrays, exact request and worker log for Lab QA.
        print(f"LTX-2.5 Lab artifacts retained: {root}")


def package_identity(root):
    """Invalidate residency on replacement, not just on a changed menu name."""
    manifest = read_json(Path(root) / "manifest.json")
    files = manifest["files"] if manifest.get("package_format") == COMMUNITY_PACKAGE_FORMAT else SOURCE_FILES
    return [(name, *(getattr((Path(root) / name).stat(), field) for field in
                      ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")))
            for name in sorted([*files, "manifest.json"])]


class ResidentWorker:
    """One serialized, parent-owned process. No network listener or daemon."""
    def __init__(self):
        self.lock = threading.RLock()
        self.process = None
        self.key = None
        self.log = None

    def stop(self):
        with self.lock:
            proc = self.process
            self.process, self.key = None, None
            if proc is not None:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=10)
                if proc.stdin is not None:
                    proc.stdin.close()
            if self.log is not None:
                self.log.close()
                self.log = None

    def run(self, python, request_path, env, check_interrupt):
        root = request_path.parent
        request = read_json(request_path)
        script = Path(__file__).with_name("ltx25_worker.py")
        key = (str(python.resolve()), script.stat().st_mtime_ns,
               request["model_dir"], request["package_identity"], request.get("loras", []), RUNTIME_COMMIT)
        with self.lock:
            try:
                check_interrupt()
                if self.key != key or self.process is None or self.process.poll() is not None:
                    self.stop()
                    self.log = (root / "worker-bootstrap.log").open("w")
                    self.process = subprocess.Popen(
                        [str(python), "-I", str(script), "--resident"], env=env,
                        stdin=subprocess.PIPE, stdout=self.log, stderr=subprocess.STDOUT,
                        text=True, bufsize=1,
                    )
                    self.key = key
                self.process.stdin.write(json.dumps(str(request_path)) + "\n")
                self.process.stdin.flush()
                status = root / "worker-result.json"
                while not status.is_file():
                    check_interrupt()
                    if self.process.poll() is not None:
                        raise RuntimeError("LTX-2.5 resident worker exited; see retained worker logs.")
                    time.sleep(0.2)
                result = read_json(status)
                if not result.get("ok"):
                    raise RuntimeError(f"LTX-2.5 worker failed: {result.get('error')}")
            except BaseException:
                self.stop()
                raise
            finally:
                if (root / "worker.log").is_file():
                    print((root / "worker.log").read_text())


_WORKER = ResidentWorker()
atexit.register(_WORKER.stop)
_ORIGINAL_UNLOAD = None


def reusable_graph(prompt):
    """Conservative residency decision, never model-family detection/routing.

    Unknown/mixed graphs relinquish the Lab model before execution. The real
    sampler still validates the resolved package and its full stat identity.
    """
    allowed = {"SDMLX_Loader", "SDMLX_CheckpointLoader", "SDMLX_CLIPLoader", "SDMLX_CLIPTextEncode",
               "SDMLX_LTX2Conditioning", "SDMLXLTX2Sampler", "CreateVideo",
               "SaveVideo", "LoadImage", "PreviewImage", "SaveImage",
               "SDMLX_LoraLoader", "SDMLX_MultiLoraLoader"}
    return bool(prompt) and any(n.get("class_type") == "SDMLXLTX2Sampler" for n in prompt.values()) and all(
        n.get("class_type") in allowed for n in prompt.values())


def install_lifecycle_hooks():
    """Lazy scoped lifecycle integration; original Comfy methods always run."""
    global _ORIGINAL_UNLOAD
    if _ORIGINAL_UNLOAD is not None:
        return
    import comfy.model_management as mm
    import execution
    original_execute = execution.PromptExecutor.execute_async
    original_unload = mm.unload_all_models

    @functools.wraps(original_execute)
    async def execute(executor, prompt, *args, **kwargs):
        if not reusable_graph(prompt):
            _WORKER.stop()
        return await original_execute(executor, prompt, *args, **kwargs)

    @functools.wraps(original_unload)
    def unload(*args, **kwargs):
        _WORKER.stop()
        return original_unload(*args, **kwargs)

    execution.PromptExecutor.execute_async = execute
    mm.unload_all_models = unload
    _ORIGINAL_UNLOAD = original_unload


def run_pipeline(model, positive, negative, latent, vae, seed, sampling_mode):
    try:
        return _run_pipeline(model, positive, negative, latent, vae, seed, sampling_mode)
    except BaseException:
        # Also cover image preparation and raw-output validation failures.
        _WORKER.stop()
        raise


def _run_pipeline(model, positive, negative, latent, vae, seed, sampling_mode):
    import numpy as np
    import torch
    from PIL import Image
    import comfy.model_management as mm

    request = build_request(model, positive, negative, latent, vae, seed, sampling_mode)
    python = runtime_python()
    if not python.is_file():
        raise RuntimeError(f"LTX-2.5 runtime is not installed: {python}. Run the SDMLX LTX-2.5 runtime setup.")
    install_lifecycle_hooks()
    mm.throw_exception_if_processing_interrupted()
    # Do not invoke our external-unload hook for the next LTX25 request.
    _ORIGINAL_UNLOAD()
    mm.soft_empty_cache()
    with artifact_directory() as temp:
        root = Path(temp)
        reference = latent.get("image")
        if reference is not None:
            array = reference.detach().cpu().numpy() if hasattr(reference, "detach") else np.asarray(reference)
            if array.ndim != 4 or array.shape[0] != 1 or array.shape[-1] != 3 or not np.isfinite(array).all():
                raise ValueError("LTX-2.5 I2V requires exactly one finite RGB IMAGE.")
            image_path = root / "reference.png"
            Image.fromarray((np.clip(array[0], 0, 1)*255).round().astype(np.uint8)).save(image_path)
            request["image"] = str(image_path)
            if request["pipeline_contract"] == "ltx25_redgraft_reference_v1":
                from .ltx25_i2v import prepare_images
                request["redgraft_i2v"] = prepare_images(array, request["width"], request["height"], root)
        request_path = root / "request.json"
        request.update(residency_contract=RESIDENCY_CONTRACT,
                       package_identity=package_identity(request["model_dir"]))
        request_path.write_text(json.dumps(request), encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"} and not k.startswith("LTX2_")}
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
        _WORKER.run(python, request_path, env, mm.throw_exception_if_processing_interrupted)
        frames = np.load(root / "frames.npy", allow_pickle=False)
        audio = np.load(root / "audio.npy", allow_pickle=False)
        if frames.shape != (request["frames"], request["height"], request["width"], 3) or not np.isfinite(frames).all():
            raise RuntimeError("LTX-2.5 returned invalid/nonfinite video frames.")
        if audio.ndim != 3 or audio.shape[:2] != (1, 2) or not audio.shape[2] or not np.isfinite(audio).all():
            raise RuntimeError("LTX-2.5 returned invalid/nonfinite stereo audio.")
        result = {**latent, "model_version": "2.5", "runtime_commit": RUNTIME_COMMIT, "seed": int(seed),
                  "source_pipeline_contract": model["pipeline_contract"],
                  "video_latent": np.load(root / "video_latent.npy", allow_pickle=False),
                  "audio_latent": np.load(root / "audio_latent.npy", allow_pickle=False)}
        return torch.from_numpy(frames), {"waveform": torch.from_numpy(audio), "sample_rate": 48000}, result
