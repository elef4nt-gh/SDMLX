"""Isolated MLX execution of pinned Best-FaceID recipes and explicit experiments.

Ordinary LTX pipelines and the vendored runtime are never modified globally.
CFG++ evaluates the real negative even at CFG1. RNG remains explicitly MLX.
"""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .ltx2_identity import (CONTRACT, DYNAMIC_SHA256, UPSCALER_SHA256, PORTRAIT_TWO_STAGE, CONDITIONING_ONLY, identity,
                            validate_request, verify_asset, uses_distilled_base)
from .ltx2_identity_math import (SIGMAS, REFINE_SIGMAS, cfgpp_step, euler_step,
                                 flow_noise, identity_velocity, prepare_reference)

FACE_SHA256 = {
    "portrait": "7aaab2f1bff2af121e0751120ad16a3e443b4223a04b78c51740029d25f17994",
    "character sheet": "4c7804265c5e8a284c0613fb6fd63d114f029429e9837e3ea289521d7ef93ffa",
}


def check_assets(model, recipe):
    from .ltx2_contract import inspect_ltx2_lora, runtime_lora_paths
    normal_paths = runtime_lora_paths(model)
    tagged = [e for e in model.get("loras", ()) if e.get("required_conditioning") == CONTRACT]
    if not tagged:
        raise ValueError("Load the matching Best-FaceID LoRA with SDMLX LoRA Loader before sampling.")
    expected = FACE_SHA256["portrait" if recipe["profile"] in (PORTRAIT_TWO_STAGE, CONDITIONING_ONLY) else recipe["profile"]]
    hashes = []
    for entry in tagged:
        # Explicit historical recipes; no filename-based recognition of arbitrary ID adapters.
        from .ltx2_identity import _digest
        digest = _digest(entry["path"], identity(entry["path"]))
        if digest not in FACE_SHA256.values():
            raise ValueError("Best-FaceID author profile received a different identity checkpoint.")
        hashes.append(digest)
    if expected not in hashes:
        raise ValueError(f"The {recipe['profile']} profile requires its matching Best-FaceID LoRA.")
    if recipe["profile"] == CONDITIONING_ONLY:
        return normal_paths
    distilled = uses_distilled_base(model, recipe["profile"])
    if distilled and recipe.get("dynamic") is not None:
        raise ValueError("Already-distilled FaceID recipes must not inject an additional Dynamic adapter.")
    for key, sha in (("dynamic", DYNAMIC_SHA256), ("upscaler", UPSCALER_SHA256)):
        if key == "dynamic" and distilled:
            continue
        if key == "upscaler" and recipe["profile"] == "portrait":
            continue
        asset = recipe[key]
        if tuple(asset["identity"]) != identity(asset["path"]):
            raise ValueError(f"Best-FaceID {key} asset changed after node validation.")
        verify_asset(asset["path"], sha)
    if distilled:
        return normal_paths
    dynamic = recipe["dynamic"]["path"]
    if any(Path(p).resolve() == Path(dynamic).resolve() for p, _ in normal_paths):
        raise ValueError("Do not load the reference distillation LoRA twice.")
    info = inspect_ltx2_lora(dynamic, transformer_path=model["transformer"],
                            connector_path=model.get("connector"), quantization_bits=model.get("quantization_bits"))
    if info["mapped_target_count"] != 1660:
        raise ValueError("Reference dynamic distillation target coverage is incomplete.")
    return normal_paths


def convert_upscaler_weights(weights):
    """Only the pinned raw Torch spatial-x2 schema; no quantization/conversion guesses."""
    converted = {}
    for name, value in weights.items():
        if name.endswith(".weight") and value.ndim == 5:
            value = value.transpose(0, 2, 3, 4, 1)
        elif name.endswith(".weight") and value.ndim == 4:
            value = value.transpose(0, 2, 3, 1)
        converted[name] = value
    return converted


def load_upscaler(path):
    import mlx.core as mx
    from .ltx2_contract import _read_safetensors_header
    from ltx_core_mlx.model.upsampler import LatentUpsampler
    metadata, tensors = _read_safetensors_header(Path(path))
    config = json.loads(metadata["config"])
    expected = {"in_channels": 128, "mid_channels": 1024, "num_blocks_per_stage": 4,
                "dims": 3, "spatial_upsample": True, "temporal_upsample": False}
    if len(tensors) != 72 or any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("Wrong Best-FaceID reference upscaler schema.")
    module = LatentUpsampler.from_config(config)
    weights = convert_upscaler_weights(mx.load(path))
    module.load_weights(list(weights.items()), strict=True)
    mx.eval(module.parameters())
    return module


def _denoise(model, video, audio, vpos, apos, ref_tokens, ref_positions,
             contexts, sigmas, method, key, progress, offset):
    import mlx.core as mx
    import comfy.model_management
    pv, pa, nv, na = contexts
    def noise(shape):
        nonlocal key
        key, draw = mx.random.split(key)
        return mx.random.normal(shape, key=draw)
    for i, (s, t) in enumerate(zip(sigmas, sigmas[1:])):
        comfy.model_management.throw_exception_if_processing_interrupted()
        v, a = identity_velocity(model, video.astype(mx.bfloat16), audio.astype(mx.bfloat16),
                                 s, pv, pa, vpos, apos, ref_tokens, ref_positions)
        positive_v = video - s * v.astype(mx.float32)
        positive_a = audio - s * a.astype(mx.float32)
        mx.eval(positive_v, positive_a)
        if method == "euler":
            video, audio = euler_step(video, positive_v, s, t), euler_step(audio, positive_a, s, t)
        else:
            # At s=1 the negative coefficient is exactly zero; at t=0
            # cfgpp_step returns positive_x0. Preserve all ancestral RNG draws.
            if s == 1. or t == 0.:
                negative_v, negative_a = mx.zeros_like(video), mx.zeros_like(audio)
            else:
                uv, ua = identity_velocity(model, video.astype(mx.bfloat16), audio.astype(mx.bfloat16),
                                           s, nv, na, vpos, apos, ref_tokens, ref_positions)
                negative_v, negative_a = video-s*uv.astype(mx.float32), audio-s*ua.astype(mx.float32)
            video = cfgpp_step(video, positive_v, negative_v, noise(video.shape), s, t)
            audio = cfgpp_step(audio, positive_a, negative_a, noise(audio.shape), s, t)
        mx.eval(video, audio)
        if not bool(mx.all(mx.isfinite(video)).item()) or not bool(mx.all(mx.isfinite(audio)).item()):
            raise RuntimeError(f"Non-finite Best-FaceID latent at {method} step {i+1}.")
        progress.update_absolute(offset+i+1)
    return video, audio


def run_identity_pipeline(model, positive, negative, latent, vae, seed, sampling_mode):
    from . import ltx2_identity_session as sessions
    with sessions.LOCK:
        try:
            return _run_identity_pipeline(model, positive, negative, latent, vae, seed, sampling_mode)
        except BaseException:
            sessions.release()
            raise


def _run_identity_pipeline(model, positive, negative, latent, vae, seed, sampling_mode):
    from . import ltx2_runtime as rt
    from . import ltx2_identity_session as sessions
    started = perf_counter()
    timings = {}
    recipe = validate_request(model, latent, vae, sampling_mode)
    rt.require_ltx2_handle(positive, "positive")
    rt.require_ltx2_handle(negative, "negative")
    prompt, neg = rt._conditioning_text(positive), rt._conditioning_text(negative)
    if not prompt.strip():
        raise ValueError("Best-FaceID needs a nonempty ref_t2v prompt.")
    if not prompt.lstrip().startswith("ref_t2v:"):
        raise ValueError("Best-FaceID prompt must start with ref_t2v: as in the training/reference workflow.")
    check_assets(model, recipe)
    gemma = rt.resolve_gemma_model_id(model, positive)
    rt.validate_runtime_versions()
    import mlx.core as mx
    import comfy.utils
    from ltx_pipelines_mlx import TI2VidOneStagePipeline
    from ltx_core_mlx.utils.positions import compute_video_positions, compute_audio_positions, compute_audio_token_count
    from ltx_core_mlx.utils.memory import aggressive_cleanup
    sheet = recipe["profile"] == "character sheet"
    half_portrait = recipe["profile"] == PORTRAIT_TWO_STAGE
    two_stage = sheet or half_portrait
    f, h, w = (int(latent["frames"])-1)//8+1, int(latent["height"])//32, int(latent["width"])//32
    fps = float(latent["frame_rate"])
    h1, w1 = (h//2, w//2) if two_stage else (h, w)
    sessions.install_lifecycle_hooks()
    key = None if sheet else sessions.session_key(model, gemma, recipe, prompt, neg, w*32, h*32, fps)
    cached = sessions.acquire(key)
    # No cache entry ever uses None: Sheet retains its low-memory lifecycle.
    pipeline = cached["pipeline"] if cached else TI2VidOneStagePipeline(
        model["model_dir"], gemma_model_id=gemma, low_memory=True,
        low_ram_streaming=False, dev_transformer=Path(model["transformer"]).name)
    timings["admission_seconds"] = perf_counter() - started
    keep = False
    ref_tokens = ref_positions = None
    refine_reference = None
    contexts = None
    try:
        if cached:
            contexts = cached["contexts"]
            ref_tokens, ref_positions = cached["reference_tokens"], cached["reference_positions"]
            if half_portrait:
                refine_reference, (mean, std) = cached["refine_reference"], cached["statistics"]
            timings.update(prompt_seconds=0., reference_seconds=0., transformer_load_lora_seconds=0.)
        else:
            pipeline.verbose = False
            pipeline.video_decoder_block.verbose = False
            rt.configure_ltx2_pipeline_loras(pipeline, model)
            if recipe.get("dynamic"):
                pipeline._pending_loras = [(recipe["dynamic"]["path"], .6), *pipeline._pending_loras]
            # Honor actual per-target alpha/rank, not stale global rank384 metadata.
            pipeline._fuse_pending_loras = lambda weights, paths: rt.fuse_ltx2_component_loras(weights, paths, "transformer")
            phase = perf_counter()
            if recipe.get("projector"):
                from .ltx2_identity_projector import encode_contexts
                contexts = encode_contexts(pipeline, prompt, neg, recipe, needs_negative=True)
            else:
                contexts = pipeline._encode_text_with_negative(prompt, neg)
            mx.eval(contexts)
            pipeline.prompt_encoder.free()
            timings["prompt_seconds"] = perf_counter() - phase
            phase = perf_counter()
            pipeline._load_vae_encoder()
            px = prepare_reference(recipe["reference"], w1*32, h1*32,
                                   "portrait" if half_portrait else recipe["profile"])
            pixels = mx.array(px.numpy(), dtype=mx.float32).transpose(0, 3, 1, 2)[:, :, None] * 2 - 1
            ref = pipeline.vae_encoder.encode(pixels)
            mx.eval(ref)
            ref_tokens, _ = pipeline.video_patchifier.patchify(ref)
            ref_positions = compute_video_positions(1, ref.shape[-2], ref.shape[-1], frame_rate=fps)
            mean = pipeline.vae_encoder.per_channel_statistics.mean_of_means
            std = pipeline.vae_encoder.per_channel_statistics.std_of_means
            mx.eval(ref_tokens, ref_positions, mean, std)
            del pixels, ref, px
            if half_portrait:
                # Match-target references must track EACH stage's canvas.
                # Encode both before releasing VAE/loading the heavy DiT.
                px = prepare_reference(recipe["reference"], w*32, h*32, "portrait")
                pixels = mx.array(px.numpy(), dtype=mx.float32).transpose(0,3,1,2)[:, :, None] * 2 - 1
                full_ref = pipeline.vae_encoder.encode(pixels)
                full_tokens, _ = pipeline.video_patchifier.patchify(full_ref)
                full_positions = compute_video_positions(1, h, w, frame_rate=fps)
                mx.eval(full_tokens, full_positions)
                refine_reference = (full_tokens, full_positions)
                del pixels, px, full_ref, full_tokens, full_positions
            pipeline.image_conditioner.free()
            aggressive_cleanup()
            timings["reference_seconds"] = perf_counter() - phase
            phase = perf_counter()
            pipeline.dit = pipeline._load_dev_transformer()
            timings["transformer_load_lora_seconds"] = perf_counter() - phase
        phase = perf_counter()
        apos = compute_audio_positions(compute_audio_token_count(int(latent["frames"]), frame_rate=fps))
        vpos = compute_video_positions(f, h1, w1, frame_rate=fps)
        # Independent streams for initial video/audio and ancestral draws.
        # Reinitializing the ancestral generator with the original key would
        # reuse the initial audio noise as the first video ancestral draw.
        keys = mx.random.split(mx.random.key(int(seed) & 0xFFFFFFFF), 3)
        video = mx.random.normal((1, f*h1*w1, 128), key=keys[0])
        audio = mx.random.normal((1, apos.shape[1], 128), key=keys[1])
        progress = comfy.utils.ProgressBar(11 if two_stage else 8)
        video, audio = _denoise(pipeline.dit, video, audio, vpos, apos, ref_tokens, ref_positions,
                                contexts, SIGMAS, "euler" if sheet else "cfg++", keys[2], progress, 0)
        timings["sampling_stage1_seconds"] = perf_counter() - phase
        if two_stage:
            phase = perf_counter()
            pipeline.upsampler = load_upscaler(recipe["upscaler"]["path"])
            low = pipeline.video_patchifier.unpatchify(video, (f, h1, w1))
            mean, std = mean.reshape(1,128,1,1,1), std.reshape(1,128,1,1,1)
            high = (pipeline.upsampler(low * std + mean) - mean) / std
            mx.eval(high)
            video, _ = pipeline.video_patchifier.patchify(high)
            del high, low
            pipeline.upsampler = None
            aggressive_cleanup()
            timings["upscale_seconds"] = perf_counter() - phase
            phase = perf_counter()
            keys = mx.random.split(mx.random.key(int(recipe["refine_seed"]) & 0xFFFFFFFF), 3)
            video = flow_noise(video, mx.random.normal(video.shape, key=keys[0]), REFINE_SIGMAS[0])
            audio = flow_noise(audio, mx.random.normal(audio.shape, key=keys[1]), REFINE_SIGMAS[0])
            vpos = compute_video_positions(f, h, w, frame_rate=fps)
            stage2_ref, stage2_positions = refine_reference if half_portrait else (ref_tokens, ref_positions)
            video, audio = _denoise(pipeline.dit, video, audio, vpos, apos, stage2_ref, stage2_positions,
                                    contexts, REFINE_SIGMAS, "cfg++", keys[2], progress, 8)
            timings["sampling_stage2_seconds"] = perf_counter() - phase
        video_latent = pipeline.video_patchifier.unpatchify(video, (f,h,w))
        audio_latent = pipeline.audio_patchifier.unpatchify(audio)
        mx.eval(video_latent, audio_latent)
        if sheet:
            rt._release_generation_components(pipeline)
        phase = perf_counter()
        frames, sound = rt._decode_outputs(pipeline, video_latent, audio_latent, fps)
        timings["decode_seconds"] = perf_counter() - phase
        if tuple(frames.shape[:3]) != (int(latent["frames"]), int(latent["height"]), int(latent["width"])):
            raise RuntimeError("Best-FaceID decoded output geometry mismatch.")
        if not sheet and sessions.retention_allowed():
            sessions.retain(key, pipeline, contexts, ref_tokens, ref_positions,
                            refine_reference=refine_reference,
                            statistics=(mean.reshape(-1), std.reshape(-1)) if half_portrait else None)
            keep = True
        timings["total_seconds"] = perf_counter() - started
        print("[SDMLX FaceID] " + json.dumps({"profile": recipe["profile"], "cache_hit": bool(cached),
                                              "timings": timings}), flush=True)
        return frames, sound, {"type": "ltx2", "model_family": "ltx2", "pipeline_contract": CONTRACT,
                               "video_latent": video_latent, "audio_latent": audio_latent,
                               "frames": int(latent["frames"]), "width": w*32, "height": h*32,
                               "frame_rate": fps, "seed": int(seed), "profile": recipe["profile"],
                               "timings": timings, "cache_hit": bool(cached)}
    finally:
        if not keep:
            sessions.release()
            rt._release_generation_components(pipeline)
        pipeline.audio_decoder_block.free()
        pipeline.video_decoder_block.free()
        contexts = ref_tokens = ref_positions = None
        aggressive_cleanup()
