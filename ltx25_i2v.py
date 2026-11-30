"""Redgraft-only Comfy reference image and fractional-mask semantics."""
from pathlib import Path

CONTRACT = "redcraft-json-frame0-target-crop-crf18-both-stages-v2"


def prepare_images(array, width, height, output):
    """Comfy parent: exact reference pixel helpers, no MLX/model allocation."""
    import numpy as np
    import torch
    from comfy.utils import common_upscale
    from comfy_extras.nodes_lt import preprocess
    from comfy_extras.nodes_dataset import ResizeImagesByLongerEdgeNode
    image = torch.from_numpy(np.asarray(array, dtype=np.float32).copy())
    image = common_upscale(image.movedim(-1, 1), width, height, "lanczos", "center").movedim(1, -1)
    resized = ResizeImagesByLongerEdgeNode._process(image, longer_edge=1536)
    compressed = torch.stack([preprocess(resized[0], crf=18)])
    paths = []
    for stage, pixels, w, h in ((1, compressed, width // 2, height // 2), (2, compressed, width, height)):
        pixels = common_upscale(pixels.movedim(-1, 1), w, h, "bilinear", "center").movedim(1, -1)
        path = Path(output) / f"i2v-stage{stage}.npy"
        np.save(path, pixels.cpu().numpy(), allow_pickle=False)
        paths.append(str(path))
    return {"contract": CONTRACT, "stage1": paths[0], "stage2": paths[1],
            "target_crop_first": True, "longer_side": 1536,
            "stage1_crf": 18, "stage2_crf": 18, "stage2_strength": 1.0}


def encode_reference(pipeline, stage, h, w):
    """Encode while VAE is alive; retain only evaluated, request-local tokens."""
    import mlx.core as mx
    import numpy as np
    image = pipeline._redgraft_i2v
    cached = image.setdefault("_tokens", {})
    if stage in cached:
        tokens = cached[stage]
        if tokens.shape != (1, h*w, 128):
            raise ValueError("Redgraft reference geometry changed within one request.")
        return tokens
    pixels = np.load(image[f"stage{stage}"], allow_pickle=False)
    if pixels.shape != (1, h * 32, w * 32, 3) or not np.isfinite(pixels).all():
        raise ValueError("Redgraft I2V prepared pixel shape/values mismatch.")
    tensor = mx.array(pixels * 2 - 1).transpose(0, 3, 1, 2)[:, :, None].astype(mx.bfloat16)
    encoded = pipeline.vae_encoder.encode(tensor)
    mx.eval(encoded)
    tokens = encoded.transpose(0, 2, 3, 4, 1).reshape(1, -1, 128).astype(mx.float32)
    mx.eval(tokens)
    cached[stage] = tokens
    return tokens


def initial_state(pipeline, original, stage, kwargs):
    """Build clean anchor/mask, then full-noise state like Comfy KSampler."""
    import mlx.core as mx
    from dataclasses import replace
    from ltx_core_mlx.conditioning.types.latent_cond import VideoConditionByLatentIndex
    image = pipeline._redgraft_i2v
    if not image or kwargs["positions"].shape[-1] != 3:
        return original(**kwargs)
    _, h, w = kwargs["spatial_dims"]
    tokens = encode_reference(pipeline, stage, h, w)
    strength = image["strength"] if stage == 1 else 1.0
    cond = VideoConditionByLatentIndex([0], tokens, strength=strength)
    options = dict(kwargs, sigma=0., legacy_scalar_blend=False, dtype=mx.float32,
                   conditionings=[cond])
    if options.get("initial_latent") is not None:
        options["initial_latent"] = options["initial_latent"].astype(mx.float32)
    state = original(**options)
    mx.random.seed(kwargs["seed"])
    noise = mx.random.normal(state.clean_latent.shape)
    latent = noise * kwargs["sigma"] + state.clean_latent * (1 - kwargs["sigma"])
    # Retain the actual anchor for a strict final-frame latent gate, no VAE reload.
    pipeline._redgraft_anchor = tokens
    return replace(state, latent=latent)


def masked_prediction(model, video, audio, video_state, audio_state, sigma, **extra):
    """KSamplerX0Inpaint + LTXAV timesteps + global-sigma velocity conversion."""
    import mlx.core as mx
    vm, am = video_state.denoise_mask, audio_state.denoise_mask
    vc, ac = video_state.clean_latent, audio_state.clean_latent
    v = video * vm + vc * (1 - vm)
    a = audio * am + ac * (1 - am)
    timestep = mx.full((video.shape[0],), sigma, dtype=mx.bfloat16)
    velocity_v, velocity_a = model.model(
        video_latent=v.astype(mx.bfloat16), audio_latent=a.astype(mx.bfloat16),
        timestep=timestep, video_timesteps=(vm * sigma).squeeze(-1),
        audio_timesteps=(am * sigma).squeeze(-1), **extra)
    v0 = v - sigma * velocity_v.astype(mx.float32)
    a0 = a - sigma * velocity_a.astype(mx.float32)
    return v0 * vm + vc * (1 - vm), a0 * am + ac * (1 - am)


def denoise(*, model, video_state, audio_state, sigmas, video_text_embeds,
            audio_text_embeds, video_cross_attention_mask, on_step, seed,
            ancestral, noise_seed_offset):
    import mlx.core as mx
    from ltx_core_mlx.components.diffusion_steps import EulerAncestralDiffusionStep
    from ltx_pipelines_mlx.utils.samplers import DenoiseOutput
    v, a = video_state.latent.astype(mx.float32), audio_state.latent.astype(mx.float32)
    stepper = EulerAncestralDiffusionStep()
    mx.random.seed(seed + noise_seed_offset)
    extra = dict(video_text_embeds=video_text_embeds, audio_text_embeds=audio_text_embeds,
                 video_positions=video_state.positions, audio_positions=audio_state.positions,
                 video_keyframes_mask=video_state.keyframes_mask,
                 video_attention_mask=video_state.attention_mask, audio_attention_mask=audio_state.attention_mask)
    if video_cross_attention_mask is not None:
        extra["video_cross_attention_mask"] = video_cross_attention_mask
    for i, (sigma, next_sigma) in enumerate(zip(sigmas, sigmas[1:])):
        v0, a0 = masked_prediction(model, v, a, video_state, audio_state, sigma, **extra)
        if on_step:
            on_step(i, len(sigmas)-1, v0, sigma)
        if next_sigma == 0:
            v, a = v0, a0
        elif ancestral:
            vn, an = mx.random.normal(v.shape), mx.random.normal(a.shape)
            v = stepper.step(v, v0, sigmas, i, vn)
            a = stepper.step(a, a0, sigmas, i, an)
        else:
            v = v + (v - v0) * ((next_sigma - sigma) / sigma)
            a = a + (a - a0) * ((next_sigma - sigma) / sigma)
        mx.eval(v, a)
        print(f"Redgraft I2V {'ancestral' if ancestral else 'Euler'} {i+1}/{len(sigmas)-1}", flush=True)
    return DenoiseOutput(video_latent=v, audio_latent=a)
