"""Best-FaceID Lab mathematics; no model/global patches at import time.

Reference: BFSNodes 7af3fa5 ltx_identity_overlap.py (GPL-3.0), ComfyUI
CONST / Euler ancestral CFG++. See lab_notes/LTX2_LAB_CONTRACT.md.
"""
from contextlib import contextmanager
import math


SIGMAS = (1., .99375, .9875, .98125, .975, .909375, .725, .421875, 0.)
REFINE_SIGMAS = (.85, .7250, .4219, 0.)


def flow_noise(latent, noise, sigma):
    return (1. - sigma) * latent + sigma * noise


def euler_step(x, positive_x0, sigma, sigma_next):
    return positive_x0 if sigma_next == 0 else x + (x - positive_x0) * ((sigma_next - sigma) / sigma)


def cfgpp_step(x, positive_x0, negative_x0, noise, sigma, sigma_next):
    """Comfy flow/CONST, eta=1, s_noise=1, CFG=1; includes s=1 limit."""
    s, t = float(sigma), float(sigma_next)
    if not 0 <= t < s <= 1:
        raise ValueError("Best-FaceID requires descending flow sigmas in [0,1].")
    if t == 0:
        return positive_x0
    ratio = t * (1. - s) / (s * (1. - t))
    down = t * ratio
    up = t * math.sqrt(max(0., 1. - ratio * ratio))
    return (1. - t) * positive_x0 + down * (x - (1. - s) * negative_x0) / s + up * noise


def rotate_reference_rope(pe, start, length, segment=2.):
    """BFS per-head source phase, on MLX [B,H,N,D/2] split cos/sin."""
    import mlx.core as mx
    cos, sin, kind = pe
    if kind != "split" or cos.ndim != 4 or cos.shape != sin.shape:
        raise ValueError("Best-FaceID requires split per-head RoPE.")
    if start < 0 or length < 0 or start + length > cos.shape[-2]:
        raise ValueError("Reference RoPE range is outside the video sequence.")
    if not length or segment == 0:
        return pe
    size = cos.shape[-1]
    phase = segment * (10000. ** (-mx.arange(size, dtype=mx.float32) / size))
    pc, ps = mx.cos(phase).astype(cos.dtype), mx.sin(phase).astype(sin.dtype)
    c, s = cos[..., start:start+length, :], sin[..., start:start+length, :]
    return (
        mx.concatenate((cos[..., :start, :], c*pc-s*ps, cos[..., start+length:, :]), axis=-2),
        mx.concatenate((sin[..., :start, :], s*pc+c*ps, sin[..., start+length:, :]), axis=-2), kind,
    )


@contextmanager
def reference_rope(model, start, length):
    """Instance-local and exception-safe. Never changes audio/cross-modal RoPE."""
    original = model._compute_rope_freqs
    had_override = "_compute_rope_freqs" in vars(model)
    previous = vars(model).get("_compute_rope_freqs")
    def compute(positions, *args, **kwargs):
        pe = original(positions, *args, **kwargs)
        return rotate_reference_rope(pe, start, length) if positions.shape[-1] == 3 else pe
    object.__setattr__(model, "_compute_rope_freqs", compute)
    try:
        yield
    finally:
        if had_override:
            object.__setattr__(model, "_compute_rope_freqs", previous)
        else:
            object.__delattr__(model, "_compute_rope_freqs")


def identity_velocity(model, video, audio, sigma, video_context, audio_context,
                      video_positions, audio_positions, reference_tokens, reference_positions):
    """Append clean tokens, run joint DiT, discard only reference output tokens."""
    import mlx.core as mx
    n, nr = video.shape[1], reference_tokens.shape[1]
    refs = mx.broadcast_to(reference_tokens, (video.shape[0], nr, video.shape[-1]))
    positions = mx.concatenate((video_positions, reference_positions), axis=1)
    timesteps = mx.concatenate((mx.full((video.shape[0], n), sigma),
                               mx.zeros((video.shape[0], nr))), axis=1)
    with reference_rope(model, n, nr):
        v, a = model(
            mx.concatenate((video, refs.astype(video.dtype)), axis=1), audio,
            mx.full((video.shape[0],), sigma), video_text_embeds=video_context,
            audio_text_embeds=audio_context, video_positions=positions,
            audio_positions=audio_positions, video_timesteps=timesteps,
        )
    return v[:, :n], a


def prepare_reference(image, width, height, profile):
    """BFS recipe pixels on CPU; no lossy round-trip and no face recognition."""
    import torch
    import comfy.utils
    if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] < 3:
        raise ValueError("Best-FaceID requires one RGB reference image, not an image batch.")
    if not torch.isfinite(image).all():
        raise ValueError("Best-FaceID reference contains non-finite values.")
    if profile == "character sheet":
        if tuple(image.shape[1:3]) != (1024, 1536):
            raise ValueError("Character Sheet reference must be exactly 1536 x 1024 pixels.")
        width, height = 1536, 1024
    elif profile != "portrait":
        raise ValueError("Unknown Best-FaceID profile.")
    return comfy.utils.common_upscale(image.cpu().movedim(-1, 1), width, height,
                                      "bilinear", "center").movedim(1, -1)[..., :3].contiguous()


def validate_portrait(image, label="Second FaceID reference"):
    import torch
    if (not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[0] != 1
            or image.shape[-1] not in (3, 4) or min(image.shape[1:3]) < 1
            or not bool(torch.isfinite(image).all())):
        raise ValueError(f"{label} needs one finite RGB portrait of the same person, not an image batch.")


def encode_portrait_pair(pipeline, first, second, width, height, fps):
    """Encode separate stills, THEN join latent frames; never VAE-encode a clip.

    TenStrip c231aca: temporal latent concatenation + causal overlap positions.
    Uses existing SDMLX portrait pixels, not optional upstream auto-alignment.
    The single-reference path deliberately keeps its original implementation.
    """
    import mlx.core as mx
    import torch
    from ltx_core_mlx.utils.positions import compute_video_positions
    validate_portrait(first, "First FaceID reference")
    validate_portrait(second)
    encoded = []
    for image in (first, second):
        px = prepare_reference(image, width, height, "portrait").detach().cpu().to(torch.float32)
        pixels = mx.array(px.numpy()).transpose(3, 0, 1, 2)[None] * 2 - 1
        latent = pipeline.vae_encoder.encode(pixels)
        if tuple(latent.shape) != (1, 128, 1, height // 32, width // 32):
            raise ValueError("FaceID still encoder returned an unexpected latent shape.")
        mx.eval(latent)
        encoded.append(latent)
    joined = mx.concatenate(encoded, axis=2)
    tokens, shape = pipeline.video_patchifier.patchify(joined)
    positions = compute_video_positions(*shape, frame_rate=fps)
    mx.eval(tokens, positions)
    return tokens, positions
