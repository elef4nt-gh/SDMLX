from __future__ import annotations

import math
from collections.abc import Callable

import mlx.core as mx
import numpy as np

from .contract import validate_dimensions


def patchify(latent: mx.array, patch: int = 2) -> mx.array:
    batch, channels, height, width = latent.shape
    if height % patch or width % patch:
        raise ValueError(f"Latent shape {latent.shape} is not divisible by patch={patch}")
    grid_h, grid_w = height // patch, width // patch
    latent = latent.reshape(batch, channels, grid_h, patch, grid_w, patch)
    latent = latent.transpose(0, 2, 4, 1, 3, 5)
    return latent.reshape(batch, grid_h * grid_w, channels * patch * patch)


def unpatchify(tokens: mx.array, grid_h: int, grid_w: int, channels: int = 16, patch: int = 2) -> mx.array:
    batch = tokens.shape[0]
    expected = grid_h * grid_w
    if tokens.shape[1] != expected:
        raise ValueError(f"Token count {tokens.shape[1]} does not match grid {grid_h}x{grid_w}")
    tokens = tokens.reshape(batch, grid_h, grid_w, channels, patch, patch)
    tokens = tokens.transpose(0, 3, 1, 4, 2, 5)
    return tokens.reshape(batch, channels, grid_h * patch, grid_w * patch)


def shifted_timesteps(
    image_tokens: int,
    steps: int,
    *,
    fixed_mu: float | None,
    minimum_resolution: int = 256,
    maximum_resolution: int = 1280,
    base_shift: float = 0.5,
    maximum_shift: float = 1.15,
) -> tuple[float, ...]:
    steps = int(steps)
    if steps <= 0:
        raise ValueError(f"Krea 2 steps must be positive, got {steps}")
    x1 = (minimum_resolution // 16) ** 2
    x2 = (maximum_resolution // 16) ** 2
    if fixed_mu is None:
        slope = (maximum_shift - base_shift) / (x2 - x1)
        mu = slope * int(image_tokens) + (base_shift - slope * x1)
    else:
        mu = float(fixed_mu)
    exp_mu = math.exp(mu)
    result: list[float] = []
    for index in range(steps + 1):
        raw = 1.0 - index / steps
        if raw <= 0.0:
            result.append(0.0)
        elif raw >= 1.0:
            result.append(1.0)
        else:
            result.append(exp_mu / (exp_mu + (1.0 / raw - 1.0)))
    return tuple(result)


def image_positions(batch: int, text_length: int, grid_h: int, grid_w: int) -> mx.array:
    text = mx.zeros((batch, text_length, 3), dtype=mx.float32)
    rows = mx.broadcast_to(mx.arange(grid_h, dtype=mx.float32)[:, None], (grid_h, grid_w))
    columns = mx.broadcast_to(mx.arange(grid_w, dtype=mx.float32)[None, :], (grid_h, grid_w))
    image = mx.stack((mx.zeros_like(rows), rows, columns), axis=-1).reshape(1, grid_h * grid_w, 3)
    image = mx.broadcast_to(image, (batch, grid_h * grid_w, 3))
    return mx.concatenate((text, image), axis=1)


def compact_conditioning(
    context: mx.array,
    mask: mx.array,
) -> tuple[mx.array, mx.array, bool]:
    """Drop shared padding tokens while preserving batched conditioning semantics."""
    if context.ndim < 2 or mask.ndim != 2:
        raise ValueError("Krea 2 conditioning needs context [B,T,...] and mask [B,T]")
    if context.shape[:2] != mask.shape:
        raise ValueError(
            "Krea 2 context/mask shapes do not match: "
            f"context={context.shape[:2]} mask={mask.shape}"
        )

    mask = mask.astype(mx.bool_)
    masks_match = bool(mx.all(mask == mask[:1]).item())
    if not masks_match:
        return context, mask, False

    mx.eval(mask)
    indices_array = np.flatnonzero(np.asarray(mask[0]))
    if indices_array.size == 0:
        raise ValueError("Krea 2 conditioning contains no valid text tokens")
    indices = mx.array(indices_array)
    context = context[:, indices]
    compact_mask = mx.ones(context.shape[:2], dtype=mx.bool_)
    return context, compact_mask, True


def seeded_noise(
    batch_size: int,
    channels: int,
    height: int,
    width: int,
    seed: int,
    dtype,
) -> mx.array:
    samples: list[mx.array] = []
    for image_index in range(batch_size):
        mx.random.seed(seed + image_index)
        samples.append(mx.random.normal((1, channels, height, width)).astype(dtype))
    return mx.concatenate(samples, axis=0)


def sample_latent(
    transformer,
    positive: tuple[mx.array, mx.array],
    *,
    width: int,
    height: int,
    batch_size: int,
    seed: int,
    steps: int,
    variant: str,
    guidance: float = 0.0,
    negative: tuple[mx.array, mx.array] | None = None,
    progress: Callable[[int, int], None] | None = None,
    dtype=mx.bfloat16,
) -> mx.array:
    width, height = validate_dimensions(width, height)
    if batch_size <= 0:
        raise ValueError(f"Krea 2 batch_size must be positive, got {batch_size}")
    if seed < 0 or seed + batch_size > 2**64:
        raise ValueError(
            "Krea 2 per-image seeds must stay in [0, 2^64); "
            f"base seed {seed} is too large for batch_size={batch_size}"
        )
    if guidance > 0.0 and negative is None:
        raise ValueError("Krea 2 Raw CFG needs negative conditioning")

    positive_context, positive_mask = positive
    if positive_context.shape[0] == 1 and batch_size > 1:
        positive_context = mx.broadcast_to(positive_context, (batch_size,) + positive_context.shape[1:])
        positive_mask = mx.broadcast_to(positive_mask, (batch_size,) + positive_mask.shape[1:])
    if positive_context.shape[0] != batch_size:
        raise ValueError("Krea 2 conditioning batch does not match latent batch")
    positive_context, positive_mask, positive_all_valid = compact_conditioning(
        positive_context,
        positive_mask,
    )

    latent_h, latent_w = height // 8, width // 8
    grid_h, grid_w = latent_h // 2, latent_w // 2
    latent = seeded_noise(batch_size, 16, latent_h, latent_w, int(seed), dtype)
    image = patchify(latent)
    positions = image_positions(batch_size, positive_context.shape[1], grid_h, grid_w)
    valid = mx.concatenate(
        (positive_mask.astype(mx.bool_), mx.ones((batch_size, grid_h * grid_w), dtype=mx.bool_)),
        axis=1,
    )

    negative_context = negative_mask = negative_positions = negative_valid = None
    negative_all_valid = False
    if negative is not None and guidance > 0.0:
        negative_context, negative_mask = negative
        if negative_context.shape[0] == 1 and batch_size > 1:
            negative_context = mx.broadcast_to(negative_context, (batch_size,) + negative_context.shape[1:])
            negative_mask = mx.broadcast_to(negative_mask, (batch_size,) + negative_mask.shape[1:])
        if negative_context.shape[0] != batch_size:
            raise ValueError("Krea 2 negative conditioning batch does not match latent batch")
        negative_context, negative_mask, negative_all_valid = compact_conditioning(
            negative_context,
            negative_mask,
        )
        negative_positions = image_positions(batch_size, negative_context.shape[1], grid_h, grid_w)
        negative_valid = mx.concatenate(
            (negative_mask.astype(mx.bool_), mx.ones((batch_size, grid_h * grid_w), dtype=mx.bool_)),
            axis=1,
        )

    schedule = shifted_timesteps(
        grid_h * grid_w,
        steps,
        fixed_mu=1.15 if variant == "turbo" else None,
    )
    positive_context = positive_context.astype(dtype)
    if negative_context is not None:
        negative_context = negative_context.astype(dtype)
    for index, (current, following) in enumerate(zip(schedule[:-1], schedule[1:]), start=1):
        timestep = mx.full((batch_size,), current, dtype=dtype)
        velocity = transformer(
            image,
            positive_context,
            timestep,
            positions,
            valid,
            all_tokens_valid=positive_all_valid,
            pad_to_multiple=0 if positive_all_valid else 256,
        )
        if negative_context is not None:
            unconditioned = transformer(
                image,
                negative_context,
                timestep,
                negative_positions,
                negative_valid,
                all_tokens_valid=negative_all_valid,
                pad_to_multiple=0 if negative_all_valid else 256,
            )
            velocity = velocity + guidance * (velocity - unconditioned)
        image = image + (following - current) * velocity
        mx.eval(image)
        if progress is not None:
            progress(index, steps)
    return unpatchify(image, grid_h, grid_w).astype(dtype)
