"""Inference-only RIFE frame-pair interpolation."""

from __future__ import annotations

import mlx.core as mx
import numpy as np


def _to_nhwc(img_u8: np.ndarray) -> mx.array:
    return mx.array(img_u8.astype(np.float32)[None] / 255.0)


def _to_u8(arr: mx.array) -> np.ndarray:
    a = np.clip(np.array(arr)[0], 0.0, 1.0)
    return (a * 255.0).round().astype(np.uint8)


def interpolate_pair(model, img0_u8, img1_u8, timestep=0.5, scale=1.0) -> np.ndarray:
    out = model.inference(_to_nhwc(img0_u8), _to_nhwc(img1_u8), timestep, scale)
    mx.eval(out)
    return _to_u8(out)


def interpolate_sequence(model, frames, multi=2, scale=1.0):
    """frames: list[HWC uint8] -> list with multi-1 frames inserted per pair."""
    out = []
    for i in range(len(frames) - 1):
        out.append(frames[i])
        for j in range(1, multi):
            out.append(interpolate_pair(model, frames[i], frames[i + 1], j / multi, scale))
    out.append(frames[-1])
    return out

