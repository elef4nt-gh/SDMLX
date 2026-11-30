"""Optional Comfy Flux2/MOSS Latent2RGB; CPU only, no decoder weights.

The worker publishes one atomic RGB snapshot. The parent accepts only the
matching progress step, so overwritten or failed previews never become stale.
"""
import json
import logging
import os
from pathlib import Path

import numpy as np


MAX_FRAME_SIZE = 1024


def frame_limit(value):
    return max(1, min(MAX_FRAME_SIZE, int(value)))


def projection():
    descriptor = json.loads((Path(__file__).parents[1] / 'resources/moss_preview.json').read_text())
    factors = np.asarray(descriptor['latent_rgb_factors'], dtype=np.float32)
    bias = np.asarray(descriptor['latent_rgb_factors_bias'], dtype=np.float32)
    if (factors.shape != (32, 3) or bias.shape != (3,)
            or not np.isfinite(factors).all() or not np.isfinite(bias).all()):
        raise ValueError('Invalid MOSS preview projection')
    return factors, bias


def project(denoised, factors, bias, max_resolution=512):
    # CPU copy of batch item zero only; never modify or unnormalize x0.
    x0 = np.array(denoised[:1], dtype=np.float32, copy=True)
    if x0.ndim != 4 or x0.shape[:2] != (1, 128) or min(x0.shape[2:]) < 1:
        raise ValueError('MOSS preview expects [B,128,H,W]')
    if not np.isfinite(x0).all():
        raise ValueError('Nonfinite MOSS preview')
    h, w = x0.shape[2:]
    unpacked = x0.reshape(1, 32, 2, 2, h, w).transpose(0, 1, 4, 2, 5, 3)
    spatial = unpacked.reshape(32, h * 2, w * 2).transpose(1, 2, 0)
    # Bound CPU projection and transport while preserving aspect ratio.
    limit = frame_limit(max_resolution)
    height, width = spatial.shape[:2]
    if max(height, width) > limit:
        scale = limit / max(height, width)
        out_h, out_w = max(1, round(height * scale)), max(1, round(width * scale))
        ys = np.arange(out_h, dtype=np.int64) * height // out_h
        xs = np.arange(out_w, dtype=np.int64) * width // out_w
        spatial = spatial[ys[:, None], xs[None, :]]
    rgb = spatial @ factors + bias
    if not np.isfinite(rgb).all():
        raise ValueError('Nonfinite MOSS preview RGB')
    return (np.clip((rgb + np.float32(1.)) / np.float32(2.), 0., 1.) * np.float32(255.)).astype(np.uint8)


def validate_pixels(pixels):
    if (pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3
            or min(pixels.shape[:2]) < 1 or max(pixels.shape[:2]) > MAX_FRAME_SIZE):
        raise ValueError('Invalid MOSS preview pixels')


class PreviewWriter:
    def __init__(self, root, max_resolution=512):
        self.root = Path(root)
        self.max_resolution = frame_limit(max_resolution)
        self.factors = self.bias = None
        self.warned = False

    def capture(self, step, total, denoised):
        try:
            if self.factors is None:
                self.factors, self.bias = projection()
            pixels = project(denoised, self.factors, self.bias, self.max_resolution)
            with (self.root / 'preview.tmp').open('wb') as stream:
                np.savez(stream, step=np.int64(step), total=np.int64(total), pixels=pixels)
            os.replace(self.root / 'preview.tmp', self.root / 'preview.npz')
        except Exception as exc:
            if not self.warned:
                logging.warning('SDMLX MOSS live preview unavailable: %s', exc)
                self.warned = True


def read_preview(root, step, total):
    path = Path(root) / 'preview.npz'
    if not path.is_file():
        return None
    if path.stat().st_size > MAX_FRAME_SIZE * MAX_FRAME_SIZE * 3 + 4096:
        raise ValueError('Oversized MOSS preview payload')
    with np.load(path, allow_pickle=False) as data:
        if (data['step'].shape != () or data['total'].shape != ()
                or int(data['step']) != step or int(data['total']) != total):
            return None
        pixels = data['pixels']
        validate_pixels(pixels)
        return pixels.copy()


class PreviewBridge:
    def __init__(self, progress, max_resolution=512):
        self.progress = progress
        self.max_resolution = frame_limit(max_resolution)
        self.frame = self.position = None

    def capture(self, step, total, pixels):
        from PIL import Image
        self.frame = self.position = None
        validate_pixels(pixels)
        self.frame = ('JPEG', Image.fromarray(pixels), self.max_resolution)
        self.position = (step, total)

    def update(self, step, total):
        frame = self.frame if self.position == (step, total) else None
        self.frame = self.position = None
        self.progress.update_absolute(step, total, frame)
