"""Comfy-compatible Qwen21 x0-to-RGB previews, CPU only; no model imports."""
import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image
import torch


class Qwen21Preview:
    def __init__(self, progress_bar, steps, max_resolution=512):
        descriptor = json.loads((Path(__file__).parent / 'resources/qwen21_preview.json').read_text())
        factors = torch.tensor(descriptor['latent_rgb_factors'], dtype=torch.float32, device='cpu')
        bias = torch.tensor(descriptor['latent_rgb_factors_bias'], dtype=torch.float32, device='cpu')
        if factors.shape != (64, 3) or bias.shape != (3,):
            raise ValueError('Invalid Qwen21 preview projection')
        self.factors = factors.transpose(0, 1)
        self.bias = bias
        self.progress_bar = progress_bar
        self.steps = steps
        self.max_resolution = max(1, int(max_resolution))
        self.frame = None
        self.frame_step = None
        self.warned = False

    def capture(self, step, denoised):
        self.frame = None
        self.frame_step = step
        try:
            # Copy only the normalized x0 view, never mutate sampling latents.
            x0 = torch.from_numpy(np.array(denoised, dtype=np.float32, copy=True))
            if x0.ndim != 4 or x0.shape[0] != 1 or x0.shape[1] != 64:
                raise ValueError('Qwen21 preview expects [1,64,H,W]')
            if not bool(torch.isfinite(x0).all()):
                raise ValueError('Qwen21 preview contains non-finite values')
            with torch.inference_mode():
                rgb = torch.nn.functional.linear(x0[0].movedim(0, -1), self.factors, self.bias)
                pixels = (((rgb + 1.) / 2.).clamp(0., 1.) * 255.).to(torch.uint8).numpy()
            self.frame = ('JPEG', Image.fromarray(pixels), self.max_resolution)
        except Exception as exc:
            # A failed optional thumbnail must not discard a successful sample.
            if not self.warned:
                logging.warning('SDMLX Qwen21 live preview unavailable: %s', exc)
                self.warned = True

    def update(self, step):
        frame = self.frame if self.frame_step == step else None
        self.progress_bar.update_absolute(step, self.steps, frame)
        self.frame = None
        self.frame_step = None
