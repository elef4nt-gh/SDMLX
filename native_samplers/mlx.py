"""FP32 native-Comfy ER-SDE/RES updates on already guided denoised x0.

Model prediction, CFG, masks, progress, initial/final scaling and cancellation
remain in the caller. Explicit evaluation preserves native eager boundaries.
"""
import math

import mlx.core as mx
import numpy as np

from . import SAMPLERS


class Stepper:
    def __init__(self, plan):
        self.name = plan['sampler_name']
        self.sigmas = np.asarray(plan['sigmas'], dtype=np.float32).copy()
        self.coefficients = np.asarray(plan['coefficients'], dtype=np.float32).copy()
        self.noise_scale = float(plan.get('noise_scale', 1.0))
        columns = 8 if self.name == 'er_sde' else 4
        if (self.name not in SAMPLERS or self.sigmas.ndim != 1 or len(self.sigmas) < 2
                or not np.isfinite(self.sigmas).all() or not np.all(self.sigmas[:-1] > 0)
                or self.sigmas[-1] < 0 or not np.all(np.diff(self.sigmas) < 0)
                or self.coefficients.shape != (len(self.sigmas) - 1, columns)
                or not np.isfinite(self.coefficients).all() or not math.isfinite(self.noise_scale)):
            raise ValueError('Malformed native sampler plan')
        if self.name == 'er_sde':
            for i in range(1, len(self.sigmas) - 1):
                if self.sigmas[i + 1] > 0 and (self.coefficients[i, 3] == 0
                        or (i >= 2 and self.coefficients[i, 5] == 0)):
                    raise ValueError('ER-SDE needs nonzero divided differences')
        self._next = 0
        self._old_denoised = None
        self._old_denoised_d = None

    def needs_noise(self, i):
        if not 0 <= i < len(self.sigmas) - 1:
            raise IndexError('Native sampler interval is out of range')
        return (self.name in ('er_sde', 'dpmpp_2m_sde')
                and self.sigmas[i + 1] > 0 and self.noise_scale > 0)

    def step(self, i, x, denoised, noise=None):
        if i != self._next or not 0 <= i < len(self.sigmas) - 1:
            raise ValueError('Native sampler history requires sequential steps from zero')
        if not isinstance(x, mx.array) or not isinstance(denoised, mx.array):
            raise TypeError('Native sampler needs MLX latent and denoised arrays')
        if x.shape != denoised.shape:
            raise ValueError('Native sampler latent and denoised shapes differ')
        if self.needs_noise(i) and (noise is None or tuple(noise.shape) != tuple(x.shape)):
            raise ValueError(f'{self.name} needs one matching native noise draw')
        x, denoised = x.astype(mx.float32), denoised.astype(mx.float32)
        mx.eval(x, denoised)
        c = mx.array(self.coefficients[i])
        if self.name == 'er_sde':
            if self.sigmas[i + 1] == 0:
                x = denoised
            else:
                left, right = c[0] * x, c[1] * denoised
                mx.eval(left, right)
                x = left + right
                mx.eval(x)
                if i >= 1:
                    difference = denoised - self._old_denoised
                    mx.eval(difference)
                    denoised_d = difference / c[3]
                    mx.eval(denoised_d)
                    correction = c[2] * denoised_d
                    mx.eval(correction)
                    x = x + correction
                    mx.eval(x)
                    if i >= 2:
                        difference = denoised_d - self._old_denoised_d
                        mx.eval(difference)
                        denoised_u = difference / c[5]
                        mx.eval(denoised_u)
                        correction = c[4] * denoised_u
                        mx.eval(correction)
                        x = x + correction
                        mx.eval(x)
                    self._old_denoised_d = denoised_d
                if self.needs_noise(i):
                    noise = noise.astype(mx.float32) if isinstance(noise, mx.array) else mx.array(noise, dtype=mx.float32)
                    injected = c[6] * noise
                    mx.eval(injected)
                    injected = injected * mx.array(self.noise_scale, dtype=mx.float32)
                    mx.eval(injected)
                    injected = injected * c[7]
                    mx.eval(injected)
                    x = x + injected
        elif self.name == 'dpmpp_2m_sde':
            if self.sigmas[i + 1] == 0:
                x = denoised
            else:
                left, right = c[0] * x, c[1] * denoised
                mx.eval(left, right)
                x = left + right
                mx.eval(x)
                if i >= 1:
                    difference = denoised - self._old_denoised
                    mx.eval(difference)
                    correction = c[2] * difference
                    mx.eval(correction)
                    x = x + correction
                    mx.eval(x)
                if self.needs_noise(i):
                    noise = noise.astype(mx.float32) if isinstance(noise, mx.array) else mx.array(noise, dtype=mx.float32)
                    injected = noise * mx.array(self.sigmas[i + 1])
                    mx.eval(injected)
                    injected = injected * c[3]
                    mx.eval(injected)
                    injected = injected * mx.array(self.noise_scale, dtype=mx.float32)
                    mx.eval(injected)
                    x = x + injected
        elif i == 0 or self.sigmas[i + 1] == 0:
            difference = x - denoised
            mx.eval(difference)
            derivative = difference / mx.array(self.sigmas[i])
            mx.eval(derivative)
            delta = derivative * c[1]
            mx.eval(delta)
            x = x + delta
        else:
            left = c[0] * x
            current, previous = c[2] * denoised, c[3] * self._old_denoised
            mx.eval(left, current, previous)
            combined = current + previous
            mx.eval(combined)
            right = c[1] * combined
            mx.eval(right)
            x = left + right
        mx.eval(x)
        self._old_denoised = denoised
        self._next += 1
        return x
