"""Experimental exact RoPE execution; no model or global Attention patches.

Adapted from tillknuesting/qwen-image-2.1-mlx-fast, revision
aebe088d5c80df4d4d22a0c11f758d01d7f95899 (MIT; license below).
Only arithmetic execution changes. Callers still own coordinates and caches.
"""
# MIT License
#
# Copyright (c) 2026 Till Knuesting
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

from typing import Callable
import mlx.core as mx

_SOURCE = r"""
    uint pair = thread_position_in_grid.x;
    uint half_dim = x_shape[3] / 2;
    uint position = (pair / (x_shape[2] * half_dim)) % x_shape[1];
    uint frequency = pair % half_dim;
    float real = static_cast<float>(x[2 * pair]);
    float imag = static_cast<float>(x[2 * pair + 1]);
    float c = cos_vals[position * half_dim + frequency];
    float s = sin_vals[position * half_dim + frequency];
    float out_real = metal::precise::fma(real, c, 0.0f)
                   - metal::precise::fma(imag, s, 0.0f);
    float out_imag = metal::precise::fma(real, s, 0.0f)
                   + metal::precise::fma(imag, c, 0.0f);
    out[2 * pair] = static_cast<T>(out_real);
    out[2 * pair + 1] = static_cast<T>(out_imag);
"""

_kernel = None
_validated: dict[str, bool] = {}


def _eligible(x, cos_vals, sin_vals) -> bool:
    return (mx.default_device() == mx.gpu and mx.metal.is_available()
            and x.ndim == 4 and all(x.shape) and x.shape[-1] % 2 == 0
            and x.dtype == mx.bfloat16
            and cos_vals.dtype == sin_vals.dtype == mx.float32
            and cos_vals.shape == sin_vals.shape == (x.shape[1], x.shape[-1] // 2))


def fused_rope(x, cos_vals, sin_vals):
    """Unchecked kernel for parity tests; production uses apply_rope."""
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(
            name="sdmlx_qwen21_rope_pairs",
            input_names=["x", "cos_vals", "sin_vals"],
            output_names=["out"], source=_SOURCE)
    # Reference accepts slices/transposes. Kernel indexing is contiguous B,L,H,D.
    x, cos_vals, sin_vals = map(mx.contiguous, (x, cos_vals, sin_vals))
    pairs = x.size // 2
    return _kernel(inputs=[x, cos_vals, sin_vals], template=[("T", x.dtype)],
                   grid=(pairs, 1, 1), threadgroup=(256, 1, 1),
                   output_shapes=[x.shape], output_dtypes=[x.dtype])[0]


def check_exact(reference: Callable) -> bool:
    """Local-key RNG: never consume a sampler's global random stream."""
    for batch, length, heads, dim, seed in ((2, 17, 3, 8, 7), (1, 598, 32, 128, 8)):
        x = (mx.random.normal((batch, length, heads, dim), key=mx.random.key(seed)) * 4).astype(mx.bfloat16)
        angles = mx.random.uniform(-40, 40, (length, dim // 2), key=mx.random.key(seed + 10))
        c, s = mx.cos(angles), mx.sin(angles)
        actual = fused_rope(x, c, s)
        if not bool(mx.array_equal(actual, reference(x, c, s))):
            return False
        if not bool(mx.array_equal(actual, mx.compile(reference)(x, c, s))):
            return False
    return True


def apply_rope(x, cos_vals, sin_vals, reference: Callable):
    if not _eligible(x, cos_vals, sin_vals):
        return reference(x, cos_vals, sin_vals)
    # Arithmetic proof is machine/runtime-specific. No graph/weight cache here.
    key = str(x.dtype)
    if key not in _validated:
        try:
            _validated[key] = check_exact(reference)
        except (RuntimeError, ValueError):
            _validated[key] = False
    if not _validated[key]:
        return reference(x, cos_vals, sin_vals)
    return fused_rope(x, cos_vals, sin_vals)


def status() -> dict:
    return {"validated": dict(_validated), "kernel_created": _kernel is not None,
            "fast_dtype": "BF16", "device": str(mx.default_device())}
