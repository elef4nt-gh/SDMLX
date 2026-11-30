"""Compact Comfy source weights, transient reference-precision Linear compute.

No affine re-quantization, dense model cache or activation quantization. The
CPU ConvRot inverse deliberately preserves the established M5 reference gate.
"""
from functools import lru_cache
import numpy as np
import mlx.core as mx
from mlx import nn


@lru_cache(maxsize=2)
def fp8_lut(fmt):
    raw = np.arange(256, dtype=np.uint8)
    magnitude = (raw & 127).astype(np.int32)
    bits, bias = (3, 7) if fmt == "float8_e4m3fn" else (2, 15)
    exponent, mantissa = magnitude >> bits, magnitude & ((1 << bits)-1)
    value = np.where(exponent == 0, mantissa * 2.**(1-bias-bits),
                     (1 + mantissa / 2.**bits) * 2.**(exponent-bias)).astype(np.float32)
    if fmt == "float8_e4m3fn":
        value[magnitude == 127] = np.nan
    elif fmt == "float8_e5m2":
        value[(exponent == 31) & (mantissa == 0)] = np.inf
        value[(exponent == 31) & (mantissa != 0)] = np.nan
    else:
        raise ValueError(f"Unsupported FP8 format: {fmt}")
    value = np.where(raw & 128, -value, value)
    return mx.array(value)


@lru_cache(maxsize=8)
def hadamard(size):
    h4 = np.array([[1,1,1,-1], [1,1,-1,1], [1,-1,1,1], [-1,1,1,1]], dtype=np.float32)
    h = h4
    while h.shape[0] < size:
        h = np.kron(h, h4)
    if h.shape[0] != size:
        raise ValueError("ConvRot group must be a power of four")
    return mx.array(h / np.float32(size**.5))


class SourceQuantizedLinear(nn.Module):
    """Logical [out,in] shape retained, resident payload is one byte per weight."""
    def __init__(self, weight, scale, plan):
        super().__init__()
        self.weight, self.weight_scale = weight, scale
        self._format = plan["format"]
        self._convrot = plan["convrot"]
        self._group = plan["convrot_groupsize"]
        expected = mx.int8 if self._format == "int8_tensorwise" else mx.uint8
        if weight.dtype != expected or weight.ndim != 2 or scale.dtype != mx.float32 or \
                scale.shape not in ((), (1,), (weight.shape[0], 1)):
            raise ValueError("Invalid compact Linear payload/scale")

    def compute_weight(self, dtype=mx.bfloat16):
        if self._format != "int8_tensorwise":
            # Comfy eager FP8 casts the scale before multiplying.
            return fp8_lut(self._format)[self.weight].astype(dtype) * self.weight_scale.astype(dtype)
        value = self.weight.astype(mx.float32) * self.weight_scale
        if self._convrot:
            n, k = self.weight.shape
            value = mx.matmul(value.reshape(n, k//self._group, self._group),
                              hadamard(self._group).T, stream=mx.cpu).reshape(n, k)
        return value.astype(dtype)

    def __call__(self, x):
        weight = self.compute_weight(x.dtype)
        # Bound temporary dense storage to this layer even in a lazy block graph.
        mx.eval(weight)
        result = x @ weight.T
        mx.eval(result)
        return result


def install_linears(model, replacements):
    """Replace validated logical Linear targets (including Sequential/list slots)."""
    pending = []
    for name, layer in replacements.items():
        parts = name.removesuffix(".weight").split(".")
        parent = model
        for part in parts[:-1]:
            parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
        leaf = parts[-1]
        base = parent[int(leaf)] if leaf.isdigit() else getattr(parent, leaf)
        if type(base) is not nn.Linear or base.weight.shape != layer.weight.shape or "bias" in base:
            raise ValueError(f"Quantized target is not a matching biasless Linear: {name}")
        pending.append((parent, leaf, layer))
    for parent, leaf, layer in pending:
        if leaf.isdigit():
            parent[int(leaf)] = layer
        else:
            setattr(parent, leaf, layer)
