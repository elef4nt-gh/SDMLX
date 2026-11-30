"""Comfy dense-fallback reconstruction followed by native MLX encoding.

Format reference: Comfy-Org/comfy-kitchen (Apache-2.0), eager int8 and
w4a8_int8 implementations. No CUDA activation-quantization parity claim.
"""
import numpy as np

from .ltx2_conversion.safetensors_io import read_array, read_raw, decode_float8_e4m3


def _hadamard(mx, size):
    h4 = np.array([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=np.float32)
    h = h4
    while h.shape[0] < size:
        h = np.kron(h, h4)
    if h.shape[0] != size:
        raise ValueError("ConvRot requires a power-of-four group.")
    return mx.array(h / np.float32(size ** 0.5))


def decode(plan):
    import mlx.core as mx
    record, layer = plan["record"], plan["layer"]
    if layer is None:
        dtype = {"F16": mx.float16, "BF16": mx.bfloat16, "F32": mx.float32}[record.dtype]
        return mx.array(read_array(record)).astype(dtype)
    config, sidecars = layer["config"], layer["sidecars"]
    def side(name):
        item = sidecars[name]
        value = read_array(item)
        if name == "weight_s_rel" and item.dtype == "U8":
            value = decode_float8_e4m3(value)
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite quantization sidecar: {item.key}")
        return mx.array(value, dtype=mx.float32)
    n, k = layer["shape"]
    if layer["format"] == "int8_tensorwise":
        weight = mx.array(read_raw(record), dtype=mx.float32) * side("weight_scale")
        rotate = config.get("convrot", False)
    else:
        packed = mx.array(read_raw(record).view(np.uint8))
        codes = mx.stack((packed & 15, packed >> 4), axis=-1).reshape(n, k).astype(mx.int32)
        values = side("weight_codebook")[codes] if "weight_codebook" in sidecars else codes.astype(mx.float32) - 8
        group = config.get("group_size", 16)
        values = values.reshape(n, k // group, group) * side("weight_s_rel")[..., None]
        values = mx.clip(mx.round(values), -127, 127)
        weight = values * side("weight_s_channel")[:, None, None]
        if "weight_correction" in sidecars:
            weight = weight + side("weight_correction").T[..., None]
        # Comfy eager reconstruction casts before inverse W4 rotation.
        weight = weight.reshape(n, k).astype(mx.bfloat16).astype(mx.float32)
        rotate = True
    if rotate:
        size = config.get("convrot_groupsize", 256)
        # Offline format reconstruction requires real FP32 accumulation.
        # M5 Metal FP32 matmul differs from Comfy CPU by up to 1 BF16 ULP
        # on real INT8 rows; CPU matmul matched exactly in the recorded gate.
        # This does not alter inference kernels or the protected runtime.
        weight = mx.matmul(weight.reshape(n, k // size, size), _hadamard(mx, size).T,
                           stream=mx.cpu).reshape(n, k)
    return weight.astype(mx.bfloat16)
