"""Read GGUF diffusion weights one tensor at a time, retaining affine matrices."""
import math

import gguf
import mlx.core as mx
import mlx.nn as nn
import numpy as np


AFFINE_BITS = {"Q4_0": 4, "Q4_1": 4, "Q4_K": 4, "Q5_K": 8, "IQ4_NL": 8, "Q8_0": 8}


class GGUFLinear(nn.QuantizedLinear):
    """Install packed arrays directly and retain the activation precision."""

    def __init__(self, arrays, bits, bias=None):
        nn.Module.__init__(self)
        self.group_size, self.bits, self.mode = 32, bits, "affine"
        self.weight, self.scales, self.biases = arrays
        if bias is not None:
            self.bias = bias
        self.freeze()

    def __call__(self, x):
        # BF16 activations with FP16 scales otherwise propagate FP32 through
        # subsequent attention and residual blocks on MLX.
        return super().__call__(x).astype(x.dtype)


def open_reader(path):
    reader = gguf.GGUFReader(str(path))
    if reader.endianess != gguf.GGUFEndian.LITTLE:
        raise ValueError("SDMLX supports little-endian GGUF weights")
    return reader


def logical_shape(reader, tensor):
    field = reader.get_field("comfy.gguf.orig_shape." + tensor.name)
    if field is None:
        return tuple(map(int, reversed(tensor.shape)))
    if field.types != [gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT32]:
        raise ValueError(f"Invalid GGUF shape metadata for {tensor.name}")
    shape = tuple(int(field.parts[i].item()) for i in field.data)
    if any(n <= 0 for n in shape) or math.prod(shape) != int(tensor.n_elements):
        raise ValueError(f"Inconsistent GGUF logical shape for {tensor.name}")
    return shape


def affine_bits(tensor, shape):
    bits = AFFINE_BITS.get(tensor.tensor_type.name)
    if bits and len(shape) == 2:
        block_size, _ = gguf.GGML_QUANT_SIZES[tensor.tensor_type]
        if shape[1] % block_size == 0:
            return bits
    return None


def _affine_blocks(blocks, kind):
    scale = blocks[:, :2].copy().view('<f2').astype(np.float32)
    if kind == "Q8_0":
        return blocks[:, 2:] ^ np.uint8(128), scale, -128 * scale

    if kind in {"Q4_K", "Q5_K"}:
        minimum = blocks[:, 2:4].copy().view('<f2').astype(np.float32)
        factors, offsets = gguf.quants.Q4_K.get_scale_min(blocks[:, 4:16])
        scale, bias = scale * factors, -minimum * offsets
        offset = 48 if kind == "Q5_K" else 16
        nibbles = blocks[:, offset:].reshape(-1, 32)
    elif kind == "Q4_1":
        bias = blocks[:, 2:4].copy().view('<f2')
        nibbles = blocks[:, 4:]
    else:
        bias = (-128 if kind == "IQ4_NL" else -8) * scale
        nibbles = blocks[:, 2:]
    codes = np.concatenate((nibbles & 15, nibbles >> 4), axis=1)
    if kind == "Q5_K":
        shifts = np.arange(8, dtype=np.uint8)[None, :, None]
        high = (blocks[:, None, 16:48] >> shifts) & 1
        return codes.reshape(-1, 8, 32) | (high << 4), scale, bias
    if kind == "IQ4_NL":
        lut = (np.asarray(gguf.quants.IQ4_NL.kvalues, dtype=np.int16) + 128).astype(np.uint8)
        return lut[codes], scale, bias
    # GGML places two half-blocks in each byte. MLX packs adjacent codes.
    return codes[:, ::2] | (codes[:, 1::2] << 4), scale, bias


def affine_weight(tensor, shape, dtype, rows=None):
    """Return MLX packed words, scales and offsets. Never build a dense matrix."""
    bits = affine_bits(tensor, shape)
    if bits is None:
        raise ValueError(f"Cannot pack {tensor.name} ({tensor.tensor_type.name}, {shape})")
    out_dim, width = shape
    block_size, block_bytes = gguf.GGML_QUANT_SIZES[tensor.tensor_type]
    source = tensor.data.reshape(out_dim, width // block_size, block_bytes)
    if rows is not None:
        source = source[rows]
    words = np.empty((len(source), width * bits // 32), dtype=np.uint32)
    scales = np.empty((len(source), width // 32), dtype=np.float32)
    biases = np.empty_like(scales)
    # Bound conversion scratch even for large fused projections.
    chunk = max(1, (1024 * 1024) // width)
    for start in range(0, len(source), chunk):
        section = slice(start, start + chunk)
        blocks = source[section]
        packed, scale, bias = _affine_blocks(blocks.reshape(-1, block_bytes), tensor.tensor_type.name)
        if not (np.isfinite(scale).all() and np.isfinite(bias).all()):
            raise ValueError(f"Nonfinite GGUF scale or offset in {tensor.name}")
        if dtype == mx.float16 and (np.abs(scale).max() > 65504 or np.abs(bias).max() > 65504):
            raise ValueError(f"GGUF scale or offset exceeds FP16 range in {tensor.name}")
        words[section] = np.ascontiguousarray(packed).view('<u4').reshape(len(blocks), -1)
        scales[section] = scale.reshape(len(blocks), -1)
        biases[section] = bias.reshape(len(blocks), -1)
    result = mx.array(words), mx.array(scales, dtype=dtype), mx.array(biases, dtype=dtype)
    mx.eval(*result)
    return result
