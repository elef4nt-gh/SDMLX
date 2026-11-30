"""Native Comfy text operators; raw quant storage, bounded dense reconstruction.

Diagnostic candidate. INT8 Linear weights reconstruct directly in FP32; embedding
rows reconstruct in the detected BF16 storage dtype before FP32 output. Neither
operation retains a dense reconstructed matrix. Historical TensorFile.tensor is
deliberately unchanged.
"""
import numpy as np
import warnings
import mlx.core as mx
from mlx import nn
from .tensor_io import hadamard, fp8


def inverse_convrot(value, descriptor):
    if descriptor.get('convrot', False):
        size = descriptor.get('convrot_groupsize', 256)
        if type(size) is not int or size < 4 or value.shape[-1] % size:
            raise ValueError('Invalid native Comfy INT8 ConvRot geometry')
        # Same regular Hadamard basis and transpose as comfy_kitchen eager.
        value = (value.reshape(-1, value.shape[-1] // size, size) @ hadamard(size).T).reshape(value.shape)
    return value


class ComfyInt8Weight(nn.Module):
    def __init__(self, file, key):
        super().__init__()
        descriptor = file.descriptor(key)
        if descriptor is None or descriptor['format'] != 'int8_tensorwise':
            raise ValueError('Native Comfy text quantization currently requires INT8; use the explicit historical HF contract for W4')
        raw = file.raw(key)
        if raw.ndim != 2 or file.header[key]['dtype'] != 'I8':
            raise ValueError('Native Comfy INT8 weight must be a signed matrix')
        base = key.removesuffix('.weight')
        if base + '.weight_correction' in file.header:
            raise ValueError('INT8 weight correction is unsupported')
        scale = file.array(base + '.weight_scale')
        if scale.shape not in {(), (raw.shape[0], 1)} or not np.isfinite(scale).all():
            raise ValueError('Invalid native Comfy INT8 scales')
        if descriptor.get('convrot', False):
            size = descriptor.get('convrot_groupsize', 256)
            if type(size) is not int or size < 4 or raw.shape[-1] % size or size & (size - 1) or (size.bit_length()-1) % 2:
                raise ValueError('Native Comfy ConvRot group must be a power of four dividing the input')
        self.qdata = mx.array(raw, dtype=mx.int8)
        self.scale = mx.array(scale, dtype=mx.float32)
        self._descriptor = dict(descriptor)
        self._shape = tuple(raw.shape)
        mx.eval(self.qdata, self.scale)

    def reconstruct(self):
        return inverse_convrot(self.qdata.astype(mx.float32) * self.scale, self._descriptor)


class ComfyInt8Linear(ComfyInt8Weight):
    def __call__(self, inputs):
        dense = self.reconstruct()
        out = inputs.astype(mx.float32) @ dense.T
        # Bound lazy graph lifetime: no later layer can retain this dense matrix.
        mx.eval(out)
        return out


class ComfyW4Linear(nn.Module):
    """Native eager W4A8 reconstruction with FP32 before/after inverse ConvRot."""
    def __init__(self, file, key):
        super().__init__()
        descriptor = file.descriptor(key)
        if descriptor is None or descriptor['format'] != 'asym_w4a8_int8' or descriptor.get('convrot') is not True:
            raise ValueError('Native Comfy W4 requires its declared ConvRot basis')
        raw = file.raw(key)
        if raw.ndim != 2 or file.header[key]['dtype'] not in {'I8', 'U8'}:
            raise ValueError('Invalid native Comfy packed W4 matrix')
        n, half_k = raw.shape
        k = 2 * half_k
        group = descriptor.get('group_size', 16)
        rotation = descriptor.get('convrot_groupsize', 256)
        if type(group) is not int or group != 16 or k % group:
            raise ValueError('Unsupported native Comfy W4 group')
        if type(rotation) is not int or rotation < 4 or k % rotation or rotation & (rotation-1) or (rotation.bit_length()-1) % 2:
            raise ValueError('Invalid native Comfy W4 ConvRot group')
        base = key.removesuffix('.weight')
        if base + '.weight_correction' in file.header:
            # Native ops leaves this key unexpected under strict=False, then
            # reports it without adding it to the layout's params.correction.
            warnings.warn('Native Comfy text contract ignores unused W4 weight_correction; the historical HF contract applies it', RuntimeWarning)
        def side(name):
            full = base + '.' + name
            value = fp8(file.raw(full)) if name == 'weight_s_rel' and file.header[full]['dtype'] == 'U8' else file.array(full)
            if not np.isfinite(value).all():
                raise ValueError(f'Nonfinite native Comfy W4 sidecar: {full}')
            return value
        codebook, rel, channel = (side(name) for name in ('weight_codebook', 'weight_s_rel', 'weight_s_channel'))
        if codebook.shape != (16,) or rel.shape != (n, k//group) or channel.shape != (n,):
            raise ValueError('Invalid native Comfy W4 sidecar geometry')
        self.packed = mx.array(raw.view(np.uint8), dtype=mx.uint8)
        self.codebook = mx.array(codebook, dtype=mx.float32)
        self.rel = mx.array(rel, dtype=mx.float32)
        self.channel = mx.array(channel, dtype=mx.float32)
        self._descriptor = dict(descriptor)
        self._shape, self._group = (n, k), group
        mx.eval(self.packed, self.codebook, self.rel, self.channel)

    def reconstruct(self):
        n, k = self._shape
        codes = mx.stack((self.packed & 15, self.packed >> 4), -1).reshape(n, k).astype(mx.int32)
        grouped = self.codebook[codes].reshape(n, k//self._group, self._group) * self.rel[..., None]
        weight = (mx.clip(mx.round(grouped), -127, 127) * self.channel[:, None, None]).reshape(n, k)
        return inverse_convrot(weight, self._descriptor)

    def __call__(self, inputs):
        out = inputs.astype(mx.float32) @ self.reconstruct().T
        mx.eval(out)
        return out


class ComfyInt8Embedding(ComfyInt8Weight):
    def __init__(self, file, key, storage_dtype):
        super().__init__(file, key)
        self._storage_dtype = storage_dtype

    def __call__(self, ids):
        rows = self.qdata[ids].astype(mx.float32)
        scales = self.scale if self.scale.ndim == 0 else self.scale[ids]
        rows = inverse_convrot(rows * scales, self._descriptor)
        out = rows.astype(self._storage_dtype).astype(mx.float32)
        mx.eval(out)
        return out


class ComfyDenseEmbedding(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def __call__(self, ids):
        return self.weight[ids].astype(mx.float32)


class ComfyDenseLinear(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def __call__(self, inputs):
        out = inputs.astype(mx.float32) @ self.weight.astype(mx.float32).T
        mx.eval(out)
        return out


class ComfyDenseConv1d(nn.Module):
    def __init__(self, weight, original):
        super().__init__()
        self.weight = weight
        self._stride = original.stride
        self._padding = original.padding
        self._dilation = original.dilation
        self._groups = original.groups

    def __call__(self, inputs):
        out = mx.conv1d(inputs.astype(mx.float32), self.weight.astype(mx.float32),
                        self._stride, self._padding, self._dilation, self._groups)
        mx.eval(out)
        return out
