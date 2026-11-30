from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
from mlx import nn


@dataclass(frozen=True, slots=True)
class Krea2Config:
    features: int = 6144
    tdim: int = 256
    txtdim: int = 2560
    heads: int = 48
    kvheads: int = 12
    multiplier: int = 4
    layers: int = 28
    patch: int = 2
    channels: int = 16
    theta: float = 1000.0
    txtheads: int = 20
    txtkvheads: int = 20
    txtlayers: int = 12


def gelu_tanh(value: mx.array) -> mx.array:
    coefficient = math.sqrt(2.0 / math.pi)
    return 0.5 * value * (1.0 + mx.tanh(coefficient * (value + 0.044715 * value**3)))


class GELUTanh(nn.Module):
    def __call__(self, value: mx.array) -> mx.array:
        return gelu_tanh(value)


class RMSNorm(nn.Module):
    def __init__(self, features: int, eps: float = 1e-5):
        super().__init__()
        self.scale = mx.zeros((features,))
        self.eps = float(eps)

    def __call__(self, value: mx.array) -> mx.array:
        dtype = value.dtype
        value_f32 = value.astype(mx.float32)
        value_f32 = value_f32 * mx.rsqrt(
            mx.mean(value_f32 * value_f32, axis=-1, keepdims=True) + self.eps
        )
        value_f32 = value_f32 * (1.0 + self.scale.astype(mx.float32))
        return value_f32.astype(dtype)


class QKNorm(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        self.qnorm = RMSNorm(head_dim)
        self.knorm = RMSNorm(head_dim)


class SwiGLU(nn.Module):
    def __init__(self, features: int, multiplier: int, multiple: int = 128):
        super().__init__()
        hidden = int(2 * features / 3) * multiplier
        hidden = multiple * ((hidden + multiple - 1) // multiple)
        self.gate = nn.Linear(features, hidden, bias=False)
        self.up = nn.Linear(features, hidden, bias=False)
        self.down = nn.Linear(hidden, features, bias=False)

    def __call__(self, value: mx.array) -> mx.array:
        return self.down(nn.silu(self.gate(value)) * self.up(value))


def _rope_frequencies(
    positions: mx.array,
    axis_dims: tuple[int, int, int],
    theta: float,
) -> tuple[mx.array, mx.array]:
    cosines: list[mx.array] = []
    sines: list[mx.array] = []
    for axis, axis_dim in enumerate(axis_dims):
        if axis_dim <= 0 or axis_dim % 2:
            raise ValueError(f"Invalid Krea 2 RoPE axis dimension: {axis_dim}")
        exponent = mx.arange(0, axis_dim, 2, dtype=mx.float32) / axis_dim
        omega = 1.0 / (theta**exponent)
        angle = positions[..., axis : axis + 1].astype(mx.float32) * omega
        cosines.append(mx.cos(angle))
        sines.append(mx.sin(angle))
    return mx.concatenate(cosines, axis=-1), mx.concatenate(sines, axis=-1)


def _apply_rope(value: mx.array, cosine: mx.array, sine: mx.array) -> mx.array:
    batch, heads, length, dim = value.shape
    pairs = value.astype(mx.float32).reshape(batch, heads, length, dim // 2, 2)
    first, second = pairs[..., 0], pairs[..., 1]
    cosine = cosine[:, None]
    sine = sine[:, None]
    rotated = mx.stack(
        (first * cosine - second * sine, first * sine + second * cosine),
        axis=-1,
    )
    return rotated.reshape(batch, heads, length, dim).astype(value.dtype)


class Attention(nn.Module):
    def __init__(self, features: int, heads: int, kvheads: int | None = None):
        super().__init__()
        self.heads = int(heads)
        self.kvheads = int(kvheads if kvheads is not None else heads)
        self.head_dim = features // heads
        self.scale = self.head_dim**-0.5
        self.wq = nn.Linear(features, self.heads * self.head_dim, bias=False)
        self.wk = nn.Linear(features, self.kvheads * self.head_dim, bias=False)
        self.wv = nn.Linear(features, self.kvheads * self.head_dim, bias=False)
        self.gate = nn.Linear(features, features, bias=False)
        self.qknorm = QKNorm(self.head_dim)
        self.wo = nn.Linear(features, features, bias=False)

    def __call__(
        self,
        value: mx.array,
        cosine: mx.array | None = None,
        sine: mx.array | None = None,
        mask: mx.array | None = None,
    ) -> mx.array:
        batch, length, _ = value.shape
        query = self.wq(value).reshape(batch, length, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        key = self.wk(value).reshape(batch, length, self.kvheads, self.head_dim).transpose(0, 2, 1, 3)
        val = self.wv(value).reshape(batch, length, self.kvheads, self.head_dim).transpose(0, 2, 1, 3)
        gate = mx.sigmoid(self.gate(value))
        query = self.qknorm.qnorm(query)
        key = self.qknorm.knorm(key)
        if cosine is not None and sine is not None:
            query = _apply_rope(query, cosine, sine)
            key = _apply_rope(key, cosine, sine)
        attended = mx.fast.scaled_dot_product_attention(
            query,
            key,
            val,
            scale=self.scale,
            mask=mask,
        )
        attended = attended.transpose(0, 2, 1, 3).reshape(batch, length, self.heads * self.head_dim)
        return self.wo(attended * gate)


class DoubleSharedModulation(nn.Module):
    def __init__(self, features: int):
        super().__init__()
        self.lin = mx.zeros((6 * features,))

    def __call__(self, vector: mx.array) -> tuple[mx.array, ...]:
        return tuple(mx.split(vector + self.lin, 6, axis=-1))


class SimpleModulation(nn.Module):
    def __init__(self, features: int):
        super().__init__()
        self.lin = mx.zeros((2, features))

    def __call__(self, vector: mx.array) -> tuple[mx.array, mx.array]:
        scale, shift = mx.split(vector + self.lin[None], 2, axis=1)
        return scale, shift


class SingleStreamBlock(nn.Module):
    def __init__(self, features: int, heads: int, multiplier: int, kvheads: int):
        super().__init__()
        self.mod = DoubleSharedModulation(features)
        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(features, heads, kvheads)
        self.mlp = SwiGLU(features, multiplier)

    def __call__(
        self,
        value: mx.array,
        vector: mx.array,
        cosine: mx.array,
        sine: mx.array,
        mask: mx.array | None,
    ) -> mx.array:
        prescale, preshift, pregate, postscale, postshift, postgate = self.mod(vector)
        value = value + pregate * self.attn(
            (1.0 + prescale) * self.prenorm(value) + preshift,
            cosine,
            sine,
            mask,
        )
        return value + postgate * self.mlp(
            (1.0 + postscale) * self.postnorm(value) + postshift
        )


class TextFusionBlock(nn.Module):
    def __init__(self, features: int, heads: int, multiplier: int, kvheads: int):
        super().__init__()
        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(features, heads, kvheads)
        self.mlp = SwiGLU(features, multiplier)

    def __call__(self, value: mx.array, mask: mx.array | None = None) -> mx.array:
        value = value + self.attn(self.prenorm(value), mask=mask)
        return value + self.mlp(self.postnorm(value))


class TextFusionTransformer(nn.Module):
    def __init__(self, selected_layers: int, features: int, heads: int, multiplier: int, kvheads: int):
        super().__init__()
        self.layerwise_blocks = [TextFusionBlock(features, heads, multiplier, kvheads) for _ in range(2)]
        self.projector = nn.Linear(selected_layers, 1, bias=False)
        self.refiner_blocks = [TextFusionBlock(features, heads, multiplier, kvheads) for _ in range(2)]

    def __call__(self, value: mx.array, mask: mx.array | None = None) -> mx.array:
        batch, length, selected_layers, features = value.shape
        value = value.reshape(batch * length, selected_layers, features)
        for block in self.layerwise_blocks:
            value = block(value)
        value = value.reshape(batch, length, selected_layers, features).transpose(0, 1, 3, 2)
        value = self.projector(value)[..., 0]
        for block in self.refiner_blocks:
            value = block(value, mask)
        return value


class LastLayer(nn.Module):
    def __init__(self, features: int, patch: int, channels: int):
        super().__init__()
        self.norm = RMSNorm(features)
        self.linear = nn.Linear(features, patch * patch * channels, bias=True)
        self.modulation = SimpleModulation(features)

    def __call__(self, value: mx.array, timestep: mx.array) -> mx.array:
        scale, shift = self.modulation(timestep)
        return self.linear((1.0 + scale) * self.norm(value) + shift)


def timestep_embedding(
    timestep: mx.array,
    dimensions: int,
    period: float = 10_000.0,
    factor: float = 1_000.0,
) -> mx.array:
    half = dimensions // 2
    frequencies = mx.exp(
        -math.log(period) * mx.arange(half, dtype=mx.float32) / half
    )
    angle = (timestep.astype(mx.float32) * factor)[:, None, None] * frequencies
    return mx.concatenate((mx.cos(angle), mx.sin(angle)), axis=-1)


def pairwise_valid_mask(valid: mx.array) -> mx.array:
    valid = valid.astype(mx.bool_)
    return valid[:, None, :, None] & valid[:, None, None, :]


class Krea2Transformer(nn.Module):
    def __init__(self, config: Krea2Config | None = None):
        super().__init__()
        self.config = config or Krea2Config()
        cfg = self.config
        head_dim = cfg.features // cfg.heads
        unit = head_dim // 16
        self.axis_dims = (head_dim - 12 * unit, 6 * unit, 6 * unit)
        if sum(self.axis_dims) != head_dim or any(dim <= 0 or dim % 2 for dim in self.axis_dims):
            raise ValueError(f"Invalid Krea 2 RoPE axes for head_dim={head_dim}: {self.axis_dims}")

        self.first = nn.Linear(cfg.channels * cfg.patch**2, cfg.features, bias=True)
        self.blocks = [
            SingleStreamBlock(cfg.features, cfg.heads, cfg.multiplier, cfg.kvheads)
            for _ in range(cfg.layers)
        ]
        self.tmlp = [
            nn.Linear(cfg.tdim, cfg.features),
            GELUTanh(),
            nn.Linear(cfg.features, cfg.features),
        ]
        self.txtfusion = TextFusionTransformer(
            cfg.txtlayers,
            cfg.txtdim,
            cfg.txtheads,
            cfg.multiplier,
            cfg.txtkvheads,
        )
        self.txtmlp = [
            RMSNorm(cfg.txtdim),
            nn.Linear(cfg.txtdim, cfg.features),
            GELUTanh(),
            nn.Linear(cfg.features, cfg.features),
        ]
        self.last = LastLayer(cfg.features, cfg.patch, cfg.channels)
        self.tproj = [GELUTanh(), nn.Linear(cfg.features, cfg.features * 6)]

    @staticmethod
    def _sequence(layers: list[nn.Module], value: mx.array) -> mx.array:
        for layer in layers:
            value = layer(value)
        return value

    def __call__(
        self,
        image: mx.array,
        context: mx.array,
        timestep: mx.array,
        positions: mx.array,
        valid: mx.array,
        *,
        all_tokens_valid: bool = False,
        pad_to_multiple: int = 256,
        prepared_context: mx.array | None = None,
        prepared_rope: tuple[mx.array, mx.array] | None = None,
    ) -> mx.array:
        image = self.first(image)
        time_embed = self._sequence(
            self.tmlp,
            timestep_embedding(timestep, self.config.tdim).astype(image.dtype),
        )
        time_vector = self._sequence(self.tproj, time_embed)

        text_length = context.shape[1]
        text_mask = None if all_tokens_valid else pairwise_valid_mask(valid[:, :text_length])
        context = self.prepare_context(context, text_mask) if prepared_context is None else prepared_context
        image_length = image.shape[1]
        combined = mx.concatenate((context, image), axis=1)

        if pad_to_multiple < 0:
            raise ValueError("pad_to_multiple must be non-negative")
        full_length = combined.shape[1]
        pad_length = (-full_length) % pad_to_multiple if pad_to_multiple > 1 else 0
        if pad_length:
            combined = mx.pad(combined, ((0, 0), (0, pad_length), (0, 0)))
            valid = mx.pad(valid, ((0, 0), (0, pad_length)), constant_values=False)
            positions = mx.pad(positions, ((0, 0), (0, pad_length), (0, 0)))

        cosine, sine = prepared_rope if prepared_rope is not None else _rope_frequencies(positions, self.axis_dims, self.config.theta)
        mask = None if all_tokens_valid else pairwise_valid_mask(valid)
        for block in self.blocks:
            combined = block(combined, time_vector, cosine, sine, mask)
        output = self.last(combined, time_embed)
        return output[:, text_length : text_length + image_length]

    def prepare_context(self, context: mx.array, mask: mx.array | None = None) -> mx.array:
        """Text fusion/projection is independent of diffusion timestep and image."""
        return self._sequence(self.txtmlp, self.txtfusion(context, mask))

    def prepare_rope(self, positions: mx.array) -> tuple[mx.array, mx.array]:
        return _rope_frequencies(positions, self.axis_dims, self.config.theta)


def is_quantized_bulk(path: str, module: nn.Module) -> bool:
    return (
        isinstance(module, nn.Linear)
        and path.startswith("blocks.")
        and (".attn." in path or ".mlp." in path)
    )
