"""MOSS DiT candidate with explicit native-Comfy derived-input support.

Product integration must supply native timestep/rotary arrays together. The
local builders below retain historical HF constants for existing diagnostic
callers; those fallback constants do not establish native-Comfy parity.
"""
import numpy as np
from functools import lru_cache
import mlx.core as mx
from mlx import nn
from .contract import Config, admit_transformer, header
from .arithmetic import sigmoid, silu


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = mx.ones((dim,))

    def __call__(self, x):
        y = mx.fast.rms_norm(x.astype(mx.float32), None, 1e-6)
        return y.astype(x.dtype) * self.weight


def situ(hidden, gate):
    # Keep every original BF16 operation boundary. Only sigmoid's internal
    # exponential/reciprocal is FP32, as in Torch CPU and CUDA.
    return (4 * mx.tanh(gate / 4) * sigmoid(gate)) * (25 * mx.tanh(hidden / 25))


class ReferenceSiLU(nn.Module):
    def __call__(self,x):
        return silu(x)


class TimeLinear(nn.Linear):
    """Keep bias inside the FP32 accumulator before the BF16 output store.

    MLX ordinary GEMV otherwise stores its dot in BF16 before adding bias.
    Only the four small time/modulation projections use this implementation;
    checkpoint tensors retain their original storage precision.
    """
    def __call__(self,x):
        if self.weight.dtype==mx.bfloat16:
            return mx.addmm(self.bias.astype(mx.float32),x,self.weight.T).astype(x.dtype)
        return super().__call__(x)


def modulated_rms_norm(x, norm, scale, shift):
    """Native Comfy inference order, including each BF16 modulation boundary.

    Plain weighted RMSNorm remains unchanged. Comfy folds the affine weight
    into scale before applying weightless RMSNorm and adaptive modulation.
    """
    folded_scale = norm.weight * (1 + scale) - 1
    normalized = mx.fast.rms_norm(x.astype(mx.float32), None, 1e-6).astype(x.dtype)
    return normalized * (1 + folded_scale) + shift


def gated_residual(x, y, gate):
    """Match measured native MPS addcmul rounding for gated residuals only."""
    return (x.astype(mx.float32) + y.astype(mx.float32) * gate.astype(mx.float32)).astype(x.dtype)


def validate_derived_inputs(timestep_features, rotary_sin_cos, *, batch, freq_dim,
                            image_tokens, text_lengths, head_dim):
    """Validate explicit native-derived arrays without changing mask semantics."""
    time = mx.array(timestep_features)
    rope = mx.array(rotary_sin_cos)
    if time.dtype != mx.float32 or time.shape != (batch, freq_dim):
        raise ValueError("MOSS native timestep features require FP32 [batch, freq_dim]")
    lengths = tuple(int(length) for length in text_lengths)
    if len(lengths) != batch or len(set(lengths)) != 1 or lengths[0] < 1:
        raise ValueError("MOSS shared native rotary requires equal nonempty text lengths")
    if rope.dtype != mx.float32 or rope.shape != (1, image_tokens + lengths[0], head_dim):
        raise ValueError("MOSS native rotary requires FP32 [1, image+text tokens, head_dim]")
    if not bool(mx.all(mx.isfinite(time))) or not bool(mx.all(mx.isfinite(rope))):
        raise ValueError("MOSS native derived arrays must be finite")
    return time, rope


def rotate(x, rope):
    # Native MPS kitchen eager keeps pe in FP32, rotates in FP32, then casts.
    dtype = x.dtype
    x = x.astype(mx.float32)
    sin, cos = mx.split(rope.astype(mx.float32), 2, axis=-1)
    sin = mx.concatenate((sin, sin), -1)[..., None, :]
    cos = mx.concatenate((cos, cos), -1)[..., None, :]
    a, b = mx.split(x, 2, axis=-1)
    return (x * cos + mx.concatenate((-b, a), -1) * sin).astype(dtype)


@lru_cache(maxsize=16)
def native_attention_scale(head_dim, dtype):
    # PyTorch MPS baddbmm creates alpha in batch1.scalar_type (pinned
    # LinearAlgebra.mm), while retaining its product until the final store.
    return float(mx.array(head_dim ** -.5, dtype=dtype).item())


def native_attention(q, k, v, *, query_chunk=256):
    """Native MPS sub-quad's ordinary one-KV-chunk rounding, bounded queries.

    Inputs are BHND. This preserves BF16 scaled scores and probabilities;
    generic fused SDPA omits these native stores. Query slicing bounds memory
    without slicing the softmax reduction over keys.
    """
    scale = native_attention_scale(q.shape[-1], q.dtype)
    kt = k.swapaxes(-1, -2)
    zero = mx.array(0, dtype=mx.float32)
    outputs = []
    for start in range(0, q.shape[-2], query_chunk):
        scores = mx.addmm(zero, q[..., start:start+query_chunk, :], kt,
                         alpha=scale, beta=0).astype(q.dtype)
        probabilities = mx.softmax(scores.astype(mx.float32), axis=-1).astype(v.dtype)
        out = probabilities @ v
        mx.eval(out)
        outputs.append(out)
        del scores, probabilities
    return mx.concatenate(outputs, axis=-2)


def attention(q, k, v, rope, heads, *, reference=None, capture=None):
    shape = (*q.shape[:2], heads, q.shape[-1] // heads)
    q = rotate(q.reshape(shape), rope).transpose(0, 2, 1, 3).astype(v.dtype)
    k = rotate(k.reshape(shape), rope).transpose(0, 2, 1, 3).astype(v.dtype)
    v = v.reshape(shape).transpose(0, 2, 1, 3)
    if capture is not None:
        capture.append((k, v))
    if reference is not None:
        k = mx.concatenate((k, reference[0]), axis=2)
        v = mx.concatenate((v, reference[1]), axis=2)
    out = native_attention(q, k, v)
    return out.transpose(0, 2, 1, 3).reshape(*shape[:2], -1)


def rotary(height, width, text_length, head_dim, base=10000.):
    # CPU FP32 construction of the derived constants, exactly as the HF release.
    bands = 1 / np.power(np.float32(base), np.arange(head_dim // 8, dtype=np.float32) / (head_dim // 8))
    h, w = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    image = np.stack((np.zeros_like(h), np.full_like(h, text_length), h, w), -1).reshape(-1, 4).astype(np.float32)
    image[:, 2] -= (height - 1) / 2
    image[:, 3] -= (width - 1) / 2
    text = np.zeros((text_length, 4), np.float32)
    text[:, 1] = np.arange(text_length)
    phase = mx.array(np.concatenate((image, text), 0)[..., None] * bands)
    return mx.concatenate((mx.sin(phase), mx.cos(phase)), -2).reshape(1, height*width+text_length, head_dim)


def time_features(times, dim):
    # MPS/MLX have no FP64 GPU path. Only this 256-element derived sinusoid is
    # built on CPU with the reference FP64 math, then transferred as FP32.
    times = np.asarray(times, dtype=np.float32).reshape(-1)
    freq = 10000. ** (-np.arange(dim // 2, dtype=np.float64) / (dim // 2))
    phase = times.astype(np.float64)[:, None] * freq
    return mx.array(np.concatenate((np.cos(phase), np.sin(phase)), -1).astype(np.float32))


class TextBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, f = c.dim, c.ffn_dim
        self.heads = c.num_heads
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.q_norm, self.k_norm = RMSNorm(d // self.heads), RMSNorm(d // self.heads)
        self.qkv, self.proj = nn.Linear(d, 3*d), nn.Linear(d, d)
        self.ffn_gate, self.ffn_up, self.ffn_down = nn.Linear(d, f), nn.Linear(d, f), nn.Linear(f, d)

    def __call__(self, x, rope):
        q, k, v = mx.split(self.qkv(self.norm1(x)), 3, -1)
        shape = (*q.shape[:2], self.heads, -1)
        q = self.q_norm(q.reshape(shape)).reshape(*q.shape)
        k = self.k_norm(k.reshape(shape)).reshape(*k.shape)
        x = x + self.proj(attention(q, k, v, rope, self.heads))
        y = self.norm2(x)
        return x + self.ffn_down(situ(self.ffn_up(y), self.ffn_gate(y)))


class TextProjection(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.proj = nn.Linear(c.text_dim, c.dim)
        self.blocks = [TextBlock(c) for _ in range(2)]

    def __call__(self, x, rope, observer=None):
        x = self.proj(x.astype(self.proj.weight.dtype))
        if observer is not None:observer('text.proj',x)
        for index,b in enumerate(self.blocks):
            x = b(x, rope)
            if observer is not None:observer('text.block.'+str(index),x)
        return x


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, f = c.dim, c.ffn_dim
        self.heads = c.num_heads
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.q_norm, self.k_norm = RMSNorm(d // self.heads), RMSNorm(d // self.heads)
        self.proj = {k: nn.Linear(d, d, bias=False) for k in ("q", "k", "v", "o")}
        self.proj.update(ffn_up_gate=nn.Linear(d, 2*f, bias=False), ffn_down=nn.Linear(f, d, bias=False))

    def __call__(self, x, rope, mod, *, reference=None, capture=None):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = [mod[:, i, None] for i in range(6)]
        dtype = self.proj["q"].weight.dtype
        y = modulated_rms_norm(x, self.norm1, scale_a, shift_a).astype(dtype)
        q, k, v = (self.proj[n](y) for n in ("q", "k", "v"))
        shape = (*q.shape[:2], self.heads, -1)
        q = self.q_norm(q.reshape(shape)).reshape(*q.shape)
        k = self.k_norm(k.reshape(shape)).reshape(*k.shape)
        x = gated_residual(x, self.proj["o"](attention(q, k, v, rope, self.heads, reference=reference, capture=capture)), gate_a)
        y = modulated_rms_norm(x, self.norm2, scale_f, shift_f).astype(dtype)
        hidden, gate = mx.split(self.proj["ffn_up_gate"](y), 2, -1)
        return gated_residual(x, self.proj["ffn_down"](situ(hidden, gate)), gate_f)


class Transformer(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self.config = config
        c, d = config, config.dim
        self.video_embedder = nn.Linear(c.latent_channels, d)
        self.text_embedder = TextProjection(c)
        self.time_embedding = [TimeLinear(c.freq_dim, d), ReferenceSiLU(), TimeLinear(d, d)]
        self.shared_block_modulation = TimeLinear(d, 6*d)
        self.layers = [Block(c) for _ in range(c.num_layers)]
        self.final_norm_video = RMSNorm(d)
        self.final_linear_video = nn.Linear(d, c.latent_channels, bias=False)
        self.video_head_modulation = TimeLinear(d, 2*d)

    def reference_keys_values(self, latent, rotary_sin_cos):
        # Isolated reference stream. At t=0 the time features are exactly
        # cos(0)=1, sin(0)=0, independently of the frequency grid.
        time = time_features([0.], self.config.freq_dim)
        for layer in self.time_embedding:
            if isinstance(layer, nn.Linear):
                time = time.astype(layer.weight.dtype)
            time = layer(time)
        mod = self.shared_block_modulation(time.astype(self.shared_block_modulation.weight.dtype)).reshape(1, 6, -1)
        batch, channels, h, w = latent.shape
        x = self.video_embedder(latent.reshape(batch, channels, h*w).transpose(0,2,1).astype(self.video_embedder.weight.dtype))
        caches = []
        for layer in self.layers:
            x = layer(x, rotary_sin_cos, mod, capture=caches)
            mx.eval(x, *caches[-1])
        return caches

    def __call__(self, latent, times, context, mask=None, skip_layers=(), observer=None,
                 *, timestep_features=None, rotary_sin_cos=None, reference_kv=None):
        c = self.config
        if latent.ndim != 4 or latent.shape[1] != c.latent_channels:
            raise ValueError("MOSS requires BCHW packed latents")
        b, _, h, w = latent.shape
        if context.ndim != 3 or context.shape[0] != b or context.shape[2] != c.text_dim:
            raise ValueError("MOSS context geometry mismatch")
        skip_layers = tuple(skip_layers)
        if any(type(i) is not int or not 0 <= i < len(self.layers) for i in skip_layers):
            raise ValueError("Invalid MOSS skip layer")
        mask = np.ones(context.shape[:2], dtype=bool) if mask is None else np.asarray(mask)
        if mask.shape != context.shape[:2] or not np.isin(mask, [0, 1]).all() or not mask.any(1).all():
            raise ValueError("MOSS requires a nonempty binary text mask for every sample")
        if (timestep_features is None) != (rotary_sin_cos is None):
            raise ValueError("MOSS native timestep and rotary arrays must be supplied together")
        native_rope = None
        if timestep_features is None:
            # Historical derived constants only; not qualified native-Comfy parity.
            time = time_features(np.broadcast_to(np.asarray(times).reshape(-1), (b,)), c.freq_dim)
        else:
            time, native_rope = validate_derived_inputs(
                timestep_features, rotary_sin_cos, batch=b, freq_dim=c.freq_dim,
                image_tokens=h*w, text_lengths=mask.astype(bool).sum(1),
                head_dim=c.dim // c.num_heads,
            )
        for index,layer in enumerate(self.time_embedding):
            if isinstance(layer, nn.Linear):
                time = time.astype(layer.weight.dtype)
            time = layer(time)
            if observer is not None:observer('time.'+str(index),time)
        time = time.astype(mx.float32)
        mod = self.shared_block_modulation(time.astype(self.shared_block_modulation.weight.dtype)).reshape(b, 6, -1)
        head = self.video_head_modulation(time.astype(self.video_head_modulation.weight.dtype)).reshape(b, 2, -1)
        if observer is not None:
            observer('modulation',mod);observer('head_modulation',head)
        outputs = []
        for i in range(b):
            ctx = context[i:i+1, np.flatnonzero(mask[i]).tolist()]
            video = latent[i:i+1].reshape(1, c.latent_channels, h*w).transpose(0, 2, 1)
            video = self.video_embedder(video.astype(self.video_embedder.weight.dtype))
            if observer is not None:observer('video',video)
            rope = (rotary(h, w, ctx.shape[1], c.dim // c.num_heads, c.rope_base).astype(video.dtype)
                    if native_rope is None else native_rope)
            text = self.text_embedder(ctx, rope[:, h*w:],observer=observer)
            x = mx.concatenate((video, text), 1)
            if observer is not None:observer('joint_input',x)
            for j, layer in enumerate(self.layers):
                if j not in skip_layers:
                    if reference_kv is None:
                        x = layer(x, rope, mod[i:i+1])
                    else:
                        k, v = reference_kv[j]
                        index = i % k.shape[0]
                        x = layer(x, rope, mod[i:i+1], reference=(k[index:index+1], v[index:index+1]))
                # Bound lazy graph growth; this is evaluation, not approximation.
                mx.eval(x)
                if observer is not None:observer('block.'+str(j),x)
            x = modulated_rms_norm(
                x[:, :h*w].astype(self.final_norm_video.weight.dtype), self.final_norm_video,
                head[i:i+1, 1, None], head[i:i+1, 0, None],
            )
            if observer is not None:observer('final_modulated_norm',x)
            x = self.final_linear_video(x.astype(self.final_linear_video.weight.dtype))
            if observer is not None:observer('final_linear',x)
            outputs.append(x.transpose(0, 2, 1).reshape(1, c.latent_channels, h, w))
        result=mx.concatenate(outputs,0)
        if observer is not None:observer('output',result)
        return result


def normalize_weights(weights, admission):
    prefix = admission["prefix"]
    values = {}
    for key, tensor in weights.items():
        key = key[len(prefix):]
        if key == "rope.bands":
            continue  # HF always reconstructs this derived constant, even after load.
        if key.endswith(".proj.qkv.weight"):
            for name, part in zip(("q", "k", "v"), mx.split(tensor, 3, 0)):
                values[key.replace("qkv.weight", name + ".weight")] = part
        else:
            values[key] = tensor
    return values


def load_transformer(path, config=Config(), precision='bf16'):
    if precision not in ('bf16','fp32'):
        raise ValueError('Unsupported MOSS transformer precision')
    admission = admit_transformer(header(path), config)
    values = normalize_weights(mx.load(str(path)), admission)
    # Cast directly from the stored weights to Comfy's inference precision.
    dtype = mx.bfloat16 if precision == 'bf16' else mx.float32
    values = {k: v.astype(dtype) for k, v in values.items()}
    model = Transformer(config)
    model.load_weights(list(values.items()), strict=True)
    mx.eval(model.parameters())
    return model
