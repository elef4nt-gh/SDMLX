"""Dense Z-Image NextDiT in MLX, using the original Comfy tensor layout."""
import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def rotary(positions, axes):
    angles = np.concatenate([
        positions[:, axis:axis + 1] * 256.0 ** (-np.arange(0, width, 2) / width)
        for axis, width in enumerate(axes)
    ], axis=-1)
    return mx.array(np.cos(angles), mx.float32), mx.array(np.sin(angles), mx.float32)


def rotate(x, angles):
    cosine, sine = angles
    even, odd = x[..., ::2].astype(mx.float32), x[..., 1::2].astype(mx.float32)
    return mx.stack([even * cosine - odd * sine, odd * cosine + even * sine],
                    axis=-1).reshape(x.shape).astype(x.dtype)


def pad_sequence(x, token):
    count = -x.shape[1] % 32
    return mx.concatenate([x, mx.broadcast_to(token, (x.shape[0], count, x.shape[-1]))], axis=1)


class Transformer:
    def __init__(self, weights, *, heads=30, axes=(32, 48, 48), layers=30, refiners=2):
        self.w = weights
        self.dtype = weights['x_embedder.weight'].dtype
        self.heads = heads
        self.axes = axes
        self.layers = layers
        self.refiners = refiners

    def linear(self, x, name):
        weight = self.w[name + '.weight']
        bias = self.w.get(name + '.bias')
        return x @ weight.T if bias is None else mx.addmm(bias, x, weight.T)

    def norm(self, x, name, eps=1e-5):
        return mx.fast.rms_norm(x, self.w[name + '.weight'], eps)

    def block(self, x, name, angles, time=None):
        attn = name + '.attention.'
        normalized = self.norm(x, name + '.attention_norm1')
        if time is not None:
            scale, gate, ff_scale, ff_gate = mx.split(
                self.linear(time, name + '.adaLN_modulation.0')[:, None, :], 4, axis=-1)
            normalized = normalized * (1 + scale)
        b, seq, width = x.shape
        qkv = self.linear(normalized, attn + 'qkv').reshape(b, seq, 3, self.heads, -1)
        q, k, v = (qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3))
        # Comfy's q/k RMSNorm uses PyTorch's opmath epsilon for eps=None.
        q = rotate(self.norm(q, attn + 'q_norm', 2**-23), angles)
        k = rotate(self.norm(k, attn + 'k_norm', 2**-23), angles)
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1]**-0.5)
        a = self.linear(a.transpose(0, 2, 1, 3).reshape(b, seq, width), attn + 'out')
        a = self.norm(a, name + '.attention_norm2')
        x = x + (a if time is None else mx.tanh(gate) * a)
        h = self.norm(x, name + '.ffn_norm1')
        if time is not None:
            h = h * (1 + ff_scale)
        ff = name + '.feed_forward.'
        h = self.linear(nn.silu(self.linear(h, ff + 'w1')) * self.linear(h, ff + 'w3'), ff + 'w2')
        h = self.norm(h, name + '.ffn_norm2')
        return x + (h if time is None else mx.tanh(ff_gate) * h)

    def velocity(self, x, sigma, context, interrupt=lambda: None):
        b, channels, height, width = x.shape
        rows, cols = height // 2, width // 2
        freqs = mx.exp(mx.arange(128, dtype=mx.float32) * (-math.log(10000) / 128))
        angle = freqs * ((1.0 - float(sigma)) * 1000)
        t = mx.concatenate([mx.cos(angle), mx.sin(angle)])[None].astype(self.dtype)
        time = self.linear(nn.silu(self.linear(t, 't_embedder.mlp.0')), 't_embedder.mlp.2')
        cap = self.linear(self.norm(context.astype(self.dtype), 'cap_embedder.0'), 'cap_embedder.1')
        cap = pad_sequence(cap, self.w['cap_pad_token'])
        cap_ids = np.zeros((cap.shape[1], 3), np.float32)
        cap_ids[:, 0] = np.arange(1, len(cap_ids) + 1)
        cap_angles = rotary(cap_ids, self.axes)
        for i in range(self.refiners):
            cap = self.block(cap, f'context_refiner.{i}', cap_angles)
        patches = x.astype(self.dtype).reshape(b, channels, rows, 2, cols, 2)
        patches = patches.transpose(0, 2, 4, 3, 5, 1).reshape(b, rows * cols, 4 * channels)
        img = pad_sequence(self.linear(patches, 'x_embedder'), self.w['x_pad_token'])
        img_ids = np.zeros((img.shape[1], 3), np.float32)
        img_ids[:rows*cols, 0] = len(cap_ids) + 1
        img_ids[:rows*cols, 1:] = np.indices((rows, cols)).reshape(2, -1).T
        img_angles = rotary(img_ids, self.axes)
        for i in range(self.refiners):
            img = self.block(img, f'noise_refiner.{i}', img_angles, time)
        stream = mx.concatenate([mx.broadcast_to(cap, (b, *cap.shape[1:])), img], axis=1)
        angles = tuple(mx.concatenate(parts) for parts in zip(cap_angles, img_angles))
        for i in range(self.layers):
            interrupt()
            stream = self.block(stream, f'layers.{i}', angles, time)
            mx.eval(stream)
        img = stream[:, len(cap_ids):len(cap_ids) + rows*cols]
        scale = self.linear(nn.silu(time), 'final_layer.adaLN_modulation.1')[:, None, :]
        img = mx.fast.layer_norm(img, None, None, 1e-6) * (1 + scale)
        img = self.linear(img, 'final_layer.linear').reshape(b, rows, cols, 2, 2, channels)
        return -img.transpose(0, 5, 1, 3, 2, 4).reshape(x.shape).astype(mx.float32)
