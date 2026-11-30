"""Pinned original-checkpoint contract, independent of the old Qwen runtime."""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Protocol
import json
import math
import struct

import mlx.core as mx
import numpy as np

REVISION = "790c92633540aa0cb11d9abf19eb46d861714758"
REPO = "Qwen/Qwen-Image-2.1"
FAMILY = "qwen21"
SYSTEM_PREFIX = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
TEMPLATE = SYSTEM_PREFIX + "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"


class ModelConfig:
    precision = mx.bfloat16


Config = SimpleNamespace


@dataclass
class WeightTarget:
    to_pattern: str
    from_pattern: list[str]
    transform: Callable | None = None


class WeightMapping(Protocol):
    pass


class WeightTransforms:
    @staticmethod
    def transpose_conv2d_weight(value):
        return value.transpose(0, 2, 3, 1)

    @staticmethod
    def reshape_gamma_to_1d(value):
        return value.reshape(-1)


def read_header(path):
    """Inspect Safetensors without loading tensor data or trusting a filename."""
    path = Path(path)
    with path.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError(f"Incomplete Safetensors: {path}")
        size = struct.unpack("<Q", raw)[0]
        if not 2 <= size <= 64 * 1024 * 1024:
            raise ValueError(f"Invalid Safetensors header: {path}")
        header = json.loads(stream.read(size))
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    end = max(v["data_offsets"][1] for v in tensors.values())
    if path.stat().st_size != 8 + size + end:
        raise ValueError(f"Incomplete/invalid Safetensors payload: {path}")
    return tensors


def validate_encoder_source(root):
    """Validate the HF text/vision encoder and processor independently of the VAE."""
    root = Path(root).expanduser().resolve()
    if root.is_file():
        from .single_file import inspect
        path, _ = inspect(root)
        return path, 750
    te = json.loads((root / "text_encoder/config.json").read_text())["text_config"]
    for name, value in {"hidden_size": 4096, "num_hidden_layers": 36, "num_attention_heads": 32,
                        "num_key_value_heads": 8, "intermediate_size": 12288}.items():
        if te.get(name) != value:
            raise ValueError(f"Unsupported text encoder {name}")
    mapping = json.loads((root / "text_encoder/model.safetensors.index.json").read_text())["weight_map"]
    headers = {}
    for name in sorted(set(mapping.values())):
        if Path(name).name != name:
            raise ValueError("Checkpoint index contains a non-local shard path")
        header = read_header(root / "text_encoder" / name)
        if set(header) & set(headers):
            raise ValueError("Duplicate checkpoint keys")
        for key in header:
            if mapping.get(key) != name:
                raise ValueError(f"Index/shard mismatch: {key}")
        headers.update(header)
    if set(headers) != set(mapping):
        raise ValueError("Incomplete text_encoder index")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if not (root / "processor" / name).is_file():
            raise ValueError(f"Missing processor/{name}")
    return root, len(headers)


def validate_source(root, external_transformer=False):
    root = Path(root).expanduser().resolve()
    if root.is_file() and external_transformer:
        path, count = validate_encoder_source(root)
        return path, {"text_encoder": count}
    expected = {
        "model_index.json": {"_class_name": "QwenImage21Pipeline"},
        "transformer/config.json": {"_class_name": "QwenImage21Transformer2DModel", "num_layers": 32,
                                    "num_attention_heads": 32, "attention_head_dim": 128,
                                    "in_channels": 64, "out_channels": 64, "patch_size": 1,
                                    "context_in_dim":4096,"causal_condition":True,"mlp_ratio":3,
                                    "axes_dims_rope":[16,56,56],"eps":1e-6},
        "vae/config.json": {"_class_name": "AutoencoderKLQwenImage21", "z_dim": 64,
                           "in_channels": 4, "out_channels": 4, "base_dim":96,"decoder_base_dim":144,
                           "dim_mult":[1,2,4,8,8],"num_res_blocks":2,"is_residual":True,
                           "scale_factor_spatial":16,"scale_factor_temporal":8},
        "scheduler/scheduler_config.json": {"use_dynamic_shifting": True, "shift_terminal": .02,
                                            "base_image_seq_len": 256, "max_image_seq_len": 8192,
                                            "base_shift": .5, "max_shift": .9,
                                            "time_shift_type":"exponential","invert_sigmas":False,
                                            "stochastic_sampling":False,"use_karras_sigmas":False,
                                            "use_beta_sigmas":False,"use_exponential_sigmas":False},
    }
    for filename, fields in expected.items():
        if external_transformer and filename == "transformer/config.json":
            continue
        config = json.loads((root / filename).read_text())
        for name, value in fields.items():
            if config.get(name) != value:
                raise ValueError(f"Unsupported Qwen21 source: {filename}:{name} != {value}")
    _, encoder_count = validate_encoder_source(root)
    report = {"text_encoder": encoder_count}
    for component, index in (("transformer", "diffusion_pytorch_model.safetensors.index.json"),):
        if external_transformer and component == "transformer":
            continue
        mapping = json.loads((root / component / index).read_text())["weight_map"]
        headers = {}
        for name in sorted(set(mapping.values())):
            if Path(name).name != name:
                raise ValueError("Checkpoint index contains a non-local shard path")
            header = read_header(root / component / name)
            if set(header) & set(headers):
                raise ValueError("Duplicate checkpoint keys")
            for key in header:
                if mapping.get(key) != name:
                    raise ValueError(f"Index/shard mismatch: {key}")
            headers.update(header)
        if set(headers) != set(mapping):
            raise ValueError(f"Incomplete {component} index")
        report[component] = len(headers)
    report["vae"] = len(read_header(root / "vae/diffusion_pytorch_model.safetensors"))
    return root, report


def sigmas_for(steps, width, height):
    if not 2 <= steps <= 100:
        raise ValueError("Qwen21 lab: steps must be 2..100")
    validate_canvas(width, height)
    tokens = (width // 16) * (height // 16)
    mu = .5 + (tokens - 256) * (.9 - .5) / (8192 - 256)
    sigmas = np.linspace(1., 1. / steps, steps, dtype=np.float64)
    sigmas = math.exp(mu) / (math.exp(mu) + (1. / sigmas - 1.))
    scale = (1. - sigmas[-1]) / (1. - .02)
    sigmas = 1. - (1. - sigmas) / scale
    return np.concatenate((sigmas, [0.])).astype(np.float32)


def validate_canvas(width, height):
    if any(not isinstance(v, int) or not 16 <= v <= 16384 or v % 16 for v in (width, height)):
        raise ValueError("Qwen21 canvas must be 16..16384, divisible by 16")


def comfy_simple_sigmas(steps):
    """Comfy ModelSamplingFlux(shift=.69) + simple_scheduler, in FP32."""
    if type(steps) is not int or not 1 <= steps <= 100:
        raise ValueError("Qwen21 steps must be 1..100")
    # Use the reference's CPU tensor operations to retain its rounding. This
    # computes only a tiny scalar schedule; all model execution remains MLX.
    import torch
    t = torch.arange(1, 10001, dtype=torch.float32) / 10000
    sigmas = math.exp(.69) / (math.exp(.69) + (1 / t - 1))
    return np.array([float(sigmas[-(1 + int(i * 10000 / steps))])
                     for i in range(steps)] + [0.], dtype=np.float32)


def pack_latent(latent):
    if latent.ndim != 4 or latent.shape[1] != 64:
        raise ValueError("Qwen21 requires [B,64,H/16,W/16], not old packed-16 latents")
    return latent.transpose(0, 2, 3, 1).reshape(latent.shape[0], -1, 64)


def unpack_latent(tokens, width, height):
    validate_canvas(width, height)
    return tokens.reshape(tokens.shape[0], height // 16, width // 16, 64).transpose(0, 3, 1, 2)
