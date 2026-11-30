from __future__ import annotations

from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten


def _compatible_vae_shape(key, received, expected):
    if received==expected:return True
    # Shared Qwen mapper flattens gamma. QwenImageRMSNorm.__call__ reshapes
    # that channel vector to BCHW/BCTHW broadcast dimensions itself.
    return (key.endswith(('.norm.weight','.norm1.weight','.norm2.weight','.norm_out.weight'))
            and received==(expected[0],) and len(expected)>1
            and all(size==1 for size in expected[1:]))


def load_qwen_image_vae(path: str):
    from .checkpoints import CheckpointSource
    from sdmlx_qwen_native.models.common.weights.mapping.weight_mapper import WeightMapper
    from sdmlx_qwen_native.models.qwen.model.qwen_vae.qwen_vae import QwenVAE
    from sdmlx_qwen_native.models.qwen.weights.qwen_weight_definition import QwenWeightDefinition
    from sdmlx_qwen_native.models.qwen.weights.qwen_weight_mapping import QwenWeightMapping

    source = Path(path).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"Krea 2 Qwen Image VAE not found: {source}")
    reader = CheckpointSource(source)
    normalized: dict[str, mx.array] = {}
    for raw_key in reader.tensors:
        key = raw_key.removeprefix('first_stage_model.')
        target = QwenWeightDefinition._strip_vae_prefix(key)
        if target is not None:
            value = mx.array(reader.dense(raw_key))
            normalized[target] = value.astype(mx.bfloat16)
    mapped = WeightMapper.apply_mapping(
        hf_weights=normalized,
        mapping=QwenWeightMapping.get_vae_mapping(),
    )
    vae = QwenVAE()
    expected = dict(tree_flatten(vae.parameters(), destination={}))
    received = dict(tree_flatten(mapped, destination={}))
    missing = sorted(set(expected) - set(received))
    if missing:
        raise RuntimeError(
            "Krea 2 Qwen Image VAE is incomplete or incompatible; "
            f"missing {len(missing)} tensors, first: {missing[:5]}"
        )
    mismatches = [key for key in expected
                  if not _compatible_vae_shape(key,received[key].shape,expected[key].shape)]
    if mismatches:
        raise ValueError(f"Krea Qwen VAE tensor geometry mismatch: {mismatches[:5]}")
    vae.update(mapped, strict=False)
    mx.eval(vae.parameters())
    return vae


def decode_latent(vae, latent: mx.array) -> mx.array:
    from sdmlx_qwen_native.models.common.vae.vae_util import VAEUtil

    decoded = VAEUtil.decode(vae=vae, latent=latent.astype(mx.bfloat16))
    decoded = mx.clip(decoded, -1.0, 1.0) * 0.5 + 0.5
    if decoded.ndim != 4 or decoded.shape[1] != 3:
        raise RuntimeError(f"Unexpected Krea 2 VAE output shape: {decoded.shape}")
    image = decoded.transpose(0, 2, 3, 1).astype(mx.float32)
    mx.eval(image)
    return image
