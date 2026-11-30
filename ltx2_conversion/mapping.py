from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


_TRANSFORMER_PREFIXES = (
    "adaln_single.",
    "audio_adaln_single.",
    "audio_prompt_adaln_single.",
    "audio_patchify_proj.",
    "audio_proj_out.",
    "audio_scale_shift_table",
    "av_ca_a2v_gate_adaln_single.",
    "av_ca_audio_scale_shift_adaln_single.",
    "av_ca_v2a_gate_adaln_single.",
    "av_ca_video_scale_shift_adaln_single.",
    "patchify_proj.",
    "proj_out.",
    "prompt_adaln_single.",
    "scale_shift_table",
    "transformer_blocks.",
)

_AUXILIARY_SUFFIXES = (
    ".comfy_quant",
    ".input_scale",
    ".scale_input",
    ".scale_weight",
    ".weight_scale",
    ".weight_scale_2",
)


@dataclass(frozen=True)
class MappedKey:
    component: str
    bare_key: str

    @property
    def output_key(self) -> str:
        return f"{self.component}.{self.bare_key}"


def is_auxiliary_quant_key(key: str) -> bool:
    return key.endswith(_AUXILIARY_SUFFIXES)


def strip_model_prefix(key: str) -> str:
    for prefix in (
        "model.diffusion_model.",
        "diffusion_model.",
        "model.transformer.",
    ):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _strip_component_prefix(key: str, component: str) -> str:
    prefix = f"{component}."
    return key[len(prefix) :] if key.startswith(prefix) else key


def classify_ltx_key(key: str, component_hint: str | None = None) -> str | None:
    if is_auxiliary_quant_key(key):
        return None

    original = key
    bare = strip_model_prefix(key)

    if bare.startswith(("video_embeddings_connector.", "audio_embeddings_connector.")):
        return "connector"
    if bare.startswith("text_embedding_projection.") or original.startswith("text_embedding_projection."):
        return "connector"

    if original.startswith("vae.per_channel_statistics."):
        return "vae_shared_stats"
    if original.startswith("vae.encoder."):
        return "vae_encoder"
    if original.startswith("vae.decoder."):
        return "vae_decoder"
    if original.startswith("audio_vae."):
        return "audio_vae"
    if original.startswith("vocoder."):
        return "vocoder"

    if component_hint == "video_vae":
        if bare.startswith("per_channel_statistics."):
            return "vae_shared_stats"
        if bare.startswith("encoder."):
            return "vae_encoder"
        if bare.startswith("decoder."):
            return "vae_decoder"
    if component_hint in {"audio_vae", "vocoder", "connector"}:
        return component_hint

    bare = _strip_component_prefix(bare, "transformer")
    if bare.startswith(_TRANSFORMER_PREFIXES):
        return "transformer"
    if component_hint == "transformer":
        return "transformer"
    return None


def sanitize_ltx_key(key: str, component: str) -> str | None:
    bare = strip_model_prefix(key)
    bare = _strip_component_prefix(bare, component)

    if component == "transformer":
        bare = _strip_component_prefix(bare, "transformer")
        bare = bare.replace(".to_out.0.", ".to_out.")
        bare = bare.replace(".ff.net.0.proj.", ".ff.proj_in.")
        bare = bare.replace(".ff.net.2.", ".ff.proj_out.")
        bare = bare.replace(".audio_ff.net.0.proj.", ".audio_ff.proj_in.")
        bare = bare.replace(".audio_ff.net.2.", ".audio_ff.proj_out.")
        bare = bare.replace(".linear_1.", ".linear1.")
        bare = bare.replace(".linear_2.", ".linear2.")
        return bare

    if component == "connector":
        return bare

    if component == "vae_decoder":
        if bare.startswith("vae.decoder."):
            bare = bare[len("vae.decoder.") :]
        elif bare.startswith("decoder."):
            bare = bare[len("decoder.") :]
        return bare

    if component == "vae_encoder":
        if bare.startswith("vae.encoder."):
            bare = bare[len("vae.encoder.") :]
        elif bare.startswith("encoder."):
            bare = bare[len("encoder.") :]
        return bare

    if component == "audio_vae":
        bare = _strip_component_prefix(bare, "audio_vae")
        bare = bare.replace("per_channel_statistics.mean-of-means", "per_channel_statistics._mean_of_means")
        bare = bare.replace("per_channel_statistics.std-of-means", "per_channel_statistics._std_of_means")
        return bare

    if component == "vocoder":
        return _strip_component_prefix(bare, "vocoder")

    if component == "vae_shared_stats":
        if "mean-of-means" in bare or bare.endswith("mean") or bare.endswith("_mean_of_means"):
            return "mean"
        if "std-of-means" in bare or bare.endswith("std") or bare.endswith("_std_of_means"):
            return "std"
        return None
    return None


def transformer_block_indices(keys: list[str] | tuple[str, ...]) -> tuple[int, ...]:
    indices: set[int] = set()
    for key in keys:
        match = re.search(r"(?:^|\.)transformer_blocks\.(\d+)\.", strip_model_prefix(key))
        if match:
            indices.add(int(match.group(1)))
    return tuple(sorted(indices))


def should_quantize_target(component: str, bare_key: str, shape: tuple[int, ...]) -> bool:
    return (
        component == "transformer"
        and bare_key.startswith("transformer_blocks.")
        and bare_key.endswith(".weight")
        and len(shape) == 2
    )


def transpose_for_mlx(component: str, bare_key: str, value: np.ndarray) -> np.ndarray:
    if component == "transformer" or value.ndim < 3:
        return value

    suffix = bare_key.rsplit(".", 1)[-1]
    is_buffer = suffix == "filter" or suffix.endswith("_basis") or suffix == "kernel"
    is_conv = ("conv" in bare_key.lower() or (component == "vocoder" and "ups" in bare_key)) and bare_key.endswith(
        ".weight"
    )
    if not is_buffer and not is_conv:
        return value

    if value.ndim == 5:
        return np.transpose(value, (0, 2, 3, 4, 1))
    if value.ndim == 4:
        return np.transpose(value, (0, 2, 3, 1))
    if value.ndim == 3:
        if component == "vocoder" and "ups" in bare_key:
            return np.transpose(value, (1, 2, 0))
        return np.transpose(value, (0, 2, 1))
    return value
