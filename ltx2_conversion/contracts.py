from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


LTX23_REQUIRED_COMPONENTS = (
    "transformer",
    "connector",
    "vae_decoder",
    "vae_encoder",
    "audio_vae",
    "vocoder",
)

SUPPORTED_GGUF_QUANTS = frozenset(
    {
        "F32",
        "F16",
        "BF16",
        "Q2_K",
        "Q3_K",
        "Q4_0",
        "Q4_1",
        "Q4_K",
        "Q5_0",
        "Q5_1",
        "Q5_K",
        "Q6_K",
        "Q8_0",
    }
)

SUPPORTED_COMFY_QUANTS = frozenset(
    {
        "float8_e4m3fn",
        "float8_e5m2",
        "mxfp8",
        "nvfp4",
    }
)

EXCLUDED_SOURCE_MARKERS = (
    "convrot",
    "flashpack",
    "flash_pack",
    "int8",
    "int4",
    "qint8",
    "qint4",
    "hlwq",
)


@dataclass(frozen=True)
class SourceContract:
    family: str
    model_version: str
    topology: str
    source_kind: str
    quant_contract: str
    quant_formats: tuple[str, ...]
    tensor_count: int
    logical_tensor_count: int
    transformer_blocks: tuple[int, ...]
    components: tuple[str, ...]
    missing_components: tuple[str, ...]
    dtype_counts: dict[str, int] = field(default_factory=dict)
    quant_counts: dict[str, int] = field(default_factory=dict)
    source_paths: tuple[str, ...] = field(default_factory=tuple)
    variant_hint: str | None = None
    variant_evidence: str | None = None
    pipeline_hint: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SourceContract":
        normalized = dict(payload)
        for name in (
            "quant_formats",
            "transformer_blocks",
            "components",
            "missing_components",
            "source_paths",
        ):
            normalized[name] = tuple(normalized.get(name) or ())
        normalized["dtype_counts"] = dict(normalized.get("dtype_counts") or {})
        normalized["quant_counts"] = dict(normalized.get("quant_counts") or {})
        normalized["metadata"] = dict(normalized.get("metadata") or {})
        return cls(**normalized)


def missing_components(components: set[str]) -> tuple[str, ...]:
    return tuple(name for name in LTX23_REQUIRED_COMPONENTS if name not in components)
