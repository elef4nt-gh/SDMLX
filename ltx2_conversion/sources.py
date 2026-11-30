from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .contracts import (
    EXCLUDED_SOURCE_MARKERS,
    SUPPORTED_COMFY_QUANTS,
    SUPPORTED_GGUF_QUANTS,
    SourceContract,
    missing_components,
)
from .mapping import classify_ltx_key, is_auxiliary_quant_key, transformer_block_indices
from .safetensors_io import (
    SafeTensorRecord,
    decode_e8m0,
    decode_float8_e4m3,
    read_array,
    read_header,
    read_json_bytes,
    read_raw,
    unswizzle_block_scales,
)


_DENSE_DTYPES = frozenset({"BF16", "F16", "F32", "F64"})
_FP8_DTYPES = frozenset({"F8_E4M3", "F8_E4M3FN", "F8_E5M2"})
_SKIPPED_PATH_PARTS = frozenset({"loras", "lora", "text_encoder", "text_encoders", "tokenizer"})


@dataclass(frozen=True)
class SourceTensor:
    name: str
    shape: tuple[int, ...]
    dtype: str
    component_hint: str | None
    origin: str
    payload: Any


class TensorSource(Protocol):
    path: Path
    source_kind: str
    topology: str
    metadata: dict[str, str]

    @property
    def tensors(self) -> tuple[SourceTensor, ...]: ...

    def read_dense(self, tensor: SourceTensor) -> np.ndarray: ...

    def is_quantized(self, tensor: SourceTensor) -> bool: ...

    def quant_format(self, tensor: SourceTensor) -> str | None: ...


def _component_hint(path: Path, root: Path | None = None) -> str | None:
    relative = path.relative_to(root) if root is not None and path.is_relative_to(root) else path
    tokens = [part.lower().replace("-", "_") for part in relative.parts]
    joined = "/".join(tokens)
    if "audio_vae" in joined:
        return "audio_vae"
    if "vocoder" in joined:
        return "vocoder"
    if "connector" in joined or "text_projection" in joined:
        return "connector"
    if "vae" in joined:
        return "video_vae"
    if "transformer" in joined or "diffusion_model" in joined:
        return "transformer"
    return None


def _should_skip_path(path: Path, root: Path) -> bool:
    relative_parts = {part.lower() for part in path.relative_to(root).parts}
    if relative_parts & _SKIPPED_PATH_PARTS:
        return True
    lowered = path.name.lower()
    return "lora" in lowered or "upscaler" in lowered or "tae" in lowered


def _discover_safetensors(source: Path) -> tuple[list[tuple[Path, str | None]], str]:
    if source.is_file():
        return [(source, None)], "single_file"

    indexed_files: set[Path] = set()
    discovered: list[tuple[Path, str | None]] = []
    index_paths = sorted(source.rglob("*.safetensors.index.json"))
    for index_path in index_paths:
        if _should_skip_path(index_path, source):
            continue
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = dict(payload.get("weight_map") or {})
        for filename in sorted(set(str(value) for value in weight_map.values())):
            shard = index_path.parent / filename
            if not shard.is_file():
                raise ValueError(f"Missing Safetensors shard referenced by {index_path}: {filename}")
            if shard not in indexed_files:
                discovered.append((shard, _component_hint(index_path.parent, source)))
                indexed_files.add(shard)

    for path in sorted(source.rglob("*.safetensors")):
        if path in indexed_files or _should_skip_path(path, source):
            continue
        discovered.append((path, _component_hint(path, source)))

    if not discovered:
        raise ValueError(f"No supported Safetensors model files found under {source}")
    topology = "diffusers_sharded" if index_paths else "split_components"
    return discovered, topology


def _broadcast_weight_scale(weight: np.ndarray, scale: np.ndarray, *, key: str) -> np.ndarray:
    scale = np.asarray(scale, dtype=np.float32)
    if scale.ndim == 0 or scale.size == 1:
        return weight * np.float32(scale.reshape(-1)[0])
    if weight.ndim == 2 and scale.ndim == 1 and scale.shape[0] == weight.shape[0]:
        scale = scale[:, None]
    try:
        return weight * scale
    except ValueError as exc:
        raise ValueError(f"Weight-scale shape mismatch for {key}: {weight.shape} vs {scale.shape}") from exc


class SafeTensorSource:
    source_kind = "safetensors"

    def __init__(self, path: str | Path):
        self.path = Path(path)
        files, initial_topology = _discover_safetensors(self.path)
        self._headers = [read_header(file_path, component_hint=hint) for file_path, hint in files]
        self._records = tuple(record for header in self._headers for record in header.records)
        self._records_by_key: dict[str, list[SafeTensorRecord]] = {}
        for record in self._records:
            self._records_by_key.setdefault(record.key, []).append(record)

        metadata: dict[str, str] = {}
        for header in self._headers:
            for key, value in header.metadata.items():
                metadata.setdefault(key, value)
        self.metadata = metadata

        components = {
            component
            for record in self._records
            if (component := classify_ltx_key(record.key, record.component_hint)) is not None
        }
        if initial_topology == "single_file":
            self.topology = "unified" if components - {"transformer", "connector"} else "transformer_only"
        else:
            self.topology = initial_topology

    @property
    def tensors(self) -> tuple[SourceTensor, ...]:
        return tuple(
            SourceTensor(
                name=record.key,
                shape=record.shape,
                dtype=record.dtype,
                component_hint=record.component_hint,
                origin=str(record.path),
                payload=record,
            )
            for record in self._records
        )

    def _sidecar(self, record: SafeTensorRecord, suffixes: tuple[str, ...]) -> SafeTensorRecord | None:
        base = record.key[: -len(".weight")] if record.key.endswith(".weight") else record.key
        for suffix in suffixes:
            candidates = self._records_by_key.get(f"{base}{suffix}", [])
            same_file = [candidate for candidate in candidates if candidate.path == record.path]
            if len(same_file) == 1:
                return same_file[0]
            if len(candidates) == 1:
                return candidates[0]
            if len(candidates) > 1:
                raise ValueError(f"Ambiguous quantization sidecar for {record.key}: {base}{suffix}")
        return None

    def _comfy_config(self, record: SafeTensorRecord) -> dict[str, Any] | None:
        sidecar = self._sidecar(record, (".comfy_quant",))
        return read_json_bytes(sidecar) if sidecar is not None else None

    def quant_format(self, tensor: SourceTensor) -> str | None:
        record: SafeTensorRecord = tensor.payload
        config = self._comfy_config(record) if record.key.endswith(".weight") else None
        if config:
            return str(config.get("format") or "").strip().lower() or None
        if record.dtype in _FP8_DTYPES:
            if self._sidecar(record, (".input_scale", ".scale_input")) is not None:
                return "input_scaled_fp8"
            if self._sidecar(record, (".weight_scale", ".scale_weight")) is not None:
                return "scaled_fp8"
            return "raw_fp8"
        if record.dtype in {"I8", "U8", "I16", "U16", "I32", "U32"} and record.key.endswith(".weight"):
            return "integer"
        return None

    def is_quantized(self, tensor: SourceTensor) -> bool:
        return self.quant_format(tensor) is not None

    def _decode_mxfp8(self, record: SafeTensorRecord, config: dict[str, Any]) -> np.ndarray:
        qdata = read_array(record).astype(np.float32, copy=False)
        if qdata.ndim != 2 or qdata.shape[1] % 32:
            raise ValueError(f"MXFP8 weight must be padded 2D/block32: {record.key} {qdata.shape}")
        scale_record = self._sidecar(record, (".weight_scale", ".scale_weight"))
        if scale_record is None:
            raise ValueError(f"Missing MXFP8 block scales for {record.key}")
        raw_scales = read_raw(scale_record).astype(np.uint8, copy=False)
        rows, columns = qdata.shape
        blocks_per_row = columns // 32
        unswizzled = unswizzle_block_scales(raw_scales, rows=rows, columns=blocks_per_row)
        scales = decode_e8m0(unswizzled)
        dense = (qdata.reshape(rows, blocks_per_row, 32) * scales[..., None]).reshape(rows, columns)
        orig_shape = tuple(int(value) for value in config.get("orig_shape") or dense.shape)
        return dense[: orig_shape[0], : orig_shape[1]]

    def _decode_nvfp4(self, record: SafeTensorRecord, config: dict[str, Any]) -> np.ndarray:
        packed = read_raw(record).astype(np.uint8, copy=False)
        if packed.ndim != 2:
            raise ValueError(f"NVFP4 weight must be 2D packed data: {record.key} {packed.shape}")
        high = packed >> np.uint8(4)
        low = packed & np.uint8(0x0F)
        codes = np.stack((high, low), axis=-1).reshape(packed.shape[0], packed.shape[1] * 2)
        lut = np.asarray(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=np.float32,
        )
        values = lut[codes]
        rows, columns = values.shape
        if columns % 16:
            raise ValueError(f"NVFP4 logical columns must be divisible by 16: {record.key} {values.shape}")

        block_record = self._sidecar(record, (".weight_scale", ".scale_weight"))
        tensor_record = self._sidecar(record, (".weight_scale_2",))
        if block_record is None or tensor_record is None:
            raise ValueError(f"Missing NVFP4 scales for {record.key}")
        raw_block_scales = read_raw(block_record).astype(np.uint8, copy=False)
        blocks_per_row = columns // 16
        block_scales = unswizzle_block_scales(raw_block_scales, rows=rows, columns=blocks_per_row)
        block_scales = decode_float8_e4m3(block_scales)
        tensor_scale = np.asarray(read_array(tensor_record), dtype=np.float32)
        dense = (
            values.reshape(rows, blocks_per_row, 16)
            * block_scales[..., None]
            * np.float32(tensor_scale.reshape(-1)[0])
        ).reshape(rows, columns)
        orig_shape = tuple(int(value) for value in config.get("orig_shape") or dense.shape)
        return dense[: orig_shape[0], : orig_shape[1]]

    def read_dense(self, tensor: SourceTensor) -> np.ndarray:
        record: SafeTensorRecord = tensor.payload
        config = self._comfy_config(record) if record.key.endswith(".weight") else None
        quant_format = str((config or {}).get("format") or "").strip().lower()
        if quant_format and quant_format not in SUPPORTED_COMFY_QUANTS:
            raise ValueError(f"Unsupported Comfy quantization format for {record.key}: {quant_format}")
        if quant_format == "mxfp8":
            return self._decode_mxfp8(record, config or {})
        if quant_format == "nvfp4":
            return self._decode_nvfp4(record, config or {})

        value = read_array(record)
        if quant_format in {"float8_e4m3fn", "float8_e5m2"} or record.dtype in _FP8_DTYPES:
            scale_record = self._sidecar(record, (".weight_scale", ".scale_weight"))
            if scale_record is not None:
                value = _broadcast_weight_scale(
                    value.astype(np.float32, copy=False),
                    read_array(scale_record),
                    key=record.key,
                )
        return np.asarray(value)


class GGUFSource:
    source_kind = "gguf"
    topology = "transformer_only"

    def __init__(self, path: str | Path):
        try:
            import gguf
        except ImportError as exc:
            raise RuntimeError("GGUF conversion requires the `gguf` Python package") from exc

        self.path = Path(path)
        self._gguf = gguf
        self._reader = gguf.GGUFReader(str(self.path))
        architecture = self._field_string("general.architecture")
        if architecture not in {None, "ltxv"}:
            raise ValueError(f"Unsupported GGUF architecture {architecture!r}; expected 'ltxv'")
        self.metadata = {
            key: value
            for key in ("general.architecture", "general.name", "general.description")
            if (value := self._field_string(key)) is not None
        }
        self._tensors = tuple(self._reader.tensors)

    def _field_string(self, name: str) -> str | None:
        field = self._reader.get_field(name)
        if field is None:
            return None
        raw = field.parts[field.data[-1]]
        if isinstance(raw, np.ndarray):
            raw = bytes(raw.tolist())
        if isinstance(raw, bytes):
            return raw.decode("utf-8")
        return str(raw)

    @staticmethod
    def _shape(tensor: Any) -> tuple[int, ...]:
        return tuple(int(value) for value in reversed(tensor.shape))

    @property
    def tensors(self) -> tuple[SourceTensor, ...]:
        return tuple(
            SourceTensor(
                name=tensor.name,
                shape=self._shape(tensor),
                dtype=getattr(tensor.tensor_type, "name", str(tensor.tensor_type)),
                component_hint=None,
                origin=str(self.path),
                payload=tensor,
            )
            for tensor in self._tensors
        )

    def quant_format(self, tensor: SourceTensor) -> str | None:
        return None if tensor.dtype in {"F32", "F16", "BF16"} else tensor.dtype

    def is_quantized(self, tensor: SourceTensor) -> bool:
        return self.quant_format(tensor) is not None

    def read_dense(self, tensor: SourceTensor) -> np.ndarray:
        gguf_tensor = tensor.payload
        qtype_name = getattr(gguf_tensor.tensor_type, "name", str(gguf_tensor.tensor_type))
        if qtype_name not in SUPPORTED_GGUF_QUANTS:
            raise ValueError(f"Unsupported GGUF quantization type for {tensor.name}: {qtype_name}")
        data = np.asarray(gguf_tensor.data)
        if qtype_name in {"F32", "F16"}:
            dense = data
        else:
            dense = self._gguf.quants.dequantize(data, gguf_tensor.tensor_type)
        return np.asarray(dense).reshape(tensor.shape)


def open_source(path: str | Path) -> TensorSource:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    if source.is_file() and source.suffix.lower() == ".gguf":
        return GGUFSource(source)
    if source.is_dir() or source.suffix.lower() == ".safetensors":
        return SafeTensorSource(source)
    raise ValueError(f"Unsupported LTX source path: {source}")


def looks_like_ltx2_source(path: str | Path) -> bool:
    """Return structural family identity without decoding model tensors."""
    try:
        source = open_source(path)
        logical = tuple(
            tensor for tensor in source.tensors if not is_auxiliary_quant_key(tensor.name)
        )
    except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError):
        return False

    keys = tuple(tensor.name for tensor in logical)
    if transformer_block_indices(keys) != tuple(range(48)):
        return False
    return any(
        marker in key
        for key in keys
        for marker in ("audio_adaln_single", "audio_patchify_proj", "video_to_audio_attn")
    )


def _metadata_model_version(metadata: dict[str, str]) -> str | None:
    version = metadata.get("model_version")
    if version:
        return version
    config_text = metadata.get("config")
    if config_text:
        try:
            config = json.loads(config_text)
        except json.JSONDecodeError:
            return None
        for candidate in (
            config.get("model_version"),
            (config.get("transformer") or {}).get("model_version"),
        ):
            if candidate:
                return str(candidate)
    return None


_VARIANT_METADATA_KEYS = (
    "variant",
    "base_model",
    "base_model_id",
    "base_model_name_or_path",
    "base_model_version",
    "reshape_ref",
    "selective_base",
    "outlier_base",
)


def _variant_from_text(value: str) -> str | None:
    searchable = value.lower()
    if "distilled-1.1" in searchable or "distilled_1.1" in searchable:
        return "distilled-1.1"
    if "distilled" in searchable:
        return "distilled"
    if "22b-dev" in searchable or "22b_dev" in searchable or searchable.strip() == "dev":
        return "dev"
    return None


def _variant_identity(path: Path, metadata: dict[str, str]) -> tuple[str | None, str | None]:
    evidence: dict[str, str] = {}
    for key in _VARIANT_METADATA_KEYS:
        value = metadata.get(key)
        if value and (variant := _variant_from_text(value)) is not None:
            evidence[key] = variant
    variants = set(evidence.values())
    if len(variants) > 1:
        details = ", ".join(f"{key}={value}" for key, value in sorted(evidence.items()))
        raise ValueError(f"Contradictory LTX source variant metadata: {details}")
    if variants:
        return next(iter(variants)), "metadata:" + ",".join(sorted(evidence))

    filename_hint = _variant_from_text(str(path))
    if filename_hint is not None:
        return filename_hint, "filename"
    return None, None


def _check_excluded_markers(source: TensorSource, tensors: tuple[SourceTensor, ...]) -> None:
    metadata_text = " ".join(
        f"{key}={value}" for key, value in source.metadata.items() if key != "license"
    ).lower()
    path_text = str(source.path).lower()
    for marker in EXCLUDED_SOURCE_MARKERS:
        if marker in metadata_text or marker in path_text:
            raise ValueError(f"Excluded LTX source contract detected: {marker}")

    for tensor in tensors:
        quant_format = source.quant_format(tensor)
        if quant_format == "integer":
            raise ValueError(f"Excluded integer source weight detected: {tensor.name} ({tensor.dtype})")
        if quant_format and quant_format.lower() in {"int8", "int4", "qint8", "qint4"}:
            raise ValueError(f"Excluded integer quantization format detected: {quant_format}")


def _quant_contract(source: TensorSource, tensors: tuple[SourceTensor, ...]) -> tuple[str, tuple[str, ...], dict[str, int]]:
    formats: Counter[str] = Counter()
    dense_dtypes: Counter[str] = Counter()
    input_scales = 0
    weight_scales = 0
    comfy_quant = 0
    for tensor in tensors:
        if tensor.name.endswith((".input_scale", ".scale_input")):
            input_scales += 1
        if tensor.name.endswith((".weight_scale", ".scale_weight", ".weight_scale_2")):
            weight_scales += 1
        if tensor.name.endswith(".comfy_quant"):
            comfy_quant += 1
        if is_auxiliary_quant_key(tensor.name):
            continue
        quant_format = source.quant_format(tensor)
        if quant_format:
            formats[quant_format] += 1
        elif tensor.dtype in _DENSE_DTYPES or source.source_kind == "gguf":
            dense_dtypes[tensor.dtype] += 1

    format_names = tuple(sorted(formats))
    has_dense = bool(dense_dtypes)
    if source.source_kind == "gguf":
        contract = "gguf_" + ("mixed" if len(format_names) > 1 or has_dense else (format_names[0].lower() if format_names else "dense"))
    elif "nvfp4" in formats:
        contract = "comfy_nvfp4_mixed" if has_dense or len(formats) > 1 else "comfy_nvfp4"
    elif "mxfp8" in formats:
        contract = "comfy_mxfp8_mixed" if has_dense or len(formats) > 1 else "comfy_mxfp8"
    elif "input_scaled_fp8" in formats or input_scales:
        contract = "input_scaled_fp8_mixed" if has_dense else "input_scaled_fp8"
    elif "scaled_fp8" in formats or weight_scales:
        contract = "scaled_fp8_mixed" if has_dense else "scaled_fp8"
    elif "raw_fp8" in formats:
        contract = "raw_fp8_mixed" if has_dense else "raw_fp8"
    elif has_dense:
        dense_names = tuple(sorted(dense_dtypes))
        contract = "dense_" + (dense_names[0].lower() if len(dense_names) == 1 else "mixed")
    else:
        contract = "unknown"

    counts = {
        "quantized_tensors": sum(formats.values()),
        "dense_tensors": sum(dense_dtypes.values()),
        "comfy_quant": comfy_quant,
        "weight_scales": weight_scales,
        "input_scales": input_scales,
    }
    counts.update({f"format_{name}": count for name, count in sorted(formats.items())})
    return contract, format_names, counts


def inspect_source(path: str | Path) -> SourceContract:
    source = open_source(path)
    tensors = source.tensors
    _check_excluded_markers(source, tensors)

    logical = tuple(tensor for tensor in tensors if not is_auxiliary_quant_key(tensor.name))
    unclassified = tuple(
        tensor.name
        for tensor in logical
        if classify_ltx_key(tensor.name, tensor.component_hint) is None
    )
    if unclassified:
        sample = ", ".join(unclassified[:8])
        suffix = " ..." if len(unclassified) > 8 else ""
        raise ValueError(
            f"Unsupported LTX-2.3 tensor mapping ({len(unclassified)} unclassified): {sample}{suffix}"
        )
    keys = tuple(tensor.name for tensor in logical)
    blocks = transformer_block_indices(keys)
    if blocks != tuple(range(48)):
        raise ValueError(f"Not an LTX-2.3 48-block transformer (found block indices: {blocks[:4]}...{blocks[-4:] if blocks else ()})")
    scale_shift_tables = {
        block: tensor.shape
        for tensor in logical
        if "transformer_blocks." in tensor.name
        and tensor.name.endswith(".scale_shift_table")
        for block in transformer_block_indices((tensor.name,))
    }
    if tuple(sorted(scale_shift_tables)) != tuple(range(48)):
        raise ValueError("Not an LTX-2.3 transformer: one or more block scale-shift tables are missing")
    invalid_scale_shift = {
        block: shape
        for block, shape in scale_shift_tables.items()
        if not shape or shape[0] != 9
    }
    if invalid_scale_shift:
        raise ValueError(
            "Not an LTX-2.3 transformer: scale-shift table leading dimension must be 9 "
            f"(found {invalid_scale_shift})"
        )
    has_audio_signature = any(
        marker in key
        for key in keys
        for marker in ("audio_adaln_single", "audio_patchify_proj", "video_to_audio_attn")
    )
    if not has_audio_signature:
        raise ValueError("Not an LTX-2.3 AudioVideo transformer: audio-stream signature is missing")

    explicit_version = _metadata_model_version(source.metadata)
    if explicit_version and not explicit_version.startswith("2.3"):
        raise ValueError(f"Unsupported explicit LTX model version: {explicit_version}")
    model_version = explicit_version or "2.3.x-structural"

    components = {
        component
        for tensor in logical
        if (component := classify_ltx_key(tensor.name, tensor.component_hint)) is not None
    }
    if "transformer" not in components:
        raise ValueError("LTX-2.3 source has no transformer component")

    quant_contract, formats, quant_counts = _quant_contract(source, tensors)
    if quant_contract == "unknown":
        raise ValueError("Unable to identify the LTX source weight contract")

    dtype_counts = Counter(tensor.dtype for tensor in tensors)
    metadata_summary = {
        key: value
        for key, value in source.metadata.items()
        if key in {"model_version", "general.architecture", "general.name", "general.description"}
    }
    variant_hint, variant_evidence = _variant_identity(source.path, source.metadata)
    return SourceContract(
        family="ltx2",
        model_version=model_version,
        topology=source.topology,
        source_kind=source.source_kind,
        quant_contract=quant_contract,
        quant_formats=formats,
        tensor_count=len(tensors),
        logical_tensor_count=len(logical),
        transformer_blocks=blocks,
        components=tuple(sorted(components)),
        missing_components=missing_components(components),
        dtype_counts=dict(sorted(dtype_counts.items())),
        quant_counts=quant_counts,
        source_paths=tuple(sorted({tensor.origin for tensor in tensors})),
        variant_hint=variant_hint,
        variant_evidence=variant_evidence,
        pipeline_hint=None,
        metadata=metadata_summary,
    )
