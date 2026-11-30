from __future__ import annotations

import gc
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import LTX23_REQUIRED_COMPONENTS, SourceContract
from .mapping import (
    classify_ltx_key,
    is_auxiliary_quant_key,
    sanitize_ltx_key,
    should_quantize_target,
    transpose_for_mlx,
)
from .sources import SourceTensor, TensorSource, inspect_source, open_source
from ..ltx2_contract import UNCLASSIFIED_VARIANT, WORKFLOW_PIPELINE_CONTRACT


_VARIANT_FILENAMES = {
    UNCLASSIFIED_VARIANT: "transformer.safetensors",
    "dev": "transformer-dev.safetensors",
    "distilled": "transformer-distilled.safetensors",
    "distilled-1.1": "transformer-distilled-1.1.safetensors",
}

_PIPELINE_CONTRACTS = {
    UNCLASSIFIED_VARIANT: {WORKFLOW_PIPELINE_CONTRACT},
    "dev": {"dev_cfg", "dev_plus_dmd", "custom"},
    "distilled": {"native_distilled", "merged_distilled", "custom"},
    "distilled-1.1": {"native_distilled", "merged_distilled", "custom"},
}

_COMPONENT_FILES = {
    "connector": "connector.safetensors",
    "vae_decoder": "vae_decoder.safetensors",
    "vae_encoder": "vae_encoder.safetensors",
    "audio_vae": "audio_vae.safetensors",
    "vocoder": "vocoder.safetensors",
    "spatial_upscaler_x2_v1_1": "spatial_upscaler_x2_v1_1.safetensors",
}

_COMPONENT_AUXILIARY_FILES = {
    "spatial_upscaler_x2_v1_1": ("spatial_upscaler_x2_v1_1_config.json",),
}

_BASE_CONFIG = {
    "model_version": "2.3.0",
    "is_v2": True,
    "model_type": "AudioVideo",
    "num_attention_heads": 32,
    "attention_head_dim": 128,
    "in_channels": 128,
    "out_channels": 128,
    "num_layers": 48,
    "cross_attention_dim": 4096,
    "caption_channels": None,
    "apply_gated_attention": True,
    "audio_num_attention_heads": 32,
    "audio_attention_head_dim": 64,
    "audio_in_channels": 128,
    "audio_out_channels": 128,
    "audio_cross_attention_dim": 2048,
    "positional_embedding_theta": 10000.0,
    "positional_embedding_max_pos": [20, 2048, 2048],
    "audio_positional_embedding_max_pos": [20],
    "timestep_scale_multiplier": 1000,
    "av_ca_timestep_scale_multiplier": 1000,
    "norm_eps": 1e-6,
    "connector_positional_embedding_max_pos": [4096],
    "connector_rope_type": "SPLIT",
}


def pipeline_requires_spatial_upscaler(pipeline_contract: str) -> bool:
    return pipeline_contract in {"native_distilled", "dev_plus_dmd", "merged_distilled"}


@dataclass
class ConversionStats:
    source_tensors: int = 0
    output_tensors: int = 0
    target_q8_weights: int = 0
    target_dense_weights: int = 0
    q8_skipped_group_mismatch: int = 0


def _variant_manifest_name(variant: str) -> str:
    if variant == UNCLASSIFIED_VARIANT:
        return variant
    return "dev" if variant == "dev" else "distilled"


def _validate_variant_pipeline(variant: str, pipeline_contract: str) -> None:
    if variant not in _VARIANT_FILENAMES:
        raise ValueError(f"Unsupported LTX target variant: {variant}")
    if pipeline_contract not in _PIPELINE_CONTRACTS[variant]:
        allowed = ", ".join(sorted(_PIPELINE_CONTRACTS[variant]))
        raise ValueError(
            f"Pipeline contract {pipeline_contract!r} is incompatible with variant {variant!r}; "
            f"allowed: {allowed}"
        )


def _load_mlx():
    try:
        import mlx.core as mx
    except ImportError as exc:
        raise RuntimeError("LTX conversion requires MLX on Apple Silicon") from exc
    return mx


def _target_dense_array(mx: Any, value: np.ndarray, tensor: SourceTensor, *, quantized_source: bool):
    array = mx.array(np.ascontiguousarray(value))
    if not quantized_source and tensor.dtype == "F32":
        return array.astype(mx.float32)
    if not quantized_source and tensor.dtype == "F16":
        return array.astype(mx.float16)
    return array.astype(mx.bfloat16)


def _group_source_tensors(source: TensorSource) -> tuple[dict[str, list[SourceTensor]], list[SourceTensor]]:
    grouped: dict[str, list[SourceTensor]] = defaultdict(list)
    shared_stats: list[SourceTensor] = []
    for tensor in source.tensors:
        if is_auxiliary_quant_key(tensor.name):
            continue
        component = classify_ltx_key(tensor.name, tensor.component_hint)
        if component == "vae_shared_stats":
            shared_stats.append(tensor)
        elif component is not None:
            grouped[component].append(tensor)
    return grouped, shared_stats


def _read_shared_stats(
    source: TensorSource,
    tensors: list[SourceTensor],
) -> dict[str, tuple[np.ndarray, SourceTensor, bool]]:
    stats: dict[str, tuple[np.ndarray, SourceTensor, bool]] = {}
    for tensor in tensors:
        name = sanitize_ltx_key(tensor.name, "vae_shared_stats")
        if name is not None:
            stats[name] = (
                np.asarray(source.read_dense(tensor)),
                tensor,
                source.is_quantized(tensor),
            )
    return stats


def _output_filename(component: str, variant: str) -> str:
    if component == "transformer":
        return _VARIANT_FILENAMES[variant]
    return _COMPONENT_FILES[component]


def _add_video_vae_stats(
    mx: Any,
    output: dict[str, Any],
    component: str,
    stats: dict[str, tuple[np.ndarray, SourceTensor, bool]],
) -> None:
    if component == "vae_decoder":
        names = {"mean": "mean", "std": "std"}
    elif component == "vae_encoder":
        names = {"mean": "_mean_of_means", "std": "_std_of_means"}
    else:
        return
    for source_name, target_name in names.items():
        if source_name not in stats:
            continue
        raw_value, tensor, quantized_source = stats[source_name]
        value = _target_dense_array(
            mx,
            raw_value,
            tensor,
            quantized_source=quantized_source,
        )
        mx.eval(value)
        output[f"{component}.per_channel_statistics.{target_name}"] = value


def _convert_component(
    source: TensorSource,
    component: str,
    tensors: list[SourceTensor],
    output_dir: Path,
    *,
    variant: str,
    target: str,
    group_size: int,
    shared_stats: dict[str, tuple[np.ndarray, SourceTensor, bool]],
    stats: ConversionStats,
) -> int:
    mx = _load_mlx()
    output: dict[str, Any] = {}
    _add_video_vae_stats(mx, output, component, shared_stats)

    for tensor in sorted(tensors, key=lambda item: item.name):
        bare_key = sanitize_ltx_key(tensor.name, component)
        if bare_key is None:
            continue
        value = np.asarray(source.read_dense(tensor))
        if not np.all(np.isfinite(value)):
            raise ValueError(f"Non-finite values after source decode: {tensor.name}")
        value = transpose_for_mlx(component, bare_key, value)
        output_key = f"{component}.{bare_key}"
        quantized_source = source.is_quantized(tensor)
        stats.source_tensors += 1

        if target == "q8" and should_quantize_target(component, bare_key, tuple(value.shape)):
            if value.shape[-1] % group_size:
                dense = _target_dense_array(mx, value, tensor, quantized_source=quantized_source)
                mx.eval(dense)
                output[output_key] = dense
                stats.target_dense_weights += 1
                stats.q8_skipped_group_mismatch += 1
                continue

            dense = mx.array(np.ascontiguousarray(value)).astype(mx.bfloat16)
            mx.eval(dense)
            packed, scales, biases = mx.quantize(dense, bits=8, group_size=group_size)
            mx.eval(packed, scales, biases)
            output[output_key] = packed
            base = output_key[: -len(".weight")]
            output[f"{base}.scales"] = scales
            output[f"{base}.biases"] = biases
            stats.target_q8_weights += 1
            del dense
        else:
            dense = _target_dense_array(mx, value, tensor, quantized_source=quantized_source)
            mx.eval(dense)
            output[output_key] = dense
            stats.target_dense_weights += 1
        del value

    if not output:
        return 0
    output_path = output_dir / _output_filename(component, variant)
    mx.save_safetensors(str(output_path), output)
    stats.output_tensors += len(output)
    count = len(output)
    del output
    gc.collect()
    mx.clear_cache()
    from ..package_reuse import reuse_identical_file
    reuse_identical_file(output_path)
    return count


def _clone_or_copy(source: Path, destination: Path) -> str:
    from ..package_files import clone_or_copy
    return clone_or_copy(source, destination)


def _supply_donor_components(
    output_dir: Path,
    donor: Path | None,
    produced: set[str],
    *,
    pipeline_contract: str,
) -> dict[str, dict[str, str]]:
    if donor is None:
        return {}
    if not donor.is_dir():
        raise ValueError(f"Component donor is not a directory: {donor}")

    wanted = set(LTX23_REQUIRED_COMPONENTS) - {"transformer"} - produced
    if pipeline_requires_spatial_upscaler(pipeline_contract):
        wanted.add("spatial_upscaler_x2_v1_1")
    elif (pipeline_contract == WORKFLOW_PIPELINE_CONTRACT
          and (donor / _COMPONENT_FILES["spatial_upscaler_x2_v1_1"]).is_file()
          and (donor / "spatial_upscaler_x2_v1_1_config.json").is_file()):
        # Optional capability, not a statement about how the source was trained.
        wanted.add("spatial_upscaler_x2_v1_1")

    supplied: dict[str, dict[str, str]] = {}
    for component in sorted(wanted):
        filename = _COMPONENT_FILES.get(component)
        if filename is None:
            continue
        donor_path = donor / filename
        destination = output_dir / filename
        if not donor_path.is_file() or destination.exists():
            continue
        auxiliary_paths = [donor / name for name in _COMPONENT_AUXILIARY_FILES.get(component, ())]
        missing_auxiliary = [path.name for path in auxiliary_paths if not path.is_file()]
        if missing_auxiliary:
            raise ValueError(
                f"Component donor is missing required {component} sidecars: "
                + ", ".join(missing_auxiliary)
            )
        method = _clone_or_copy(donor_path, destination)
        produced.add(component)
        supplied[component] = {"source": str(donor_path), "materialization": method}
        for auxiliary_path in auxiliary_paths:
            auxiliary_method = _clone_or_copy(auxiliary_path, output_dir / auxiliary_path.name)
            supplied[component][f"{auxiliary_path.name}_source"] = str(auxiliary_path)
            supplied[component][f"{auxiliary_path.name}_materialization"] = auxiliary_method

    for optional in ("embedded_config.json",):
        if pipeline_contract == WORKFLOW_PIPELINE_CONTRACT:
            # A companion donor supplies components, not the new source's
            # transformer configuration. _write_manifests uses source metadata
            # (or the existing architecture defaults), never a donor override.
            continue
        donor_path = donor / optional
        destination = output_dir / optional
        if donor_path.is_file() and not destination.exists():
            _clone_or_copy(donor_path, destination)
    return supplied


def _write_manifests(
    output_dir: Path,
    contract: SourceContract,
    *,
    variant: str,
    pipeline_contract: str,
    target: str,
    group_size: int,
    produced: set[str],
    donor_components: dict[str, dict[str, str]],
    stats: ConversionStats,
    source_metadata: dict[str, str],
    source_identity: dict[str, Any] | None = None,
    conversion_origin: str | None = None,
) -> None:
    manifest_variant = _variant_manifest_name(variant)
    config = dict(_BASE_CONFIG)
    config["variants"] = {manifest_variant: {"cross_attention_adaln": True}}
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    embedded = source_metadata.get("config")
    if embedded and not (output_dir / "embedded_config.json").exists():
        try:
            embedded_payload = json.loads(embedded)
        except json.JSONDecodeError:
            embedded_payload = None
        if embedded_payload is not None:
            (output_dir / "embedded_config.json").write_text(
                json.dumps(embedded_payload, indent=2) + "\n", encoding="utf-8"
            )

    core_missing = [name for name in LTX23_REQUIRED_COMPONENTS if name not in produced]
    runtime_missing = list(core_missing)
    if pipeline_requires_spatial_upscaler(pipeline_contract) and "spatial_upscaler_x2_v1_1" not in produced:
        runtime_missing.append("spatial_upscaler_x2_v1_1")

    source_payload = contract.to_dict()
    source_payload.update(
        {
            "target_contract": "mlx_affine_q8" if target == "q8" else "dense_bf16",
            "target_group_size": group_size if target == "q8" else None,
            "target_variant": variant,
            "pipeline_contract": pipeline_contract,
            "produced_components": sorted(produced),
            "missing_runtime_components": runtime_missing,
            "donor_components": donor_components,
            "conversion_stats": asdict(stats),
        }
    )
    if source_identity:
        source_payload["source_identity"] = dict(source_identity)
    if conversion_origin:
        source_payload["conversion_origin"] = str(conversion_origin)
    (output_dir / "source_contract.json").write_text(
        json.dumps(source_payload, indent=2) + "\n", encoding="utf-8"
    )

    split_info = {
        "format": "split",
        "model_version": "2.3.0",
        "components": sorted(produced - {"transformer"}),
        "transformer_variants": [manifest_variant],
        "transformer_file": _VARIANT_FILENAMES[variant],
        "pipeline_contract": pipeline_contract,
        "source": str(contract.source_paths[0] if len(contract.source_paths) == 1 else "community-local"),
        "source_quant_contract": contract.quant_contract,
        "missing_components": runtime_missing,
        "delta": bool(runtime_missing),
        "quantized": target == "q8",
        "quantization_bits": 8 if target == "q8" else None,
        "recipe": "sdmlx-ltx-2.3-community-v1",
    }
    (output_dir / "split_model.json").write_text(json.dumps(split_info, indent=2) + "\n", encoding="utf-8")

    if target == "q8":
        quantize_config = {
            "quantization": {
                "bits": 8,
                "group_size": group_size,
                "only_transformer_blocks": True,
                "source_reconstructed_before_pack": True,
            }
        }
        (output_dir / "quantize_config.json").write_text(
            json.dumps(quantize_config, indent=2) + "\n", encoding="utf-8"
        )


def conversion_plan(
    source_path: str | Path,
    *,
    output_dir: str | Path,
    variant: str,
    pipeline_contract: str,
    target: str = "q8",
    group_size: int = 64,
    components_from: str | Path | None = None,
) -> dict[str, Any]:
    _validate_variant_pipeline(variant, pipeline_contract)
    if target not in {"q8", "bf16"}:
        raise ValueError(f"Unsupported target contract: {target}")
    if target == "q8" and group_size <= 0:
        raise ValueError("MLX Q8 group size must be positive")
    contract = inspect_source(source_path)
    if (
        contract.variant_hint is not None
        and contract.variant_evidence is not None
        and contract.variant_evidence.startswith("metadata:")
        and contract.variant_hint != variant
    ):
        raise ValueError(
            f"Target variant {variant!r} contradicts source identity {contract.variant_hint!r} "
            f"from {contract.variant_evidence}"
        )
    return {
        "source": str(Path(source_path)),
        "output": str(Path(output_dir)),
        "variant": variant,
        "pipeline_contract": pipeline_contract,
        "target": "mlx_affine_q8" if target == "q8" else "dense_bf16",
        "group_size": group_size if target == "q8" else None,
        "components_from": str(Path(components_from)) if components_from else None,
        "source_contract": contract.to_dict(),
    }


def convert_source(
    source_path: str | Path,
    *,
    output_dir: str | Path,
    variant: str,
    pipeline_contract: str,
    target: str = "q8",
    group_size: int = 64,
    components_from: str | Path | None = None,
    source_identity: dict[str, Any] | None = None,
    conversion_origin: str | None = None,
) -> dict[str, Any]:
    plan = conversion_plan(
        source_path,
        output_dir=output_dir,
        variant=variant,
        pipeline_contract=pipeline_contract,
        target=target,
        group_size=group_size,
        components_from=components_from,
    )
    contract = SourceContract.from_dict(plan["source_contract"])
    source = open_source(source_path)
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    grouped, shared_tensors = _group_source_tensors(source)
    shared_stats = _read_shared_stats(source, shared_tensors)
    stats = ConversionStats()
    produced: set[str] = set()
    for component in ("transformer", "connector", "vae_decoder", "vae_encoder", "audio_vae", "vocoder"):
        tensors = grouped.get(component, [])
        if not tensors:
            continue
        count = _convert_component(
            source,
            component,
            tensors,
            output,
            variant=variant,
            target=target,
            group_size=group_size,
            shared_stats=shared_stats,
            stats=stats,
        )
        if count:
            produced.add(component)

    donor = Path(components_from) if components_from is not None else None
    donor_components = _supply_donor_components(
        output,
        donor,
        produced,
        pipeline_contract=pipeline_contract,
    )
    _write_manifests(
        output,
        contract,
        variant=variant,
        pipeline_contract=pipeline_contract,
        target=target,
        group_size=group_size,
        produced=produced,
        donor_components=donor_components,
        stats=stats,
        source_metadata=source.metadata,
        source_identity=source_identity,
        conversion_origin=conversion_origin,
    )
    plan["result"] = {
        "produced_components": sorted(produced),
        "donor_components": donor_components,
        "stats": asdict(stats),
        "output": str(output),
    }
    return plan
