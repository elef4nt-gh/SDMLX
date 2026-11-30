from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from ..ltx2_contract import DMD_STRENGTH, RUNTIME_VERSION
from .converter import _clone_or_copy
from .safetensors_io import SafeTensorRecord, read_header


TARGET_VARIANT = "distilled-1.1"
TARGET_PIPELINE_CONTRACT = "merged_distilled"
TARGET_TRANSFORMER = "transformer-distilled-1.1.safetensors"
DMD_BAKE_RECIPE = "sdmlx-ltx-2.3-dmd-bake-v2"
_COMPATIBLE_DMD_BAKE_RECIPES = frozenset(
    {"sdmlx-ltx-2.3-dmd-bake-v1", DMD_BAKE_RECIPE}
)

_BASE_COMPONENTS = ("connector", "vae_encoder", "vae_decoder", "audio_vae", "vocoder")
_UPSCALER_COMPONENT = "spatial_upscaler_x2_v1_1"
_UPSCALER_FILE = f"{_UPSCALER_COMPONENT}.safetensors"
_UPSCALER_CONFIG_FILE = f"{_UPSCALER_COMPONENT}_config.json"
LTX23_CONNECTOR_AGGREGATE_KEYS = (
    "connector.text_embedding_projection.audio_aggregate_embed.bias",
    "connector.text_embedding_projection.audio_aggregate_embed.weight",
    "connector.text_embedding_projection.video_aggregate_embed.bias",
    "connector.text_embedding_projection.video_aggregate_embed.weight",
)


def _connector_records(path: Path) -> dict[str, SafeTensorRecord]:
    if not path.is_file():
        raise ValueError(f"LTX-2 package is missing connector.safetensors: {path.parent}")
    return {record.key: record for record in read_header(path).records}


def inspect_ltx2_connector(path: str | Path) -> dict[str, Any]:
    connector = Path(path).expanduser().resolve()
    records = _connector_records(connector)
    missing = tuple(sorted(set(LTX23_CONNECTOR_AGGREGATE_KEYS) - set(records)))
    return {
        "path": str(connector),
        "tensor_count": len(records),
        "missing_aggregate_keys": missing,
        "mode": "base_complete" if not missing else "aggregate_supplement_required",
    }


def distilled_connector_plan(base_connector: Path, donor_connector: Path) -> dict[str, Any]:
    base_records = _connector_records(base_connector)
    donor_records = _connector_records(donor_connector)
    required_aggregate = set(LTX23_CONNECTOR_AGGREGATE_KEYS)
    missing_donor = sorted(required_aggregate - set(donor_records))
    if missing_donor:
        raise ValueError(
            "LTX-2.3 Distilled donor connector is missing aggregate projections: "
            + ", ".join(missing_donor)
        )

    base_only = sorted(set(base_records) - set(donor_records))
    if base_only:
        raise ValueError(
            "LTX-2.3 Dev connector contains tensors outside the Distilled-v1.1 schema: "
            + ", ".join(base_only[:8])
        )

    mismatches = []
    for key in sorted(base_records):
        base = base_records[key]
        donor = donor_records[key]
        if base.shape != donor.shape:
            mismatches.append(
                f"{key}: base={base.dtype}{base.shape}, donor={donor.dtype}{donor.shape}"
            )
    if mismatches:
        raise ValueError(
            "LTX-2.3 Dev and Distilled connector schemas disagree: "
            + "; ".join(mismatches[:8])
        )

    supplement = tuple(sorted(set(donor_records) - set(base_records)))
    unsupported_missing = sorted(set(supplement) - required_aggregate)
    if unsupported_missing:
        raise ValueError(
            "LTX-2.3 Dev connector is missing non-aggregate Distilled tensors: "
            + ", ".join(unsupported_missing[:8])
        )
    return {
        "base_connector": str(base_connector),
        "donor_connector": str(donor_connector),
        "base_tensor_count": len(base_records),
        "donor_tensor_count": len(donor_records),
        "supplement_keys": supplement,
        "mode": "base_plus_distilled_aggregates" if supplement else "base_complete",
    }


# Kept as an internal alias for existing converter call sites. Runtime and
# conversion now share the same schema validator instead of duplicating it.
_distilled_connector_plan = distilled_connector_plan


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"LTX-2 package is missing {path.name}: {path.parent}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"LTX-2 package has an unreadable {path.name}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"LTX-2 package {path.name} must contain a JSON object")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _base_identity(package: Path, transformer: Path) -> dict[str, Any]:
    source = _read_json_object(package / "source_contract.json")
    source_identity = source.get("source_identity")
    if not isinstance(source_identity, dict):
        source_identity = {}
    stat = transformer.stat()
    return {
        "source_content_digest": source_identity.get("source_content_digest"),
        "source_size": source_identity.get("source_size"),
        "transformer_size": int(stat.st_size),
        "transformer_mtime_ns": int(stat.st_mtime_ns),
    }


def _base_identity_matches(stored: Any, current: dict[str, Any]) -> bool:
    if not isinstance(stored, dict):
        return False
    stored_digest = stored.get("source_content_digest")
    current_digest = current.get("source_content_digest")
    if stored_digest and current_digest:
        return (
            stored_digest == current_digest
            and int(stored.get("source_size") or -1) == int(current.get("source_size") or -2)
        )
    return (
        int(stored.get("transformer_size") or -1) == int(current.get("transformer_size") or -2)
        and int(stored.get("transformer_mtime_ns") or -1)
        == int(current.get("transformer_mtime_ns") or -2)
    )


def _family_root(sdmlx_root: str | Path) -> Path:
    root = Path(sdmlx_root).expanduser().resolve()
    return root if root.name.casefold() == "ltx-2.3" else root / "LTX-2.3"


def _iter_packages(root: Path):
    if not root.is_dir():
        return
    for dirpath, dirnames, _filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if not name.startswith("."))
        for dirname in tuple(dirnames):
            if not dirname.endswith(".sdmlx"):
                continue
            package = Path(dirpath) / dirname
            if package.is_dir():
                yield package
            dirnames.remove(dirname)


def _safe_output_stem(package: Path) -> str:
    stem = package.name.removesuffix(".sdmlx")
    for suffix in ("-dev-mlx-q8-lab", "-dev-mlx-q8", "-mlx-q8-lab", "-mlx-q8"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    stem = re.sub(r"[^A-Za-z0-9._ +()-]+", "_", stem).strip(" .")
    return stem or "ltx2-dev"


def _matching_package(
    root: Path,
    *,
    base_package: Path,
    base_identity: dict[str, Any],
    dmd_sha256: str,
    donor_connector: Path,
) -> tuple[Path | None, Path | None]:
    from ..ltx2_contract import inspect_ltx2_package

    matches: list[tuple[int, str, Path]] = []
    repairable: list[tuple[int, str, Path]] = []
    for package in _iter_packages(root):
        try:
            source = _read_json_object(package / "source_contract.json")
            dmd_bake = dict(source.get("dmd_bake") or {})
            stored_base = dict(source.get("base_package") or {})
            if source.get("family") != "ltx2":
                continue
            if source.get("target_variant") != TARGET_VARIANT:
                continue
            if source.get("pipeline_contract") != TARGET_PIPELINE_CONTRACT:
                continue
            recipe = source.get("recipe")
            if recipe is None:
                if (
                    source.get("topology") != "split_dmd_bake"
                    or source.get("source_kind") != "sdmlx_dev_package_plus_dmd_lora"
                ):
                    continue
            elif recipe not in _COMPATIBLE_DMD_BAKE_RECIPES:
                continue
            if dmd_bake.get("sha256") != dmd_sha256:
                continue
            if not math.isclose(float(dmd_bake.get("strength")), DMD_STRENGTH, abs_tol=1e-9):
                continue
            identity_matches = _base_identity_matches(stored_base.get("identity"), base_identity)
            legacy_path = stored_base.get("path")
            if not identity_matches and legacy_path:
                identity_matches = Path(str(legacy_path)).expanduser().resolve() == base_package
            if not identity_matches:
                continue
            inspected = inspect_ltx2_package(package)
            if (
                inspected["variant"] != TARGET_VARIANT
                or inspected["pipeline_contract"] != TARGET_PIPELINE_CONTRACT
            ):
                continue
            connector = _distilled_connector_plan(
                package / "connector.safetensors", donor_connector
            )
            target = matches if not connector["supplement_keys"] else repairable
            target.append((-package.stat().st_mtime_ns, str(package).lower(), package))
        except (OSError, TypeError, ValueError):
            continue
    valid = min(matches)[2] if matches else None
    incomplete = min(repairable)[2] if repairable else None
    return valid, incomplete


def _target_path(root: Path, base_package: Path, base_identity: dict[str, Any], dmd_sha256: str) -> Path:
    candidate = root / f"{_safe_output_stem(base_package)}-dmd05-mlx-q8.sdmlx"
    if not candidate.exists():
        return candidate
    token_payload = json.dumps(base_identity, sort_keys=True, separators=(",", ":")) + dmd_sha256
    token = hashlib.sha256(token_payload.encode("utf-8")).hexdigest()[:12]
    candidate = root / f"{_safe_output_stem(base_package)}-dmd05-mlx-q8-{token}.sdmlx"
    suffix = 2
    while candidate.exists():
        candidate = root / f"{_safe_output_stem(base_package)}-dmd05-mlx-q8-{token}-{suffix}.sdmlx"
        suffix += 1
    return candidate


def plan_ltx2_dmd_package(
    model: dict[str, Any],
    *,
    lora_path: str | Path,
    sdmlx_root: str | Path,
    donor_model_dir: str | Path,
    strength: float = DMD_STRENGTH,
) -> dict[str, Any]:
    from ..ltx2_contract import (
        inspect_ltx2_lora,
        inspect_ltx2_package,
        runtime_dmd_path,
        validate_ltx2_upscaler_model_dir,
    )

    if not isinstance(model, dict) or model.get("model_family") != "ltx2":
        raise ValueError("LTX-2 DMD conversion requires an explicit LTX-2 model input.")
    if model.get("loras"):
        raise ValueError("LTX-2 DMD conversion requires a clean Dev base without a normal LoRA stack.")
    if not math.isclose(float(strength), DMD_STRENGTH, abs_tol=1e-9):
        raise ValueError("The validated LTX-2.3 DMD bake contract requires strength=0.5.")

    base_package = Path(str(model.get("model_dir") or "")).expanduser().resolve()
    package = inspect_ltx2_package(base_package)
    if package["variant"] != "dev" or package["pipeline_contract"] != "dev_cfg":
        raise ValueError("LTX-2 DMD conversion requires an explicit dev/dev_cfg base package.")
    if not package.get("quantized") or int(package.get("quantization_bits") or 0) != 8:
        raise ValueError("LTX-2 DMD conversion requires an MLX affine-Q8 Dev package.")
    quantization = dict(_read_json_object(base_package / "quantize_config.json").get("quantization") or {})
    if int(quantization.get("bits") or 0) != 8:
        raise ValueError("LTX-2 DMD conversion requires quantize_config.json with bits=8.")
    group_size = int(quantization.get("group_size") or 0)
    if group_size <= 0:
        raise ValueError("LTX-2 DMD conversion requires a declared positive Q8 group size.")

    transformer = Path(package["transformer"]).resolve()
    declared_transformer = model.get("transformer")
    if declared_transformer and Path(str(declared_transformer)).expanduser().resolve() != transformer:
        raise ValueError("LTX-2 model input disagrees with its package-resolved Dev transformer.")

    resolved_lora = Path(lora_path).expanduser().resolve()
    attached_dmd = model.get("runtime_dmd")
    if attached_dmd is not None:
        attached_path, attached_strength = runtime_dmd_path(model)
        if Path(attached_path).resolve() != resolved_lora or not math.isclose(
            attached_strength, DMD_STRENGTH, abs_tol=1e-9
        ):
            raise ValueError("The selected DMD LoRA disagrees with the attached transient DMD contract.")

    connector = base_package / "connector.safetensors"
    dmd_contract = inspect_ltx2_lora(
        resolved_lora,
        transformer_path=transformer,
        connector_path=connector,
        quantization_bits=package.get("quantization_bits"),
    )
    if (
        dmd_contract.get("kind") != "distillation"
        or dmd_contract.get("classification_source") != "metadata_and_target_signature"
    ):
        raise ValueError("The selected LoRA is not the validated LTX-2.3 DMD/distillation adapter.")
    if dmd_contract.get("mapped_target_count") != dmd_contract.get("pair_count"):
        raise ValueError("The LTX-2.3 DMD adapter does not map completely to the selected Dev package.")

    donor = Path(validate_ltx2_upscaler_model_dir(donor_model_dir)).resolve()
    donor_package = inspect_ltx2_package(donor)
    base_connector = base_package / "connector.safetensors"
    donor_connector = donor / "connector.safetensors"
    connector = _distilled_connector_plan(base_connector, donor_connector)
    dmd_sha256 = _sha256(resolved_lora)
    identity = _base_identity(base_package, transformer)
    output_root = _family_root(sdmlx_root)
    existing, repair_existing = _matching_package(
        output_root,
        base_package=base_package,
        base_identity=identity,
        dmd_sha256=dmd_sha256,
        donor_connector=donor_connector,
    )
    output = existing or repair_existing or _target_path(
        output_root, base_package, identity, dmd_sha256
    )
    return {
        "operation": "bake_dmd",
        "base_package": str(base_package),
        "base_transformer": str(transformer),
        "base_identity": identity,
        "source_variant": "dev",
        "source_pipeline_contract": "dev_cfg",
        "lora": str(resolved_lora),
        "lora_identity": {
            **dmd_contract["file_identity"],
            "sha256": dmd_sha256,
        },
        "strength": DMD_STRENGTH,
        "dmd_contract": dmd_contract,
        "components_from": str(donor),
        "donor_variant": donor_package["variant"],
        "donor_pipeline_contract": donor_package["pipeline_contract"],
        "upscaler": str(donor / _UPSCALER_FILE),
        "upscaler_config": str(donor / _UPSCALER_CONFIG_FILE),
        "base_connector": str(base_connector),
        "donor_connector": str(donor_connector),
        "connector_contract": connector,
        "connector_supplement_keys": connector["supplement_keys"],
        "output": str(output),
        "existing": str(existing) if existing is not None else None,
        "repair_existing": str(repair_existing) if repair_existing is not None else None,
        "target_variant": TARGET_VARIANT,
        "pipeline_contract": TARGET_PIPELINE_CONTRACT,
        "transformer_file": TARGET_TRANSFORMER,
        "target_contract": "mlx_affine_q8",
        "target_group_size": group_size,
    }


def _write_manifests(
    output: Path,
    plan: dict[str, Any],
    *,
    materialized: dict[str, dict[str, Any]],
) -> None:
    base = Path(plan["base_package"])
    config = _read_json_object(base / "config.json")
    config["variants"] = {"distilled": {"cross_attention_adaln": True}}
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    produced = ["transformer", *_BASE_COMPONENTS, _UPSCALER_COMPONENT]
    lora_identity = dict(plan["lora_identity"])
    source_contract = {
        "family": "ltx2",
        "model_version": str(config["model_version"]),
        "topology": "split_dmd_bake",
        "source_kind": "sdmlx_dev_package_plus_dmd_lora",
        "source_paths": [plan["base_package"], plan["lora"]],
        "quant_contract": "mlx_affine_q8",
        "target_contract": "mlx_affine_q8",
        "target_group_size": plan["target_group_size"],
        "target_variant": TARGET_VARIANT,
        "pipeline_contract": TARGET_PIPELINE_CONTRACT,
        "produced_components": produced,
        "missing_runtime_components": [],
        "conversion_origin": "sdmlx_speed_patch_converter",
        "recipe": DMD_BAKE_RECIPE,
        "created_at_unix": int(time.time()),
        "donor_components": materialized,
        "base_package": {
            "path": plan["base_package"],
            "transformer": Path(plan["base_transformer"]).name,
            "variant": plan["source_variant"],
            "pipeline_contract": plan["source_pipeline_contract"],
            "identity": plan["base_identity"],
        },
        "dmd_bake": {
            "path": plan["lora"],
            "sha256": lora_identity["sha256"],
            "size": int(lora_identity["size"]),
            "mtime_ns": int(lora_identity["mtime_ns"]),
            "strength": DMD_STRENGTH,
            "rank_distribution": plan["dmd_contract"]["rank_distribution"],
            "pair_count": plan["dmd_contract"]["pair_count"],
            "mapped_target_count": plan["dmd_contract"]["mapped_target_count"],
            "runtime": f"ltx-2-mlx@v{RUNTIME_VERSION}",
        },
        "distilled_connector": {
            "mode": plan["connector_contract"]["mode"],
            "base_tensor_count": plan["connector_contract"]["base_tensor_count"],
            "final_tensor_count": plan["connector_contract"]["donor_tensor_count"],
            "supplement_source": plan["donor_connector"],
            "supplement_keys": list(plan["connector_supplement_keys"]),
        },
    }
    (output / "source_contract.json").write_text(
        json.dumps(source_contract, indent=2) + "\n", encoding="utf-8"
    )

    split = {
        "format": "split",
        "model_version": str(config["model_version"]),
        "components": [*_BASE_COMPONENTS, _UPSCALER_COMPONENT],
        "transformer_variants": ["distilled"],
        "transformer_file": TARGET_TRANSFORMER,
        "pipeline_contract": TARGET_PIPELINE_CONTRACT,
        "source": "sdmlx-ltx-2.3-dmd-bake",
        "source_quant_contract": "mlx_affine_q8",
        "missing_components": [],
        "delta": False,
        "quantized": True,
        "quantization_bits": 8,
        "recipe": DMD_BAKE_RECIPE,
    }
    (output / "split_model.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    quantize = {
        "quantization": {
            "bits": 8,
            "group_size": plan["target_group_size"],
            "only_transformer_blocks": True,
            "dmd_fused_before_package_load": True,
        }
    }
    (output / "quantize_config.json").write_text(
        json.dumps(quantize, indent=2) + "\n", encoding="utf-8"
    )


def _default_fusion_writer(plan: dict[str, Any], destination: Path) -> None:
    from ..ltx2_runtime_bootstrap import validate_ltx2_runtime

    validate_ltx2_runtime()
    import mlx.core as mx
    from ltx_core_mlx.utils.memory import aggressive_cleanup
    from ltx_core_mlx.utils.weights import load_split_safetensors
    from ltx_pipelines_mlx.utils._orchestration import fuse_pending_loras

    transformer_weights = None
    fused = None
    prefixed = None
    try:
        transformer_weights = load_split_safetensors(
            Path(plan["base_transformer"]), prefix="transformer."
        )
        fused = fuse_pending_loras(transformer_weights, [(plan["lora"], DMD_STRENGTH)])
        prefixed = {f"transformer.{key}": value for key, value in fused.items()}
        mx.save_safetensors(str(destination), prefixed)
    finally:
        del prefixed, fused, transformer_weights
        gc.collect()
        aggressive_cleanup()


def _default_connector_writer(plan: dict[str, Any], destination: Path) -> None:
    from ..ltx2_runtime_bootstrap import validate_ltx2_runtime

    validate_ltx2_runtime()
    import mlx.core as mx
    from ltx_core_mlx.utils.memory import aggressive_cleanup

    base_weights = None
    donor_weights = None
    combined = None
    try:
        base_weights = mx.load(plan["base_connector"])
        donor_weights = mx.load(plan["donor_connector"])
        combined = dict(base_weights)
        for key in plan["connector_supplement_keys"]:
            combined[key] = donor_weights[key]
        mx.save_safetensors(str(destination), combined)
    finally:
        del combined, donor_weights, base_weights
        gc.collect()
        aggressive_cleanup()


def _materialize_components(
    partial: Path,
    plan: dict[str, Any],
    *,
    connector_writer: Callable[[dict[str, Any], Path], None] | None = None,
) -> dict[str, dict[str, Any]]:
    base = Path(plan["base_package"])
    materialized: dict[str, dict[str, Any]] = {}
    for component in _BASE_COMPONENTS:
        source = base / f"{component}.safetensors"
        destination = partial / source.name
        if component == "connector" and plan["connector_supplement_keys"]:
            writer = connector_writer or _default_connector_writer
            writer(plan, destination)
            materialized[component] = {
                "source": str(source),
                "materialization": "base_plus_distilled_aggregates",
                "supplement_source": plan["donor_connector"],
                "supplement_keys": list(plan["connector_supplement_keys"]),
            }
        else:
            method = _clone_or_copy(source, destination)
            materialized[component] = {"source": str(source), "materialization": method}

    final_connector = _distilled_connector_plan(
        partial / "connector.safetensors", Path(plan["donor_connector"])
    )
    if final_connector["supplement_keys"]:
        raise RuntimeError(
            "LTX-2.3 DMD output connector is still missing Distilled aggregate projections."
        )

    upscaler = Path(plan["upscaler"])
    upscaler_config = Path(plan["upscaler_config"])
    materialized[_UPSCALER_COMPONENT] = {
        "source": str(upscaler),
        "materialization": _clone_or_copy(upscaler, partial / _UPSCALER_FILE),
        "config_source": str(upscaler_config),
        "config_materialization": _clone_or_copy(
            upscaler_config, partial / _UPSCALER_CONFIG_FILE
        ),
    }
    embedded = base / "embedded_config.json"
    if embedded.is_file():
        _clone_or_copy(embedded, partial / embedded.name)
    return materialized


def _install_atomic(partial: Path, output: Path, *, replacing: bool) -> None:
    if not output.exists():
        partial.replace(output)
        return
    if not replacing:
        raise FileExistsError(f"LTX-2.3 DMD target appeared during conversion: {output}")

    backup = output.parent / f".{output.name}.previous-{uuid.uuid4().hex[:8]}"
    output.replace(backup)
    try:
        partial.replace(output)
    except Exception:
        backup.replace(output)
        raise
    else:
        shutil.rmtree(backup, ignore_errors=True)


def prepare_ltx2_dmd_package(
    model: dict[str, Any],
    *,
    lora_path: str | Path,
    sdmlx_root: str | Path,
    donor_model_dir: str | Path,
    force_rebuild: bool = False,
    strength: float = DMD_STRENGTH,
    fusion_writer: Callable[[dict[str, Any], Path], None] | None = None,
    connector_writer: Callable[[dict[str, Any], Path], None] | None = None,
    logger: Callable[[str], None] | None = None,
    mark_package: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    from ..ltx2_contract import inspect_ltx2_package

    plan = plan_ltx2_dmd_package(
        model,
        lora_path=lora_path,
        sdmlx_root=sdmlx_root,
        donor_model_dir=donor_model_dir,
        strength=strength,
    )
    existing = Path(plan["existing"]) if plan["existing"] else None
    repair_existing = Path(plan["repair_existing"]) if plan["repair_existing"] else None
    if existing is not None and not force_rebuild:
        if mark_package:
            mark_package(str(existing))
        if logger:
            logger(f"SDMLX Speed Patch Converter: reused LTX-2.3 container {existing.name}.")
        return {
            "package_path": str(existing),
            "built": False,
            "reused": True,
            "mapped_target_count": int(plan["dmd_contract"]["mapped_target_count"]),
            "pipeline_contract": TARGET_PIPELINE_CONTRACT,
            "repaired": False,
        }

    output = Path(plan["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.parent / f".{output.name}.partial-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    partial.mkdir()
    if logger:
        logger(f"SDMLX Speed Patch Converter: building LTX-2.3 container {output.name}...")
    writer = fusion_writer or _default_fusion_writer
    try:
        materialized = _materialize_components(
            partial,
            plan,
            connector_writer=connector_writer,
        )
        writer(plan, partial / TARGET_TRANSFORMER)
        if not (partial / TARGET_TRANSFORMER).is_file():
            raise RuntimeError("LTX-2.3 DMD fusion did not produce the declared transformer.")
        _write_manifests(partial, plan, materialized=materialized)
        inspected = inspect_ltx2_package(partial)
        if (
            inspected["variant"] != TARGET_VARIANT
            or inspected["pipeline_contract"] != TARGET_PIPELINE_CONTRACT
        ):
            raise RuntimeError("LTX-2.3 DMD output disagrees with the merged_distilled contract.")
        _install_atomic(
            partial,
            output,
            replacing=bool(repair_existing or (existing and force_rebuild)),
        )
    except Exception:
        shutil.rmtree(partial, ignore_errors=True)
        raise

    if mark_package:
        mark_package(str(output))
    if logger:
        logger(f"SDMLX Speed Patch Converter: created LTX-2.3 container {output.name}.")
    return {
        "package_path": str(output),
        "built": True,
        "reused": False,
        "mapped_target_count": int(plan["dmd_contract"]["mapped_target_count"]),
        "pipeline_contract": TARGET_PIPELINE_CONTRACT,
        "repaired": repair_existing is not None,
    }


__all__ = [
    "DMD_BAKE_RECIPE",
    "DMD_STRENGTH",
    "TARGET_PIPELINE_CONTRACT",
    "TARGET_TRANSFORMER",
    "TARGET_VARIANT",
    "plan_ltx2_dmd_package",
    "prepare_ltx2_dmd_package",
]
