from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Callable

from .converter import convert_source, pipeline_requires_spatial_upscaler
from .sources import inspect_source


SOURCE_CONTRACT_AUTO = "auto"
SOURCE_CONTRACT_DEV = "LTX-2 Base/Dev"
SOURCE_CONTRACT_DISTILLED = "LTX-2 Distilled"
SOURCE_CONTRACT_DISTILLED_1_1 = "LTX-2 Distilled 1.1"
SOURCE_CONTRACT_OPTIONS = (
    SOURCE_CONTRACT_AUTO,
    SOURCE_CONTRACT_DEV,
    SOURCE_CONTRACT_DISTILLED,
    SOURCE_CONTRACT_DISTILLED_1_1,
)

_SELECTION_VARIANTS = {
    SOURCE_CONTRACT_DEV: "dev",
    SOURCE_CONTRACT_DISTILLED: "distilled",
    SOURCE_CONTRACT_DISTILLED_1_1: "distilled-1.1",
}


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _iter_packages(root: Path):
    if not root.is_dir():
        return
    for dirpath, dirnames, _filenames in os.walk(root):
        dirnames[:] = sorted(
            name
            for name in dirnames
            if not name.startswith(".")
            and name not in {"cache", "AccelerationPatches", "SpeedPatches"}
        )
        for dirname in tuple(dirnames):
            if not dirname.endswith(".sdmlx"):
                continue
            package = Path(dirpath) / dirname
            if package.is_dir():
                yield package
            dirnames.remove(dirname)


def _normalized_identity(identity: dict[str, Any]) -> dict[str, Any]:
    return {
        key: identity.get(key)
        for key in (
            "source_name",
            "source_path",
            "source_size",
            "source_mtime_ns",
            "source_content_digest",
        )
        if identity.get(key) is not None
    }


def _identity_matches(stored: dict[str, Any] | None, current: dict[str, Any]) -> bool:
    if not isinstance(stored, dict):
        return False
    stored_digest = stored.get("source_content_digest")
    current_digest = current.get("source_content_digest")
    if stored_digest and current_digest:
        return (
            stored_digest == current_digest
            and int(stored.get("source_size") or -1) == int(current.get("source_size") or -2)
        )
    return all(
        stored.get(key) == current.get(key)
        for key in ("source_path", "source_size", "source_mtime_ns")
    )


def _pipeline_for_variant(variant: str) -> str:
    return "dev_cfg" if variant == "dev" else "native_distilled"


def resolve_variant(contract, selection: str) -> tuple[str, str]:
    if selection not in SOURCE_CONTRACT_OPTIONS:
        raise ValueError(f"Unsupported LTX source contract selection: {selection!r}")
    explicit = _SELECTION_VARIANTS.get(selection)
    if explicit is not None:
        return explicit, _pipeline_for_variant(explicit)

    evidence = str(contract.variant_evidence or "")
    if contract.variant_hint and evidence.startswith("metadata:"):
        variant = str(contract.variant_hint)
        return variant, _pipeline_for_variant(variant)
    from ..ltx2_contract import UNCLASSIFIED_VARIANT, WORKFLOW_PIPELINE_CONTRACT
    return UNCLASSIFIED_VARIANT, WORKFLOW_PIPELINE_CONTRACT


def _matching_packages(
    root: Path,
    identity: dict[str, Any],
    selection: str,
) -> list[Path]:
    explicit_variant = _SELECTION_VARIANTS.get(selection)
    matches: list[Path] = []
    for package in _iter_packages(root):
        source_contract = _read_json(package / "source_contract.json")
        if not source_contract or source_contract.get("family") != "ltx2":
            continue
        if not _identity_matches(source_contract.get("source_identity"), identity):
            continue
        if explicit_variant and source_contract.get("target_variant") != explicit_variant:
            continue
        matches.append(package)
    return matches


def find_existing_package(
    root: str | Path,
    identity: dict[str, Any],
    selection: str,
) -> Path | None:
    from ..ltx2_contract import inspect_ltx2_package

    candidates = _matching_packages(Path(root), identity, selection)
    valid: list[tuple[str, Path]] = []
    for package in candidates:
        try:
            inspected = inspect_ltx2_package(package)
        except ValueError:
            continue
        valid.append((str(inspected["variant"]), package))
    if not valid:
        return None
    variants = {variant for variant, _package in valid}
    if selection == SOURCE_CONTRACT_AUTO and len(variants) > 1:
        raise ValueError(
            "SDMLX LTX-2.3: multiple converted variants match this source. "
            "Select the intended .sdmlx package directly from the checkpoint list."
        )
    return sorted((package for _variant, package in valid), key=lambda path: str(path).lower())[0]


def find_component_donor(root: str | Path, *, exclude: str | Path | None = None) -> Path | None:
    from ..ltx2_contract import inspect_ltx2_package

    excluded = Path(exclude).resolve() if exclude is not None else None
    candidates: list[tuple[int, str, Path]] = []
    for package in _iter_packages(Path(root)):
        try:
            resolved = package.resolve()
            if excluded is not None and resolved == excluded:
                continue
            inspected = inspect_ltx2_package(resolved)
        except (OSError, ValueError):
            continue
        official_score = 0 if inspected.get("package_origin") == "official_legacy" else 1
        candidates.append((official_score, str(resolved).lower(), resolved))
    return min(candidates)[2] if candidates else None


def _safe_package_stem(source: Path) -> str:
    name = re.sub(r"[^A-Za-z0-9._ +()-]+", "_", source.stem).strip(" .")
    return name or "ltx2-checkpoint"


def _target_package_path(root: Path, source: Path, variant: str, identity: dict[str, Any]) -> Path:
    family_root = root / "LTX-2.3"
    family_root.mkdir(parents=True, exist_ok=True)
    variant_label = variant.replace(".", "_")
    base = f"{_safe_package_stem(source)}-{variant_label}-mlx-q8"
    candidate = family_root / f"{base}.sdmlx"
    if not candidate.exists():
        return candidate
    digest = str(identity.get("source_content_digest") or "unknown")[:12]
    candidate = family_root / f"{base}-{digest}.sdmlx"
    suffix = 2
    while candidate.exists():
        candidate = family_root / f"{base}-{digest}-{suffix}.sdmlx"
        suffix += 1
    return candidate


def prepare_ltx2_source_package(
    source_path: str | Path,
    *,
    sdmlx_root: str | Path,
    source_contract_selection: str,
    source_identity: dict[str, Any],
    logger: Callable[[str], None] | None = None,
    mark_package: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    from ..ltx2_contract import inspect_ltx2_package

    source = Path(source_path).expanduser().resolve()
    root = Path(sdmlx_root).expanduser().resolve()
    normalized_identity = _normalized_identity(source_identity)

    existing = find_existing_package(root, normalized_identity, source_contract_selection)
    if existing is not None:
        return {"package_path": str(existing), "reused": True}

    contract = inspect_source(source)
    variant, pipeline_contract = resolve_variant(contract, source_contract_selection)
    needs_donor = bool(contract.missing_components) or pipeline_requires_spatial_upscaler(
        pipeline_contract
    )
    from ..ltx2_contract import WORKFLOW_PIPELINE_CONTRACT
    donor = find_component_donor(root) if needs_donor or pipeline_contract == WORKFLOW_PIPELINE_CONTRACT else None
    if needs_donor and donor is None:
        missing = ", ".join(contract.missing_components) or "spatial upscaler"
        raise ValueError(
            "SDMLX LTX-2.3: automatic conversion needs a complete compatible LTX-2.3 "
            f".sdmlx package as component donor (missing: {missing})."
        )

    target = _target_package_path(root, source, variant, normalized_identity)
    partial = target.parent / f".{target.name}.partial-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    if logger:
        logger(f"SDMLX Loader Universal: converting LTX-2.3 {source.name} -> {target.name}")
    try:
        result = convert_source(
            source,
            output_dir=partial,
            variant=variant,
            pipeline_contract=pipeline_contract,
            target="q8",
            group_size=64,
            components_from=donor,
            source_identity=normalized_identity,
            conversion_origin="sdmlx_universal_loader",
        )
        inspected = inspect_ltx2_package(partial)
        if inspected["variant"] != variant or inspected["pipeline_contract"] != pipeline_contract:
            raise ValueError("Converted LTX-2.3 package disagrees with its requested runtime contract.")
        if target.exists():
            raise FileExistsError(f"LTX-2.3 package target appeared during conversion: {target}")
        partial.replace(target)
    except Exception:
        shutil.rmtree(partial, ignore_errors=True)
        raise

    if mark_package:
        mark_package(str(target))
    if logger:
        logger(f"SDMLX Loader Universal: created LTX-2.3 container {target.name}")
    return {
        "package_path": str(target),
        "reused": False,
        "variant": variant,
        "pipeline_contract": pipeline_contract,
        "source_contract": contract.to_dict(),
        "conversion": result,
        "donor": str(donor) if donor is not None else None,
    }
