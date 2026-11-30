from __future__ import annotations

import contextlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable

from .ltx2_contract import MODEL_FAMILY, RUNTIME_VERSION


TEXT_ENCODER_PACKAGE_FORMAT = "sdmlx-text-encoder-v1"
LTX2_GEMMA_REPO_ID = "mlx-community/gemma-3-12b-it-4bit"
LTX2_GEMMA_REVISION = "86cc6a8dedbc456dd0e4af01a9d09f396f77e558"
LTX2_GEMMA_PACKAGE_NAME = "gemma-3-12b-it-4bit.sdmlx"
LTX2_GEMMA_PACKAGE_SUBDIR = Path("text_encoders")
LTX2_GEMMA_DISPLAY_NAME = (
    f"sdmlx/{LTX2_GEMMA_PACKAGE_SUBDIR.as_posix()}/{LTX2_GEMMA_PACKAGE_NAME}"
)
GEMMA_TERMS_URL = "https://ai.google.dev/gemma/terms"

LTX2_GEMMA_SOURCE_FILES = {
    "README.md": 945,
    "added_tokens.json": 35,
    "chat_template.json": 1615,
    "config.json": 1141,
    "generation_config.json": 192,
    "model-00001-of-00002.safetensors": 5_367_455_313,
    "model-00002-of-00002.safetensors": 2_661_219_935,
    "model.safetensors.index.json": 108_605,
    "preprocessor_config.json": 570,
    "processor_config.json": 70,
    "special_tokens_map.json": 662,
    "tokenizer.json": 33_384_568,
    "tokenizer.model": 4_689_074,
    "tokenizer_config.json": 1_157_007,
}

LTX2_GEMMA_REQUIRED_RUNTIME_FILES = frozenset(
    {
        "config.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
    }
)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"SDMLX LTX-2 text encoder is missing {path.name}: {path.parent}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"SDMLX LTX-2 text encoder has an unreadable {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"SDMLX LTX-2 text encoder {path.name} must contain a JSON object.")
    return value


def _validate_gemma_structure(root: Path) -> dict[str, Any]:
    if not root.is_dir():
        raise ValueError(f"SDMLX LTX-2 Gemma package does not exist: {root}")

    missing = sorted(name for name in LTX2_GEMMA_REQUIRED_RUNTIME_FILES if not (root / name).is_file())
    if missing:
        raise ValueError(
            "SDMLX LTX-2 Gemma package is incomplete; missing: " + ", ".join(missing)
        )

    config = _read_json(root / "config.json")
    architectures = {str(value) for value in config.get("architectures") or ()}
    quantization = config.get("quantization") or {}
    text_config = config.get("text_config") or {}
    if str(config.get("model_type") or "").lower() != "gemma3":
        raise ValueError("SDMLX LTX-2 requires a Gemma 3 text encoder package.")
    if "Gemma3ForConditionalGeneration" not in architectures:
        raise ValueError("SDMLX LTX-2 Gemma package has an incompatible architecture.")
    if int(quantization.get("bits") or 0) != 4 or int(quantization.get("group_size") or 0) != 64:
        raise ValueError("SDMLX LTX-2 requires the validated MLX 4-bit/group-64 Gemma contract.")
    if int(text_config.get("num_hidden_layers") or 0) != 48:
        raise ValueError("SDMLX LTX-2 Gemma package must expose 48 text hidden layers.")
    if int(text_config.get("hidden_size") or 0) != 3840:
        raise ValueError("SDMLX LTX-2 Gemma package must use the 3840-channel text contract.")

    index = _read_json(root / "model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("SDMLX LTX-2 Gemma package has no Safetensors weight map.")

    # mlx-lm loads model*.safetensors directly. The pinned upstream MLX snapshot
    # retains a stale five-shard index from the dense donor, so that index is
    # provenance metadata rather than runtime shard authority.
    expected_shards = {
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    }
    actual_shards = {
        path.name
        for path in root.glob("model-*.safetensors")
        if path.is_file() and not path.name.startswith("._")
    }
    if actual_shards != expected_shards:
        raise ValueError(
            "SDMLX LTX-2 Gemma package has an unexpected shard contract: "
            + ", ".join(sorted(actual_shards))
        )
    for shard in expected_shards:
        if (root / shard).stat().st_size <= 0:
            raise ValueError(f"SDMLX LTX-2 Gemma package contains an empty weight shard: {shard}")

    return {
        "architecture": "gemma3",
        "model_variant": "gemma-3-12b-it",
        "quantization": {"scheme": "mlx_affine", "bits": 4, "group_size": 64},
        "hidden_layers": 48,
        "hidden_size": 3840,
        "weight_loader": "mlx_lm_model_glob",
        "weight_shards": sorted(expected_shards),
        "upstream_index_authority": "provenance_only",
    }


def _validate_pinned_payload(root: Path) -> None:
    _validate_gemma_structure(root)
    mismatches = []
    for name, expected_size in LTX2_GEMMA_SOURCE_FILES.items():
        path = root / name
        actual_size = path.stat().st_size if path.is_file() else None
        if actual_size != expected_size:
            mismatches.append(f"{name}={actual_size!r}, expected {expected_size}")
    if mismatches:
        raise ValueError(
            "SDMLX LTX-2 Gemma download does not match the pinned source payload: "
            + "; ".join(mismatches[:4])
        )


def _package_manifest(root: Path) -> dict[str, Any]:
    structure = _validate_gemma_structure(root)
    files = {
        name: {"bytes": (root / name).stat().st_size}
        for name in sorted(LTX2_GEMMA_SOURCE_FILES)
        if (root / name).is_file()
    }
    return {
        "package_format": TEXT_ENCODER_PACKAGE_FORMAT,
        "asset_type": "text_encoder",
        "text_encoder_architecture": structure["architecture"],
        "text_encoder_variant": structure["model_variant"],
        "backend": "mlx",
        "quantization": structure["quantization"],
        "weights": {
            "loader": structure["weight_loader"],
            "shards": structure["weight_shards"],
            "upstream_index_authority": structure["upstream_index_authority"],
        },
        "compatible_model_families": [MODEL_FAMILY],
        "runtime_root": ".",
        "source": {
            "repo_id": LTX2_GEMMA_REPO_ID,
            "revision": LTX2_GEMMA_REVISION,
        },
        "license": {
            "id": "gemma",
            "terms": GEMMA_TERMS_URL,
        },
        "files": files,
    }


def _write_package_metadata(root: Path) -> None:
    notice = "Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms\n"
    (root / "NOTICE").write_text(notice, encoding="utf-8")
    manifest_path = root / "manifest.json"
    temporary = root / ".manifest.json.tmp"
    temporary.write_text(
        json.dumps(_package_manifest(root), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, manifest_path)


def inspect_ltx2_gemma_text_encoder(package_path: str | Path) -> dict[str, Any]:
    root = Path(package_path).expanduser().resolve()
    _validate_pinned_payload(root)
    structure = _validate_gemma_structure(root)
    manifest = _read_json(root / "manifest.json")
    if str(manifest.get("package_format") or "") != TEXT_ENCODER_PACKAGE_FORMAT:
        raise ValueError("SDMLX LTX-2 Gemma package has an unsupported package format.")
    if str(manifest.get("asset_type") or "") != "text_encoder":
        raise ValueError("SDMLX LTX-2 Gemma package is not a text-encoder asset.")
    if str(manifest.get("text_encoder_architecture") or "") != structure["architecture"]:
        raise ValueError("SDMLX LTX-2 Gemma package manifest disagrees with config.json.")
    if str(manifest.get("text_encoder_variant") or "") != structure["model_variant"]:
        raise ValueError("SDMLX LTX-2 Gemma package manifest has the wrong model variant.")
    if MODEL_FAMILY not in set(manifest.get("compatible_model_families") or ()):
        raise ValueError("SDMLX LTX-2 Gemma package does not declare LTX-2 compatibility.")
    weights = manifest.get("weights") or {}
    if (
        weights.get("loader") != structure["weight_loader"]
        or list(weights.get("shards") or ()) != structure["weight_shards"]
        or weights.get("upstream_index_authority") != structure["upstream_index_authority"]
    ):
        raise ValueError("SDMLX LTX-2 Gemma package manifest has an invalid weight-loading contract.")
    source = manifest.get("source") or {}
    if source.get("repo_id") != LTX2_GEMMA_REPO_ID or source.get("revision") != LTX2_GEMMA_REVISION:
        raise ValueError("SDMLX LTX-2 Gemma package does not match the validated pinned source.")
    if not (root / "NOTICE").is_file():
        raise ValueError("SDMLX LTX-2 Gemma package is missing its Gemma NOTICE file.")
    return {
        **structure,
        "package_path": str(root),
        "package_format": TEXT_ENCODER_PACKAGE_FORMAT,
        "source_repo_id": LTX2_GEMMA_REPO_ID,
        "source_revision": LTX2_GEMMA_REVISION,
    }


def _iter_text_encoder_packages(sdmlx_root: Path):
    if not sdmlx_root.is_dir():
        return
    skip_dirs = {"cache", "AccelerationPatches", "SpeedPatches"}
    for dirpath, dirnames, _filenames in os.walk(sdmlx_root):
        dirnames[:] = sorted(
            name for name in dirnames if not name.startswith(".") and name not in skip_dirs
        )
        for dirname in list(dirnames):
            if not dirname.endswith(".sdmlx"):
                continue
            package = Path(dirpath) / dirname
            dirnames.remove(dirname)
            try:
                inspect_ltx2_gemma_text_encoder(package)
            except (OSError, ValueError):
                continue
            yield package


def find_ltx2_gemma_text_encoder(sdmlx_root: str | Path) -> Path | None:
    root = Path(sdmlx_root).expanduser().resolve()
    canonical = root / LTX2_GEMMA_PACKAGE_SUBDIR / LTX2_GEMMA_PACKAGE_NAME
    if canonical.is_dir():
        inspect_ltx2_gemma_text_encoder(canonical)
        return canonical
    return next(_iter_text_encoder_packages(root), None)


def ltx2_text_encoder_display_options(sdmlx_root: str | Path) -> dict[str, str | None]:
    root = Path(sdmlx_root).expanduser().resolve()
    options: dict[str, str | None] = {LTX2_GEMMA_DISPLAY_NAME: None}
    for package in _iter_text_encoder_packages(root):
        relative = package.relative_to(root).as_posix()
        options[f"sdmlx/{relative}"] = str(package)
    from .ltx25_lab import encoder_options
    options.update(encoder_options(root))
    return options


@contextlib.contextmanager
def _download_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("a+b") as handle:
            try:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            except (ImportError, OSError):
                pass
            yield
    finally:
        try:
            path.unlink()
        except OSError:
            pass


def _snapshot_download(**kwargs):
    from huggingface_hub import snapshot_download

    return snapshot_download(**kwargs)


def _download_error(exc: Exception, partial: Path) -> RuntimeError:
    class_name = type(exc).__name__
    if class_name in {"GatedRepoError", "RepositoryNotFoundError"}:
        return RuntimeError(
            "SDMLX LTX-2 could not access the Gemma text encoder on Hugging Face. "
            "Check internet access and Hugging Face authentication, then run the workflow again."
        )
    return RuntimeError(
        "SDMLX LTX-2 Gemma text-encoder download failed. "
        f"The resumable partial package remains at {partial}: {exc}"
    )


def ensure_ltx2_gemma_text_encoder(
    sdmlx_root: str | Path,
    *,
    downloader: Callable[..., Any] | None = None,
) -> Path:
    """Package a manual local download without moving or downloading weights.

    ``downloader`` remains an accepted legacy keyword but is never called.
    """
    root = Path(sdmlx_root).expanduser().resolve()
    existing = find_ltx2_gemma_text_encoder(root)
    if existing is not None:
        return existing

    parent = root / LTX2_GEMMA_PACKAGE_SUBDIR
    destination = parent / LTX2_GEMMA_PACKAGE_NAME
    lock = parent / f".{LTX2_GEMMA_PACKAGE_NAME}.download.lock"

    source_name = LTX2_GEMMA_PACKAGE_NAME.removesuffix(".sdmlx")
    candidates = [parent / source_name, root / "sources" / source_name,
                  root.parent / "text_encoders" / source_name]
    try:
        import folder_paths
        candidates.extend(Path(p) / source_name
                          for p in folder_paths.get_folder_paths("text_encoders"))
    except ImportError:
        pass
    source = next((p for p in dict.fromkeys(candidates) if p.is_dir()), None)
    if source is None:
        raise FileNotFoundError(
            "LTX-2.3: local Gemma 3 12B 4-bit text encoder is missing. "
            f"Download https://huggingface.co/{LTX2_GEMMA_REPO_ID}/tree/{LTX2_GEMMA_REVISION} "
            f"manually into {root.parent / 'text_encoders' / source_name}. "
            "Keep all configuration/tokenizer files and both model shards. "
            "The loader creates an independent .sdmlx package on first use; "
            "the source remains untouched. No model weights were downloaded."
        )
    _validate_pinned_payload(source)

    with _download_lock(lock):
        existing = find_ltx2_gemma_text_encoder(root)
        if existing is not None:
            return existing
        parent.mkdir(parents=True, exist_ok=True)
        partial = Path(tempfile.mkdtemp(prefix=f".{LTX2_GEMMA_PACKAGE_NAME}.", dir=parent))
        try:
            from .package_files import clone_or_copy
            for name in sorted(LTX2_GEMMA_SOURCE_FILES):
                clone_or_copy(source / name, partial / name)
            _validate_pinned_payload(partial)
            shutil.rmtree(partial / ".cache", ignore_errors=True)
            _write_package_metadata(partial)
            inspect_ltx2_gemma_text_encoder(partial)
            if destination.exists():
                raise RuntimeError(f"SDMLX LTX-2 Gemma package destination already exists: {destination}")
            os.replace(partial, destination)
        except Exception:
            shutil.rmtree(partial, ignore_errors=True)
            raise
        print(f"SDMLX LTX-2: Gemma text-encoder container ready: {destination.name}")
        return destination


def adopt_existing_ltx2_gemma_text_encoder(
    source_path: str | Path,
    sdmlx_root: str | Path,
) -> Path:
    source = Path(source_path).expanduser().resolve()
    root = Path(sdmlx_root).expanduser().resolve()
    existing = find_ltx2_gemma_text_encoder(root)
    if existing is not None:
        return existing
    _validate_pinned_payload(source)

    parent = root / LTX2_GEMMA_PACKAGE_SUBDIR
    destination = parent / LTX2_GEMMA_PACKAGE_NAME
    partial = parent / f".{LTX2_GEMMA_PACKAGE_NAME}.adopting"
    parent.mkdir(parents=True, exist_ok=True)
    if source.stat().st_dev != parent.stat().st_dev:
        raise ValueError(
            "SDMLX LTX-2 cannot adopt the existing Gemma directory without copying it because "
            "the source and models/SDMLX are on different filesystems."
        )
    if destination.exists() or partial.exists():
        raise FileExistsError(f"SDMLX LTX-2 Gemma package destination is occupied: {destination}")

    os.replace(source, partial)
    try:
        shutil.rmtree(partial / ".cache", ignore_errors=True)
        _write_package_metadata(partial)
        inspect_ltx2_gemma_text_encoder(partial)
        os.replace(partial, destination)
    except Exception:
        if partial.exists() and not source.exists():
            os.replace(partial, source)
        raise
    return destination


def ltx2_clip_from_text_encoder(package_path: str | Path) -> dict[str, Any]:
    from .ltx25_lab import is_package, read_json, clip_handle
    if (Path(package_path) / "manifest.json").is_file() and is_package(read_json(Path(package_path) / "manifest.json")):
        return clip_handle(package_path)
    contract = inspect_ltx2_gemma_text_encoder(package_path)
    return {
        "model_family": MODEL_FAMILY,
        "backend": "ltx-2-mlx",
        "runtime_version": RUNTIME_VERSION,
        "type": MODEL_FAMILY,
        "gemma_model_id": contract["package_path"],
        "cache_key": (
            MODEL_FAMILY,
            contract["source_repo_id"],
            contract["source_revision"],
        ),
        "text_encoder_contract": contract,
    }


def ltx2_conditioning_from_text(text: str, clip: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(clip, dict) or clip.get("model_family") != MODEL_FAMILY:
        raise ValueError("SDMLX LTX-2 CLIP Text Encode requires an LTX-2 Gemma handle.")
    if clip.get("model_version") == "2.5":
        from .ltx25_lab import clip_handle
        clip_handle(str(clip.get("gemma_model_id") or ""))
    else:
        inspect_ltx2_gemma_text_encoder(str(clip.get("gemma_model_id") or ""))
    return {
        "model_family": MODEL_FAMILY,
        "type": MODEL_FAMILY,
        "text": str(text),
        "clip": clip,
    }
