"""Explicit community package contract and isolated, atomic Q8 import."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time

from .ltx25_lab import COMMUNITY_PACKAGE_FORMAT as FORMAT
PROFILE = "ltx25_redgraft_reference_v1"
WORKFLOW_PROFILE = "ltx25_workflow_selected"
NATIVE_UPSCALER = "spatial_upscaler_x2_v1_0.safetensors"
SELECTION = "LTX-2.5 Redgraft reference (Lab)"
RECIPE = "comfy-dense-bf16-convrot-to-affine-q8-g64-v1"
UPSCALER = "spatial_upscaler_x2_v1_1.safetensors"
UPSCALER_SHA256 = "755f69dcb8a3f9589045925eb4a2237e9969f9c026a016393bc395e65ebd5788"
UPSCALER_CONFIG = {"_class_name": "LatentUpsampler", "in_channels": 128,
                   "mid_channels": 1024, "num_blocks_per_stage": 4, "dims": 3,
                   "spatial_upsample": True, "temporal_upsample": False,
                   "spatial_scale": 2.0, "rational_resampler": False}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def identity_key(identity):
    # Preserve established path/name-independent content reuse.
    if identity.get("source_content_digest"):
        return {k: identity[k] for k in ("source_size", "source_content_digest")}
    return {k: identity.get(k) for k in ("source_path", "source_size", "source_mtime_ns")}


def readable_destination(parent, source):
    stem = "".join(c if c.isalnum() or c in "._-" else "_" for c in Path(source).stem).strip(" .") or "ltx25"
    name = f"{stem}-mlx-q8"
    candidate = Path(parent) / f"{name}.sdmlx"
    number = 2
    while os.path.lexists(candidate):
        candidate = Path(parent) / f"{name}-{number}.sdmlx"
        number += 1
    return candidate


def inspect_package(path):
    from .ltx25_lab import read_json, SOURCE_FILES, SOURCE_REPO, SOURCE_REVISION, RUNTIME_COMMIT
    root = Path(path).resolve()
    manifest = read_json(root / "manifest.json")
    profile = manifest.get("profile")
    neutral = profile == WORKFLOW_PROFILE
    upscaler = NATIVE_UPSCALER if neutral else UPSCALER
    upscaler_hash = (manifest.get("files", {}).get(upscaler, {}).get("sha256")
                     if neutral else UPSCALER_SHA256)
    if (manifest.get("package_format") != FORMAT or profile not in {PROFILE, WORKFLOW_PROFILE}
            or manifest.get("recipe") != RECIPE or manifest.get("runtime_commit") != RUNTIME_COMMIT
            or manifest.get("companions") != {"repo_id": SOURCE_REPO, "revision": SOURCE_REVISION}
            or not upscaler_hash or manifest.get("upscaler_sha256") != upscaler_hash
            or (neutral and manifest.get("source_variant") != "unclassified")):
        raise ValueError("Invalid LTX25 community package contract.")
    required = (set(SOURCE_FILES) - {NATIVE_UPSCALER, NATIVE_UPSCALER.replace(".safetensors", "_config.json")}) | {upscaler, upscaler.replace(".safetensors", "_config.json"), "source_contract.json"}
    inventory = manifest.get("files", {})
    if set(inventory) != required:
        raise ValueError("Incomplete LTX25 community package inventory.")
    for name, spec in inventory.items():
        file = root / name
        if not file.is_file() or file.stat().st_size != spec["size"]:
            raise ValueError(f"Missing/changed LTX25 community component: {name}")
        if name in SOURCE_FILES and name not in {"README.md", "embedded_config.json", "split_model.json", "connector.safetensors", "transformer-distilled.safetensors"} and spec["size"] != SOURCE_FILES[name]:
            raise ValueError(f"Non-pinned LTX25 companion: {name}")
    config = read_json(root / "embedded_config.json")
    if config.get("model_version") != "2.5.0" or config.get("transformer", {}).get("num_layers") != 48 or config["transformer"].get("ff_bias") is not False:
        raise ValueError("Invalid LTX25 community architecture.")
    quant = read_json(root / "quantize_config.json").get("quantization", {})
    text = read_json(root / "text_encoder_config.json")
    split = read_json(root / "split_model.json")
    source = read_json(root / "source_contract.json")
    if quant.get("bits") != 8 or quant.get("group_size") != 64:
        raise ValueError("Community package requires affine MLX Q8/group64.")
    if text.get("gemma_version") != "gemma4-12b-ltx-v1" or text.get("text_config", {}).get("num_hidden_layers") != 48:
        raise ValueError("Community package requires the verified LTX Gemma4 tower.")
    if split != {"recipe": "ltx-2.5", "source": "community", "profile": profile}:
        raise ValueError("Community split/profile metadata mismatch.")
    if source.get("source_sha256") != manifest.get("source_sha256") or source.get("recipe") != RECIPE or source.get("metadata", {}).get("model_version") != "2.5.0":
        raise ValueError("Community source provenance mismatch.")
    if not neutral and read_json(root / UPSCALER.replace(".safetensors", "_config.json")) != {"config": UPSCALER_CONFIG}:
        raise ValueError("Community upscaler1.1 configuration mismatch.")
    if (root / "transformer.safetensors").exists() or (root / (UPSCALER if neutral else NATIVE_UPSCALER)).exists():
        raise ValueError("Ambiguous community transformer/upscaler.")
    return root


def resolve_source_profile(source, selection):
    """Preserve an explicit known recipe; otherwise leave execution to the graph."""
    if selection == SELECTION:  # Preserve explicit values in older workflows.
        return PROFILE
    if selection != "auto":
        raise ValueError(f"Unsupported LTX25 source profile: {selection!r}")
    from .ltx2_conversion.safetensors_io import read_header
    metadata = read_header(source).metadata
    declared = {metadata[key] for key in ("sampling_profile", "sdmlx_profile", "profile")
                if metadata.get(key)}
    if metadata.get("model_version") == "2.5.0" and declared == {PROFILE}:
        return PROFILE
    if metadata.get("model_version") != "2.5.0":
        raise ValueError("LTX25 import requires explicit model_version=2.5.0, not a guessed architecture.")
    return WORKFLOW_PROFILE


def prepare(source, sdmlx_root, selection, source_identity, check_interrupt=lambda: None, logger=print):
    """Called by the existing Universal Loader; never imports MLX in Comfy."""
    from .ltx25_lab import inspect_package as inspect_native, PACKAGE_FORMAT, read_json
    from .ltx25_source import CommunitySource
    if selection not in ("auto", SELECTION):
        raise ValueError(f"Unsupported LTX25 source profile: {selection!r}")
    root = Path(sdmlx_root).resolve()
    parent = root / "LTX-2.5"
    allowed_profiles = {PROFILE, WORKFLOW_PROFILE} if selection == "auto" else {PROFILE}
    # Prefer an existing explicitly converted Redgraft package over a newer
    # neutral duplicate. Do not change already working user-selected recipes.
    candidates = []
    for candidate in root.rglob("*.sdmlx/manifest.json"):
        if any(p.startswith(".") for p in candidate.relative_to(root).parts):
            continue
        try:
            manifest = read_json(candidate)
        except (OSError, ValueError):
            continue
        if manifest.get("package_format") == FORMAT and identity_key(manifest.get("source_identity", {})) == identity_key(source_identity) and manifest.get("profile") in allowed_profiles and manifest.get("recipe") == RECIPE:
            candidates.append((manifest.get("profile") != PROFILE, str(candidate.parent), candidate.parent))
    if candidates:
        return inspect_package(min(candidates)[2])
    # An already validated conversion is authoritative even if the original
    # checkpoint omitted recipe metadata. Only a fresh import needs resolution.
    profile = resolve_source_profile(source, selection)
    key = hashlib.sha256(json.dumps([identity_key(source_identity), profile, RECIPE], sort_keys=True).encode()).hexdigest()[:20]
    root.mkdir(parents=True, exist_ok=True)
    donors = []
    for candidate in root.rglob("*.sdmlx/manifest.json"):
        if any(p.startswith(".") for p in candidate.relative_to(root).parts):
            continue
        try:
            manifest = read_json(candidate)
        except (OSError, ValueError):
            continue
        if manifest.get("package_format") == PACKAGE_FORMAT:
            donors.append(inspect_native(candidate.parent))
    if not donors:
        raise ValueError("Install the pinned native LTX25 Lab package first (Gemma4/Conv/audio companions).")
    donor = sorted(donors)[0]
    CommunitySource(source).validate_against(donor)
    upscaler = (next((p for p in sorted(root.rglob(UPSCALER)) if not any(s.startswith(".") for s in p.relative_to(root).parts) and digest(p) == UPSCALER_SHA256), None)
                if profile == PROFILE else None)
    if profile == PROFILE and upscaler is None:
        raise ValueError("Redgraft requires the verified MLX spatial upscaler 1.1 from the installed LTX23 pack.")
    from .ltx25_lab import runtime_python
    python = runtime_python()
    if not python.is_file():
        raise ValueError(f"Missing isolated LTX25 runtime: {python}")
    # Conservative copy fallback + final tensors + one largest decoded matrix.
    if shutil.disk_usage(root).free < 55 * 1024**3:
        raise ValueError("LTX25 import needs 55 GiB free before starting (clone/copy fallback included).")
    parent.mkdir(parents=True, exist_ok=True)
    import fcntl
    # Serialize publication across different checkpoints with the same name.
    # Content hashes remain internal identities, not user-facing filenames.
    with (parent / ".community-packages.lock").open("a") as lock:
        while True:
            check_interrupt()
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(.2)
        for candidate in root.rglob("*.sdmlx/manifest.json"):
            if any(p.startswith(".") for p in candidate.relative_to(root).parts):
                continue
            try:
                manifest = read_json(candidate)
            except (OSError, ValueError):
                continue
            if manifest.get("package_format") == FORMAT and identity_key(manifest.get("source_identity", {})) == identity_key(source_identity) and manifest.get("profile") == profile and manifest.get("recipe") == RECIPE:
                return inspect_package(candidate.parent)
        destination = readable_destination(parent, source)
        # This is an explicit model change: release only the owned Lab worker.
        from .ltx25_lab import _WORKER
        _WORKER.stop()
        import comfy.model_management as mm
        mm.unload_all_models()
        mm.soft_empty_cache()
        with tempfile.TemporaryDirectory(prefix=".ltx25-import-", dir=destination.parent) as temp:
            job = Path(temp)
            request = dict(source=str(Path(source).resolve()), donor=str(donor), upscaler=str(upscaler), output=str(job / "payload"), source_identity=source_identity)
            if profile == WORKFLOW_PROFILE:
                request["profile"] = profile
            request_file = job / "request.json"
            request_file.write_text(json.dumps(request))
            env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
            env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
            log_path = destination.parent / f".{key}-conversion.log"
            with log_path.open("w") as log:
                proc = subprocess.Popen([str(python), "-I", str(Path(__file__).with_name("ltx25_convert_worker.py")), str(request_file)], env=env, stdout=log, stderr=subprocess.STDOUT)
                try:
                    logger(f"LTX25: isolated Q8 conversion; progress: {log_path}")
                    while proc.poll() is None:
                        check_interrupt()
                        time.sleep(.2)
                    if proc.returncode:
                        raise RuntimeError(f"LTX25 conversion failed; see {log_path}")
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
            payload = inspect_package(job / "payload")
            payload.rename(destination)
    return destination
