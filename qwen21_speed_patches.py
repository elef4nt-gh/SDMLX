"""Pinned Qwen21 students for the existing Speed Patch selector (no fusion)."""
from pathlib import Path
import fcntl
import hashlib
import json
import math
import os
import shutil
import tempfile


ASSETS = {
    "pruna-v0.2-6step": {
        "repo": "PrunaAI/P-Q-Image-2.1",
        "revision": "49b37ab52d3b01b1cd15910dc8a97e72ea0c3e28",
        "file": "p_q_image_2.1_6_steps_v0.2.safetensors",
        "bytes": 688027008,
        "sha256": "d10a0ab365df3829d460be9196f6a8a7d0e8f5498f5a3f25d924b8f9ee8c94bb",
        "sample_sigmas": [1., .925, .85, .625, .375, .125],
    },
    "pruna-v0.2-6step-upsampled": {
        "repo": "PrunaAI/P-Q-Image-2.1",
        "revision": "49b37ab52d3b01b1cd15910dc8a97e72ea0c3e28",
        "file": "p_q_image_2.1_6_steps_upsampled_v0.2.safetensors",
        "bytes": 688027008,
        "sha256": "3c86e69c1242625923d1454ba01ea6cef900f80ee891c5fa245173ed4abac9c2",
        "sample_sigmas": [1., .925, .85, .625, .375, .125],
    },
    "qwen-turbo-r128": {
        # Pinned r128 extraction of the official Turbo model. Its verified
        # distribution is recorded separately from the package manifest.
        "local_only": True,
        "source_model": "Qwen/Qwen-Image-2.1-Turbo",
        "extraction": "randomized_svd_topk",
        "file": "qwen21-turbo-r128-comfy.safetensors",
        "bytes": 671148024,
        "sha256": "e01f397ee02920eb502b3347935bb3f766ccaf31d2e06a5c9dc79af3fb950ece",
        "sample_sigmas": [1., .978453, .95418, .926626, .89508, .845148, .704534, .414568],
    },
}
PROFILES = {
    "Qwen Image 2.1 / Qwen Turbo r128 / 8-step": ("qwen-turbo-r128", "custom_fixed", 8),
    "Qwen Image 2.1 / Pruna v0.2 / 6-step": ("pruna-v0.2-6step", "custom_dynamic", 6),
    "Qwen Image 2.1 / Pruna v0.2 upsampled / 6-step": ("pruna-v0.2-6step-upsampled", "custom_dynamic", 6),
}
FORMAT = "sdmlx-qwen21-speed-patch-v1"


DISTRIBUTION_FILE = Path(__file__).parent / "resources/qwen21_speed_distribution.json"


def distribution_source(asset):
    """Verified published location, independent of legacy package manifests."""
    if not DISTRIBUTION_FILE.is_file():
        return None
    data = json.loads(DISTRIBUTION_FILE.read_text())
    entry = data.get("assets", {}).get(asset)
    if entry is None:
        return None
    revision = data.get("revision", "")
    spec = ASSETS[asset]
    if (data.get("repo_id") != "elef4nt/sdmlx-acceleration-patches"
            or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision)
            or entry.get("path") != f"Qwen-Image-2.1-{asset}.sdmlxpatch/patch.safetensors"
            or entry.get("bytes") != spec["bytes"] or entry.get("sha256") != spec["sha256"]):
        raise ValueError("Qwen21 published distribution differs from the pinned asset")
    return {"repo_id": data["repo_id"], "revision": revision, "filename": entry["path"]}


def is_selection(selection):
    return isinstance(selection, str) and selection in PROFILES


def validate_selection(selection, steps, cfg, negative, strength, references=0):
    if selection in (None, "None", ""):
        return None
    if not is_selection(selection):
        raise ValueError("Qwen21: select a Qwen Image 2.1 Speed Patch, not an older-family patch")
    asset, schedule, required_steps = PROFILES[selection]
    if steps != required_steps or float(cfg) != 1. or str(negative).strip() or \
            not math.isfinite(float(strength)) or float(strength) != 1.:
        raise ValueError(f"{selection}: requires steps={required_steps}, CFG=1, "
                         "an empty negative prompt and patch_strength=1")
    if references > 3:
        raise ValueError("Qwen21 Speed Patch supports at most three reference images")
    return asset, schedule


def _verify(path, spec, interrupt=lambda: None, owned=False):
    path = Path(path)
    if not path.is_file() or path.stat().st_size != spec["bytes"]:
        raise ValueError(f"Qwen21 Speed Patch is missing or truncated: {path}")
    if owned and (path.is_symlink() or path.stat().st_nlink != 1):
        raise ValueError(f"Qwen21 Speed Patch must own its weights: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            interrupt()
            digest.update(chunk)
    if digest.hexdigest() != spec["sha256"]:
        raise ValueError(f"Qwen21 Speed Patch content differs from the pinned version: {path}")


def _local_source(filename, spec=None, interrupt=lambda: None):
    import folder_paths
    # Registered roots include the original local Lab directory and shared
    # libraries. Comfy's discovery handles subfolders and user directory links.
    for name in folder_paths.get_filename_list("loras"):
        if Path(name).name == filename:
            path = folder_paths.get_full_path("loras", name)
            if path:
                if spec is not None:
                    # Generic HF filenames can belong to unrelated adapters.
                    # Only matching content identifies a canonical candidate.
                    try:
                        _verify(path, spec, interrupt)
                    except ValueError:
                        continue
                return Path(path)
    return None


def ensure_asset(asset, root=None, interrupt=lambda: None):
    """Atomic self-contained package; no original source needed on reuse."""
    spec = ASSETS[asset]
    if root is None:
        from .nodes import speed_patch_dir
        root = speed_patch_dir()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    package = root / f"Qwen-Image-2.1-{asset}.sdmlxpatch"
    expected = {"format": FORMAT, "base_model_family": "qwen21", "asset": asset,
                **spec, "runtime_file": "patch.safetensors"}
    if not spec.get("local_only") and "license_url" not in spec:
        expected["license_url"] = f"https://huggingface.co/{spec['repo']}/blob/{spec['revision']}/LICENSE"
    with (root / f".qwen21-{asset}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        interrupt()
        if package.exists():
            if package.is_symlink() or json.loads((package / "manifest.json").read_text()) != expected:
                raise ValueError(f"Qwen21 Speed Patch package metadata differs: {package}")
            _verify(package / "patch.safetensors", spec, interrupt, owned=True)
            return package / "patch.safetensors"
        # Prefer a model-specific downloaded name over generic HF filenames.
        # Every candidate still has to match the pinned size and hash below.
        source = None
        for filename in (*spec.get("local_filenames", ()), spec["file"]):
            if spec.get("local_filenames") and filename == spec["file"]:
                source = _local_source(filename, spec, interrupt)
            else:
                source = _local_source(filename)
            if source is not None:
                break
        published = distribution_source(asset)
        if source is None and spec.get("local_only") and published is None:
            raise ValueError(f"Qwen21 Speed Patch requires the installed LoRA {spec['file']} "
                             "in a registered Comfy models/loras folder. "
                             "No verified automatic download is available for this exact extraction.")
        from .package_files import clone_or_copy, require_space
        reserve = 512 * 1024**2
        require_space(root, spec["bytes"] * 2 if source is None else 0, reserve)
        stage = Path(tempfile.mkdtemp(prefix=f".qwen21-{asset}-", dir=root))
        try:
            if source is None:
                from huggingface_hub import hf_hub_download
                print(f"SDMLX Qwen21: downloading {spec['file']} (one-time)", flush=True)
                if published is not None:
                    download = stage / ".download"
                    source = Path(hf_hub_download(**published, local_dir=download))
                    source.rename(stage / "patch.safetensors")
                    folder = str(Path(published["filename"]).parent)
                    for name in ("LICENSE", "NOTICE"):
                        sidecar = Path(hf_hub_download(repo_id=published["repo_id"], revision=published["revision"],
                                                      filename=f"{folder}/{name}", local_dir=download))
                        sidecar.rename(stage / name)
                    shutil.rmtree(download)
                else:
                    source = Path(hf_hub_download(repo_id=spec["repo"], revision=spec["revision"],
                                                 filename=spec["file"], local_dir=stage))
                    source.rename(stage / "patch.safetensors")
            else:
                _verify(source, spec, interrupt)
                clone_or_copy(source, stage / "patch.safetensors", reserve_bytes=reserve)
            _verify(stage / "patch.safetensors", spec, interrupt, owned=True)
            (stage / "manifest.json").write_text(json.dumps(expected, indent=2) + "\n")
            interrupt()
            os.rename(stage, package)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    return package / "patch.safetensors"


def runtime_options(selection, steps, cfg, negative, strength, model, references=0,
                    interrupt=lambda: None):
    profile = validate_selection(selection, steps, cfg, negative, strength, references)
    if profile is None:
        return {}
    asset, schedule = profile
    digest = ASSETS[asset]["sha256"]
    if any(entry.get("sha256") == digest for entry in model.get("loras", ())):
        raise ValueError("The same Turbo LoRA is selected in both Speed Patch and normal LoRA stack")
    path = ensure_asset(asset, interrupt=interrupt)
    options = {"turbo_lora_path": str(path), "lora_schedule": schedule,
               "lora_strength": 1., "expected_turbo_sha256": digest}
    if schedule in ("custom_fixed", "custom_dynamic"):
        options["lora_sigmas"] = ",".join(str(value) for value in ASSETS[asset]["sample_sigmas"])
    return options
