"""Package an already downloaded pinned LTX2.5 bundle. No network or MLX.

Reuses the existing Suite admission contract and independent clone/copy helper.
Original files are never moved or edited. Nothing executes a model workflow.
"""
import argparse
import hashlib
import importlib.util
import sys
import types
import json
import os
from pathlib import Path
import shutil
import tempfile

SUITE = Path(__file__).resolve().parents[1]


def module(name, filename):
    namespace = "_sdmlx_packager"
    if namespace not in sys.modules:
        parent = types.ModuleType(namespace)
        parent.__path__ = [str(SUITE)]
        sys.modules[namespace] = parent
    spec = importlib.util.spec_from_file_location(f"{namespace}.{name}", SUITE / filename)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def verify_hash(path, expected):
    if path.stat().st_size != expected["size"]:
        raise ValueError(f"Pinned size mismatch: {path.name}")
    if expected.get("sha256"):
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        wanted = expected["sha256"]
    else:
        digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
        actual, wanted = digest.hexdigest(), expected["git_blob_sha1"]
    if actual != wanted:
        raise ValueError(f"Pinned hash mismatch: {path.name}")


def package(source, destination):
    contract = module("ltx25_contract", "ltx25_lab.py")
    files = module("package_files", "package_files.py")
    inventory = json.loads((SUITE / "resources/ltx25_manual_inventory.json").read_text())
    if (inventory["repo_id"], inventory["revision"]) != (contract.SOURCE_REPO, contract.SOURCE_REVISION):
        raise ValueError("Manual inventory does not match the Suite reference")
    source, destination = Path(source).resolve(strict=True), Path(destination).expanduser().absolute()
    if destination.suffix != ".sdmlx":
        raise ValueError("Destination must end in .sdmlx")
    if os.path.lexists(destination):
        raise FileExistsError(f"Destination already exists; left untouched: {destination}")
    if source == destination or source in destination.parents:
        raise ValueError("Destination must be outside the original download")
    contract.inspect_payload(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        # Verify copied bytes, not just a source that might change during copying.
        hashes = {}
        for name in sorted(contract.SOURCE_FILES):
            target = stage / name
            print(f"Copy/verify {name}", flush=True)
            files.clone_or_copy(source / name, target, reserve_bytes=2 * 1024**3)
            verify_hash(target, inventory["files"][name])
            if inventory["files"][name].get("sha256"):
                hashes[name] = inventory["files"][name]["sha256"]
        manifest = {
            "package_format": contract.PACKAGE_FORMAT, "model_family": "ltx2",
            "model_version": "2.5", "variant": "distilled", "video_decoder": "conv",
            "status": "release_candidate_validation_pending",
            "runtime_commit": contract.RUNTIME_COMMIT,
            "source": {"repo_id": contract.SOURCE_REPO, "revision": contract.SOURCE_REVISION},
            "source_sha256": hashes, "files": contract.SOURCE_FILES,
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        contract.inspect_package(stage)
        if os.path.lexists(destination):
            raise FileExistsError(destination)
        os.rename(stage, destination)
        return destination
    finally:
        if stage.exists():
            shutil.rmtree(stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(f"Prepared: {package(args.source, args.destination)}")
