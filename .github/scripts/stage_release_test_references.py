"""Copy the pinned local test references beside a staged SDMLX checkout.

Usage: python stage_release_test_references.py REFERENCE_WORKSPACE ComfyUI/custom_nodes
These files are test inputs only. The RC ZIP does not contain them.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_references(source_root, destination_root):
    manifest = Path(__file__).with_name("release_030_test_references.json")
    references = json.loads(manifest.read_text())
    pending = []
    for name, expected in references.items():
        source = source_root / name
        destination = destination_root / name
        if digest(source) != expected:
            raise ValueError(f"Test reference differs from pinned bytes: {source}")
        if destination.exists():
            if digest(destination) != expected:
                raise ValueError(f"Different file already present: {destination}")
        else:
            pending.append((source, destination))
    for source, destination in pending:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        if digest(destination) != references[destination.relative_to(destination_root).as_posix()]:
            raise ValueError(f"Test reference copy failed verification: {destination}")
    print(f"Verified {len(references)} reference files; staged {len(pending)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    stage_references(args.source, args.destination)


if __name__ == "__main__":
    main()
