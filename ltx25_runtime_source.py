"""Verification of the exact Suite-owned LTX 2.5 source snapshot."""
import hashlib
import json
from pathlib import Path

COMMIT = "b2b813df18a58dcd11c7d38df399cb92cdc7f395"
MANIFEST_SHA256 = "a6aec2b9187b0ac39d4fce11bfe0b5b38816ddc4ba0fd9629caa4ffa2c2dedcc"
ROOT = Path(__file__).resolve().parent / "_vendor" / "ltx25_mlx"


def verify_source(root=ROOT, commit=COMMIT):
    root = Path(root)
    raw = (root / "MANIFEST.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise RuntimeError("LTX-2.5 Suite source manifest changed.")
    manifest = json.loads(raw)
    if manifest["commit"] != commit:
        raise RuntimeError("LTX-2.5 Suite source revision mismatch.")
    files = manifest["files"]
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*")
              if p.is_file() and p.name != "MANIFEST.json" and "__pycache__" not in p.parts}
    if actual != set(files):
        raise RuntimeError("LTX-2.5 Suite source inventory changed.")
    for name, expected in files.items():
        file = root / name
        if file.is_symlink() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"LTX-2.5 Suite source changed: {name}")
    return root
