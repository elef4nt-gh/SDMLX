"""Stage verified CPU test inputs on a fresh CI runner, without model weights."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

from stage_release_test_references import stage_references


KREA_ROOT = "krea2_lab/external_refs/"
RAW = "https://raw.githubusercontent.com"
UPSTREAM = {
    KREA_ROOT + "ComfyUI-current/": f"{RAW}/comfyanonymous/ComfyUI/66655153499f89052aa72d5a869f556b25f0e9c6/",
    KREA_ROOT + "krea-2-official/": f"{RAW}/krea-ai/krea-2/0c3ce334fc0822487756e726feedd18945e6eab5/",
    KREA_ROOT + "identity-edit-20261011/": f"{RAW}/lbouaraba/comfyui-krea2edit/86f886dac23013d88996e3a2e99093ba44d322fb/",
    KREA_ROOT + "ostris-edit-20261011/": f"{RAW}/ostris/ComfyUI-Krea2-Ostris-Edit/7756566160c4a1b24bb1bd9f0ff3ced1a83d7547/",
}
TOKENIZER = "https://huggingface.co/mlx-community/gemma-3-12b-it-4bit/resolve/86cc6a8dedbc456dd0e4af01a9d09f396f77e558/tokenizer.model"
BFS = "https://cdn.comfy.org/alisson-anjos/bfsnodes/1.15.0/node.zip"
BFS_SHA256 = "2dc417d2697cbc381f3eab73bc5f5fafb8f1d3d84f0ed024e0ef068756aade24"


def download(url):
    return subprocess.check_output(["curl", "--fail", "--silent", "--show-error", "--location",
                                    "--retry", "3", "--max-time", "90", url])


def reference_bytes(name):
    local = Path(__file__).resolve().parents[1] / "test-references" / name
    if local.is_file():
        return local.read_bytes()
    if name == "ltx2_lab/external_refs/mlx-vlm-0.7.4/tokenizer.model":
        return download(TOKENIZER)
    if name == "ltx2_lab/external_refs/bfsnodes-1.15.0-registry/source/ltx_identity_overlap.py":
        archive = download(BFS)
        if hashlib.sha256(archive).hexdigest() != BFS_SHA256:
            raise ValueError("BFS 1.15.0 archive checksum mismatch")
        with ZipFile(BytesIO(archive)) as files:
            return files.read("ltx_identity_overlap.py")
    for prefix, url in UPSTREAM.items():
        if name.startswith(prefix):
            return download(url + name.removeprefix(prefix))
    raise ValueError(f"No source for test reference {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    manifest = Path(__file__).with_name("release_030_test_references.json")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for name in json.loads(manifest.read_text()):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(reference_bytes(name))
        stage_references(root, args.destination)


if __name__ == "__main__":
    main()
