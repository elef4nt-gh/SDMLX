"""One-time explicit setup of the Suite-owned isolated LTX-2.5 runtime."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import venv

import ltx25_runtime_source as source

ROOT = Path(__file__).resolve().parent
DESTINATION = ROOT / ".venv-ltx25"


def main():
    if sys.version_info[:2] != (3, 13):
        raise SystemExit("LTX-2.5 setup requires Python 3.13 (the validated M5 version).")
    source.verify_source()
    try:
        DESTINATION.mkdir(mode=0o700)
    except FileExistsError:
        raise SystemExit(f"LTX-2.5 runtime already exists; refusing to overwrite {DESTINATION}") from None
    # Never modify Comfy's Python environment. Only remove the new, owned
    # directory after an unsuccessful setup.
    try:
        # Comfy's standalone macOS Python resolves libpython relative to its
        # binary. A copied executable loses that location; use a symlink just
        # as `python -m venv` does on this platform.
        venv.create(DESTINATION, with_pip=True, symlinks=True)
        python = DESTINATION / "bin" / "python3"
        env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
        def run(*args):
            subprocess.run([str(python), "-I", *map(str, args)], check=True, env=env)
        run("-m", "pip", "install", "-r", ROOT / "ltx25-requirements.txt")
        for name in ("ltx-core-mlx", "ltx-pipelines-mlx"):
            run("-m", "pip", "install", "--no-deps", "--no-build-isolation", source.ROOT / "packages" / name)
        run("-m", "pip", "check")
        check = ("import importlib.util; "
                 f"s=importlib.util.spec_from_file_location('ltx25_worker',{str(ROOT / 'ltx25_worker.py')!r}); "
                 "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                 f"m.verify_runtime({source.COMMIT!r}); "
                 "import mlx.core, ltx_core_mlx, ltx_pipelines_mlx; print('LTX-2.5 runtime verified')")
        run("-c", check)
    except BaseException:
        shutil.rmtree(DESTINATION)
        raise
    print(f"LTX-2.5 runtime installed: {DESTINATION}")


if __name__ == "__main__":
    main()
