from __future__ import annotations

import sys
from pathlib import Path


RUNTIME_VERSION = "0.14.19"
_DISTRIBUTIONS = ("ltx-core-mlx", "ltx-pipelines-mlx")


def _vendored_runtime_root() -> Path:
    return Path(__file__).resolve().parent / "_vendor" / "ltx2_mlx"


def activate_vendored_ltx2_runtime() -> str:
    root = _vendored_runtime_root()
    required = (root / "ltx_core_mlx" / "__init__.py", root / "ltx_pipelines_mlx" / "__init__.py")
    if not all(path.is_file() for path in required):
        raise RuntimeError("SDMLX is missing its pinned LTX-2 MLX runtime sources.")
    root_text = str(root)
    if root_text in sys.path:
        sys.path.remove(root_text)
    sys.path.insert(0, root_text)
    return root_text


def validate_ltx2_runtime(version_getter=None) -> str:
    # The product path is bound to the source shipped with SDMLX. An unrelated
    # editable/global LTX install must not silently change sampler behavior.
    if version_getter is None:
        activate_vendored_ltx2_runtime()
        return "vendored"

    # Kept as an injectable compatibility check for contract tests and tools
    # that deliberately inspect an external runtime installation.
    if version_getter is not None:
        for distribution in _DISTRIBUTIONS:
            try:
                actual = version_getter(distribution)
            except Exception as exc:
                raise RuntimeError(f"LTX-2 runtime package is missing: {distribution}") from exc
            if actual != RUNTIME_VERSION:
                raise RuntimeError(
                    f"LTX-2 requires {distribution} {RUNTIME_VERSION}; found {actual}."
                )
        return "external"
