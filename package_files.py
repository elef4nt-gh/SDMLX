"""Independent package files: APFS CoW when possible, checked copy otherwise.

Logical file sizes are not physical allocation. Never use hardlinks or symlinks
as a substitute for an independent package-owned payload.
"""
from pathlib import Path
import os
import shutil
import sys
import tempfile
import ctypes


def _clone_file(source, destination):
    # cp -c can silently copy on ENOTSUP/EXDEV. Only clonefile's success
    # proves CoW and allows us to waive a full-payload free-space requirement.
    clone = ctypes.CDLL(None, use_errno=True).clonefile
    clone.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
    clone.restype = ctypes.c_int
    if clone(os.fsencode(source), os.fsencode(destination), 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(source))


def require_space(directory, payload_bytes=0, reserve_bytes=0):
    if shutil.disk_usage(directory).free < payload_bytes + reserve_bytes:
        raise RuntimeError(
            f"SDMLX: insufficient free space at {directory}; actual copy needs "
            f"{payload_bytes} bytes plus {reserve_bytes} bytes reserve")


def clone_or_copy(source, destination, *, reserve_bytes=0, overwrite=False):
    source, destination = Path(source).resolve(strict=True), Path(destination)
    if not source.is_file():
        raise ValueError(f"Not a regular package source: {source}")
    if destination.resolve() == source:
        raise ValueError("Package source and destination must differ")
    if os.path.lexists(destination) and not overwrite:
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    require_space(destination.parent, reserve_bytes=reserve_bytes)
    before = source.stat()
    # All partial work belongs to this temporary directory. An existing target
    # survives copy/validation failure, including ENOSPC.
    with tempfile.TemporaryDirectory(prefix=".sdmlx-copy-", dir=destination.parent) as temp:
        payload = Path(temp) / "payload"
        cloned = False
        donor = None
        reused = False
        reason = "non-APFS platform"
        if sys.platform == "darwin":
            reason = "different volume"
            if before.st_dev == payload.parent.stat().st_dev:
                reason = "clone unavailable"
                try:
                    _clone_file(source, payload)
                    cloned = True
                except (OSError, AttributeError) as error:
                    reason = f"clone unavailable: {error}"
            if not cloned:
                from .package_reuse import find_identical_file
                donor = find_identical_file(source, destination)
                if donor is not None:
                    if os.path.lexists(payload):
                        payload.unlink()
                    try:
                        _clone_file(donor[0], payload)
                        shutil.copystat(source, payload)
                        cloned = reused = True
                    except (OSError, AttributeError) as error:
                        reason = f"verified local clone unavailable: {error}"
        if not cloned:
            if os.path.lexists(payload):
                payload.unlink()
            require_space(destination.parent, before.st_size, reserve_bytes)
            shutil.copy2(source, payload)
        after, copied = source.stat(), payload.stat()
        identity = lambda st: (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if (identity(before) != identity(after) or copied.st_size != before.st_size
                or (copied.st_dev, copied.st_ino) == (after.st_dev, after.st_ino)
                or payload.is_symlink() or copied.st_nlink != 1):
            raise ValueError(f"Source changed or package copy is not independent: {source}")
        if reused:
            from .package_reuse import file_identity
            if file_identity(donor[0]) != donor[1]:
                raise ValueError(f'Identical package donor changed: {donor[0]}')
        require_space(destination.parent, reserve_bytes=reserve_bytes)
        if os.path.lexists(destination) and not overwrite:
            raise FileExistsError(destination)
        os.replace(payload, destination)
    mode = "apfs_clone" if cloned else "copy"
    detail = "; verified identical destination-volume file" if reused else ("" if cloned else f"; {reason}")
    print(f"SDMLX storage: {destination.name}: {mode} "
          f"({before.st_size} logical bytes{detail})", flush=True)
    return mode


def clone_or_copy_tree(source, destination, *, reserve_bytes=0):
    """Materialize a tree, dereferencing source links without allowing cycles."""
    source, destination = Path(source).resolve(strict=True), Path(destination)
    if source == destination.resolve() or source in destination.resolve().parents:
        raise ValueError("Package destination must be outside source tree")
    def check_tree(path, ancestors):
        resolved = path.resolve(strict=True)
        if resolved.is_dir():
            if resolved in ancestors:
                raise ValueError(f"Cyclic package source directory: {path}")
            for child in path.iterdir():
                check_tree(child, ancestors | {resolved})
        elif not resolved.is_file():
            raise ValueError(f"Unsupported package source: {path}")
    check_tree(source, set())
    modes = set()
    def copy_file(src, dst):
        modes.add(clone_or_copy(src, dst, reserve_bytes=reserve_bytes))
        return dst
    shutil.copytree(source, destination, copy_function=copy_file, symlinks=False)
    return next(iter(modes)) if len(modes) == 1 else ("mixed" if modes else "copy")
