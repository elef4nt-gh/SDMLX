"""Exact file reuse on a package's destination volume. No model/tensor loading.

Filename/size/samples only shortlist; full SHA-256 and stable file identities
authorize reuse. No persistent index, external runtime links or weight cache.
Only newly materialized files are replaced; published containers are untouched.
"""
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile

MINIMUM_BYTES = 1024 * 1024


def file_identity(path):
    st = Path(path).stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _sample(path, size):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for offset in sorted({0, size // 2, max(0, size - 65536)}):
            stream.seek(offset)
            digest.update(stream.read(min(65536, size - offset)))
    return digest.digest()


def file_digest(path):
    identity = file_identity(path)
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while True:
            chunk = stream.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    if file_identity(path) != identity:
        raise ValueError(f'Package reuse source changed during hashing: {path}')
    return digest.hexdigest()


def library_roots(destination, roots=None):
    if roots is not None:
        return tuple(Path(root).resolve() for root in roots)
    # Public conversions stage below the configured SDMLX library. Do not
    # recurse arbitrary parent directories for standalone Lab outputs.
    for parent in Path(destination).absolute().parents:
        if parent.name == 'SDMLX':
            return (parent, *(parent.parent / name for name in
                              ('text_encoders', 'vae', 'clip', 'diffusion_models')))
    return ()


def find_identical_file(source, destination, *, roots=None, minimum_bytes=MINIMUM_BYTES):
    source, destination = Path(source).resolve(strict=True), Path(destination)
    before = file_identity(source)
    if before[2] < minimum_bytes:
        return None
    device = destination.parent.stat().st_dev
    candidates, seen = [], set()
    for root in library_roots(destination, roots):
        if not root.is_dir():
            continue
        for directory, dirs, names in os.walk(root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if not d.startswith('.') and d != '__pycache__'
                             and not (Path(directory) / d).is_symlink())
            for name in names:
                if name.startswith('.'):
                    continue
                path = Path(directory) / name
                try:
                    if path.is_symlink() or not path.is_file():
                        continue
                    identity = file_identity(path)
                    if identity[0] != device or identity[2] != before[2]:
                        continue
                    if identity[:2] == before[:2] or identity[:2] in seen:
                        continue
                    seen.add(identity[:2])
                    candidates.append((path, identity))
                except OSError:
                    continue
    if not candidates:
        return None
    sample = _sample(source, before[2])
    source_digest = None
    for path, identity in sorted(candidates, key=lambda pair: (pair[0].name != source.name, str(pair[0]))):
        try:
            if _sample(path, before[2]) != sample:
                continue
            donor_digest = file_digest(path)
            if source_digest is None:
                source_digest = file_digest(source)
            equal = donor_digest == source_digest
            stable = file_identity(path) == identity
        except (OSError, ValueError):
            continue
        if file_identity(source) != before:
            raise ValueError(f'Package reuse input changed: {source}')
        if equal and stable:
            return path, identity
    if file_identity(source) != before:
        raise ValueError(f'Package reuse input changed: {source}')
    return None


def reuse_identical_file(path, *, roots=None, minimum_bytes=MINIMUM_BYTES):
    """Coalesce one NEWLY serialized file before its package is published."""
    path = Path(path)
    if sys.platform != 'darwin':
        return False
    if path.is_symlink() or path.stat().st_nlink != 1:
        raise ValueError(f'New package payload is not independently owned: {path}')
    before = file_identity(path)
    match = find_identical_file(path, path, roots=roots, minimum_bytes=minimum_bytes)
    if match is None:
        return False
    donor, donor_identity = match
    from .package_files import _clone_file
    with tempfile.TemporaryDirectory(prefix='.sdmlx-reuse-', dir=path.parent) as directory:
        payload = Path(directory) / 'payload'
        try:
            _clone_file(donor, payload)
        except (OSError, AttributeError) as error:
            print(f'SDMLX storage: {path.name}: identical data found; clone unavailable: {error}', flush=True)
            return False
        shutil.copystat(path, payload)
        copied = payload.stat()
        if (file_identity(path) != before or file_identity(donor) != donor_identity
                or copied.st_size != before[2] or copied.st_nlink != 1
                or payload.is_symlink() or (copied.st_dev, copied.st_ino) == donor_identity[:2]):
            raise ValueError(f'Package content changed before reuse publication: {path}')
        os.replace(payload, path)
    print(f'SDMLX storage: {path.name}: apfs_clone (verified identical serialized file)', flush=True)
    return True
