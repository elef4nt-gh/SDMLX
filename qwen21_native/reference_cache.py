"""Bounded process-local CPU cache for Qwen reference features and text and image-conditioned embeddings."""
from collections import OrderedDict
from pathlib import Path
import hashlib
import threading

import numpy as np

MAX_BYTES = 256 * 1024 * 1024
_lock = threading.RLock()
_entries = OrderedDict()
_bytes = 0
_generation = 0


def component_identity(root, component):
    """Capture all file identities used by the selected image component."""
    path = Path(root).expanduser().resolve(strict=True)
    if path.is_file():
        files = [path]
        if component == "vision":
            from .single_file import ASSETS
            files.append(ASSETS / "config.json")
    else:
        directory = path / ('text_encoder' if component == 'vision' else 'vae')
        files = [p for p in directory.rglob('*') if p.is_file() and
                 (p.suffix == '.safetensors' or p.name in ('config.json', 'model.safetensors.index.json',
                                                          'diffusion_pytorch_model.safetensors.index.json'))]
        if not files:
            raise ValueError(f'Qwen21 {component} source has no identifiable files')
    values = []
    for p in sorted(files):
        real = p.resolve(strict=True)
        stat = real.stat()
        values.append((str(real), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino, stat.st_dev))
    return tuple(values)


def image_identity(image):
    value = image.detach().cpu().contiguous().numpy()
    return (tuple(value.shape), str(value.dtype), hashlib.sha256(memoryview(value).cast('B')).digest())


def snapshot_generation():
    with _lock:
        return _generation


def get(key):
    with _lock:
        item = _entries.get(key)
        if item is not None:
            _entries.move_to_end(key)
        return item


def publish(items, generation):
    """Publish successful work only; a concurrent clear prevents repopulation."""
    global _bytes
    with _lock:
        if generation != _generation:
            return
        for key, value in items:
            size = sum(a.nbytes for a in value if isinstance(a, np.ndarray))
            if size > MAX_BYTES:
                continue
            old = _entries.pop(key, None)
            if old is not None:
                _bytes -= sum(a.nbytes for a in old if isinstance(a, np.ndarray))
            for array in value:
                if isinstance(array, np.ndarray):
                    array.flags.writeable = False
            while _entries and _bytes + size > MAX_BYTES:
                _, dropped = _entries.popitem(last=False)
                _bytes -= sum(a.nbytes for a in dropped if isinstance(a, np.ndarray))
            _entries[key] = value
            _bytes += size


def clear():
    global _bytes, _generation
    with _lock:
        count, size = len(_entries), _bytes
        _entries.clear()
        _bytes = 0
        _generation += 1
        return count, size


def info():
    with _lock:
        return {'entries': len(_entries), 'bytes': _bytes, 'generation': _generation}


def pack_array(value):
    """Preserve bfloat16 bitwise in a uint16 CPU array, otherwise preserve dtype."""
    import mlx.core as mx
    if value.dtype == mx.bfloat16:
        return np.array(value.view(mx.uint16)), 'bf16'
    return np.array(value), 'native'


def unpack_array(array, kind):
    import mlx.core as mx
    value = mx.array(array)
    return value.view(mx.bfloat16) if kind == 'bf16' else value
