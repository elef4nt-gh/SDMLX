"""Reuse evaluated LTX-2.3 video/audio text contexts across sampler calls."""
from collections import OrderedDict
import os
from pathlib import Path
from threading import RLock

from .ltx2_identity import identity

_MAX_BYTES = 128 * 1024**2
_entries = OrderedDict()
_lock = RLock()


def clear():
    global _entries
    with _lock:
        count = len(_entries)
        size = sum(t.nbytes for pair in _entries.values() for t in pair)
        _entries.clear()
        _entries = OrderedDict()  # In-flight encodes may no longer publish.
        return count, size


def _source(encoder, adapters, supplement):
    gemma = Path(encoder.gemma_model_id).expanduser().resolve()
    if not gemma.is_dir():
        return None  # The upstream loader also accepts remote model IDs.
    connector = Path(encoder.model_dir) / 'connector.safetensors'
    files = [p for p in sorted(gemma.rglob('*')) if p.is_file()]
    files.append(connector)
    files.extend(Path(path) for path, _ in adapters)
    if supplement:
        files.append(Path(supplement['donor_connector']))
    return (tuple((str(p), identity(p)) for p in files), adapters,
            tuple(supplement['supplement_keys']) if supplement else (),
            os.environ.get('LTX2_GEMMA_MAX_LENGTH', '1024'))


def encode(encoder, prompt, *, adapters, supplement):
    import mlx.core as mx
    from .nodes import MEMORY_CACHE_POLICY

    if MEMORY_CACHE_POLICY.get('mode') == 'low_memory':
        return encoder.encode(prompt)
    source = _source(encoder, adapters, supplement)
    if source is None:
        return encoder.encode(prompt)
    key = source, prompt
    with _lock:
        entries = _entries
        if key in entries:
            entries.move_to_end(key)
            return tuple(mx.array(value) for value in entries[key])
    pair = encoder.encode(prompt)
    mx.eval(*pair)
    if source != _source(encoder, adapters, supplement):
        raise ValueError('LTX-2.3 text encoder or connector changed during prompt encoding')
    size = sum(t.nbytes for t in pair)
    with _lock:
        if entries is _entries and size <= _MAX_BYTES:
            entries[key] = tuple(mx.array(value) for value in pair)
            entries.move_to_end(key)
            while len(entries) > 4 or sum(t.nbytes for v in entries.values() for t in v) > _MAX_BYTES:
                entries.popitem(last=False)
    return pair
