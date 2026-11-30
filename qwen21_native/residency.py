"""Qwen21 weight residency and scoped unused-buffer limits; no prompt/KV cache."""
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import gc
import hashlib
import json
import sys
import threading

_LOCK = threading.RLock()
_MODELS = {'unet': None, 'clip': None, 'vision': None}
MAX_UNUSED_CACHE_BYTES = 4 * 1024 ** 3


def _memory_mode():
    suite = sys.modules.get(__package__.rsplit('.', 1)[0] + '.nodes')
    return getattr(suite, 'MEMORY_CACHE_POLICY', {}).get('mode', 'balanced')


def _enabled():
    return _memory_mode() != 'low_memory'


@contextmanager
def _buffer_cache():
    """Bound free MLX buffers during Qwen work without evicting live weights.

    The allocator limit is process-wide, so restore the caller's exact limit
    on every exit. Nested conditioning/sampling scopes preserve each other's
    limit, and an already stricter limit (including zero) is never relaxed
    while model work runs. Explicit manual policy remains untouched.
    """
    if _memory_mode() == 'manual':
        yield
        return
    import mlx.core as mx
    previous = mx.set_cache_limit(MAX_UNUSED_CACHE_BYTES)
    try:
        limit = min(previous, MAX_UNUSED_CACHE_BYTES)
        if limit != MAX_UNUSED_CACHE_BYTES:
            mx.set_cache_limit(limit)
        # set_cache_limit affects subsequent buffer returns; it does not trim
        # buffers already retained by a preceding workflow/model family.
        if mx.get_cache_memory() > limit:
            mx.synchronize()
            mx.clear_cache()
        yield
    finally:
        mx.set_cache_limit(previous)


def _release(kinds):
    removed = {'unet': 0, 'clip': 0, 'vae': 0, 'other': 0}
    freed = 0
    for kind in kinds:
        item = _MODELS.get(kind)
        if item is None:
            continue
        model = item[1]
        try:
            import mlx.core as mx
            from mlx.utils import tree_flatten
            freed += sum(x.nbytes for _, x in tree_flatten(model.parameters()) if isinstance(x, mx.array))
        except (AttributeError, TypeError):
            pass
        removed['clip' if kind == 'vision' else kind] += 1
        _MODELS[kind] = None
    return removed, freed


def _flush_if_removed(result):
    if any(result[0].values()):
        import mlx.core as mx
        gc.collect()
        mx.synchronize()
        mx.clear_cache()


def clear(kinds=None):
    with _LOCK:
        requested = {'unet', 'clip', 'vae'} if kinds is None else set(kinds)
        wanted = ({'unet'} if 'unet' in requested else set()) | ({'clip', 'vision'} if 'clip' in requested else set())
        result = _release(wanted)
        _flush_if_removed(result)
        return result


def summary():
    """Report resident components without changing their ownership."""
    from mlx.utils import tree_flatten
    with _LOCK:
        result = {}
        for kind, item in _MODELS.items():
            if item is None:
                continue
            result[kind] = sum(getattr(value, 'nbytes', 0)
                               for _, value in tree_flatten(item[1].parameters()))
        return result


def buffered(func):
    """Share Qwen's lock and free-buffer budget without changing model owners."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        with _LOCK, _buffer_cache():
            return func(*args, **kwargs)
    return wrapper


def serialized(func):
    """Keep mutable LoRA/model use exclusive; invalidate partial work on failure."""
    @buffered
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except BaseException:
            _flush_if_removed(_release(set(_MODELS)))
            raise
        finally:
            for item in _MODELS.values():
                if item is not None and hasattr(item[1], '_interrupt'):
                    item[1]._interrupt = lambda: None
    return wrapper


def get(kind, key, factory):
    with _LOCK:
        if kind not in _MODELS:
            raise ValueError(f'Unknown Qwen21 resident component: {kind}')
        if not _enabled():
            _flush_if_removed(_release(set(_MODELS)))
            return factory(), False
        item = _MODELS[kind]
        if item is not None and item[0] == key:
            return item[1], True
        # Do not let this local tuple retain the predecessor across clear/GC
        # and factory(): replacing a dense model must not keep two copies live.
        del item
        _flush_if_removed(_release({kind}))
        model = factory()
        _MODELS[kind] = (key, model)
        return model, False


def source_key(root, component):
    path = Path(root).expanduser().resolve(strict=True)
    if path.is_file():
        files = [path]
        if component == 'vision':
            from .single_file import ASSETS
            files.append(ASSETS / 'config.json')
    else:
        folder = path / ('text_encoder' if component in ('clip', 'vision') else 'transformer')
        files = [p for p in folder.rglob('*') if p.is_file() and
                 (p.suffix == '.safetensors' or p.name.endswith('.json'))]
        if not files:
            raise ValueError(f'No Qwen21 {component} weight files found in {folder}')
    result = []
    for file in sorted(files):
        file = file.resolve(strict=True)
        st = file.stat()
        result.append((str(file), st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_dev))
    return tuple(result)


def transformer_key(root, checkpoint, adapter, strength, schedule, normal_adapters):
    source = checkpoint if checkpoint is not None else source_key(root, 'unet')
    def adapter_key(descriptor, scale):
        return {'sha256': descriptor['sha256'], 'scales': descriptor['scales'],
                'mapping': descriptor['mapping'], 'strength': scale}
    value = {'source': source, 'turbo': adapter_key(adapter, strength) if adapter else None,
             'schedule': schedule if adapter else None,
             'normal': [adapter_key(desc, scale) for desc, scale in normal_adapters]}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def clean_transformer(model, adapter=None, reset_turbo=False):
    """Discard job-specific geometry and restore a mixed-schedule Turbo branch."""
    if reset_turbo:
        from .turbo import _parent, UnmergedLinear
        for target in adapter['mapping'].values():
            parent, leaf = _parent(model, target)
            wrapper = parent[int(leaf)] if leaf.isdigit() else getattr(parent, leaf)
            if not isinstance(wrapper, UnmergedLinear) or wrapper.role != 'turbo':
                raise ValueError(f'Cannot restore Qwen21 Turbo model: {target}')
            wrapper.enabled = True
    geometry = getattr(model, '_geometry_cache', None)
    if geometry is not None:
        geometry.clear()
    if hasattr(model, '_edit_geometry'):
        delattr(model, '_edit_geometry')
    if hasattr(model, '_edit_geometry_key'):
        delattr(model, '_edit_geometry_key')
