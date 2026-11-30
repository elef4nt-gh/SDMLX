"""Opt-in, request-local timestep experiment; never enabled by default.

See lab_notes/LTX23_GROUPED_TIMESTEPS.md. No learned-weight cache, approximate
times, block changes, or model execution outside the existing FaceID path.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import json
import logging
import os

FLAG = 'SDMLX_LTX_TIMESTEP_PREP'
MIN_ROWS = 512
PAD_ROWS = 256
MAX_GROUPS = 16


def mode():
    value = os.environ.get(FLAG, 'off').strip().lower()
    if value not in ('off', 'verify', 'grouped'):
        raise ValueError(f'{FLAG} must be off, verify or grouped; got {value!r}')
    return value


@dataclass
class _GroupedEmbedding:
    compact: object
    inverse: object
    original_times: object
    batch: int
    tokens: int


def _group_times(times):
    import mlx.core as mx
    import numpy as np
    if times.ndim != 2 or times.size < MIN_ROWS:
        return None
    if times.dtype not in (mx.float32, mx.bfloat16, mx.float16):
        return None
    # All supported original values are represented exactly in FP32. Use bits
    # rather than numerical equality so +0/-0 are not silently merged.
    host = np.asarray(times.astype(mx.float32)).reshape(-1)
    if not np.isfinite(host).all():
        return None
    _, first, inverse = np.unique(host.view(np.uint32), return_index=True, return_inverse=True)
    if len(first) > MAX_GROUPS:
        return None
    representatives = mx.take(times.reshape(-1), mx.array(first.astype(np.int32)), axis=0)
    return representatives[None, :], mx.array(inverse.astype(np.int32))


def _compare(candidate, original):
    import mlx.core as mx
    import numpy as np
    if candidate.shape != original.shape or candidate.dtype != original.dtype:
        raise RuntimeError('Grouped timestep preparation changed output shape or dtype')
    # Bounded host chunks, not a giant GPU reduction; include every element.
    a, b = candidate.reshape(-1), original.reshape(-1)
    exact, maximum, finite = True, 0., True
    for start in range(0, a.size, 1 << 18):
        x = np.asarray(a[start:start+(1 << 18)].astype(mx.float32))
        y = np.asarray(b[start:start+(1 << 18)].astype(mx.float32))
        finite = finite and bool(np.isfinite(x).all() and np.isfinite(y).all())
        exact = exact and np.array_equal(x.view(np.uint32), y.view(np.uint32))
        maximum = max(maximum, float(np.max(np.abs(x-y))))
    if not finite:
        raise RuntimeError('Non-finite grouped timestep comparison')
    return {'bit_equal': bool(exact), 'max_abs': maximum}


@contextmanager
def grouped_timesteps(model, selected, report=None):
    """Temporarily replace ONLY per-token preparation on this model instance.

    verify always returns baseline arrays. grouped has no automatic promotion
    or empirical global calibration. No tensor result survives this scope.
    """
    if selected == 'off':
        yield
        return
    if selected not in ('verify', 'grouped'):
        raise ValueError('Unknown grouped timestep mode')
    import mlx.core as mx
    names = ('_embed_timestep_per_token', '_adaln_per_token')
    originals = {name: getattr(model, name) for name in names}
    owned = {name: (name in vars(model), vars(model).get(name)) for name in names}
    records = report if report is not None else []

    def embed(times):
        groups = _group_times(times)
        if groups is None:
            return originals[names[0]](times)
        compact_times, inverse = groups
        compact = originals[names[0]](compact_times)
        return _GroupedEmbedding(compact, inverse, times, *times.shape)

    def adaln(module, embedding):
        if not isinstance(embedding, _GroupedEmbedding):
            return originals[names[1]](module, embedding)
        unique = embedding.compact.reshape(-1, embedding.compact.shape[-1])
        padded = mx.concatenate((unique, mx.broadcast_to(unique[:1],
                                 (PAD_ROWS-unique.shape[0], unique.shape[1]))), axis=0)
        params, embedded = module(padded)
        candidate = tuple(mx.take(x, embedding.inverse, axis=0).reshape(
            embedding.batch, embedding.tokens, -1) for x in (params, embedded))
        record = dict(mode=selected, rows=embedding.batch*embedding.tokens,
                      groups=unique.shape[0], gemm_rows=PAD_ROWS,
                      num_params=module.num_params)
        if selected == 'verify':
            original_embedding = originals[names[0]](embedding.original_times)
            baseline = originals[names[1]](module, original_embedding)
            record['comparison'] = [_compare(a, b) for a, b in zip(candidate, baseline)]
            result = baseline
        else:
            result = candidate
        records.append(record)
        return result

    try:
        object.__setattr__(model, names[0], embed)
        object.__setattr__(model, names[1], adaln)
        yield
    finally:
        for name, (existed, value) in owned.items():
            if existed:
                object.__setattr__(model, name, value)
            elif name in vars(model):
                object.__delattr__(model, name)
        if report is None:
            logging.info('[SDMLX timestep prep] %s', json.dumps(records))
