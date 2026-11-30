"""Owned text component process; no imports of the optional MOSS Lab."""
from collections import OrderedDict
import numpy as np
from .comfy_inputs import EXECUTION_CONTRACT

_CACHE = OrderedDict()


def clear_cache():
    _CACHE.clear()


def encode(clip, prompts, interrupt):
    from ..moss_assets import verify
    verify(clip, 'clip')
    keys = [(EXECUTION_CONTRACT, clip['identity'], clip['tokenizer_identity'], text) for text in prompts]
    missing = list(dict.fromkeys(text for key, text in zip(keys, prompts) if key not in _CACHE))
    if missing:
        from .backend import run
        result = run({'action': 'text', 'path': clip['path'], 'tokenizer': clip['tokenizer'],
                      'prompts': missing, 'execution_contract': EXECUTION_CONTRACT}, {}, interrupt)
        verify(clip, 'clip')
        new = {}
        for i, text in enumerate(missing):
            context, mask = result[f'context_{i}'], result[f'mask_{i}']
            if (context.ndim != 3 or context.shape[0] != 1 or context.shape[2] != 4096
                    or context.shape[1] < 1 or not np.isfinite(context).all()
                    or mask.shape != context.shape[:2] or mask.dtype != np.bool_ or not mask.all()):
                raise ValueError('Invalid MOSS text component output')
            new[(EXECUTION_CONTRACT, clip['identity'], clip['tokenizer_identity'], text)] = (context, mask)
        _CACHE.update(new)
    # Resolve this request before eviction so even large dual prompts work.
    outputs = [_CACHE[key] for key in keys]
    for key in keys:
        _CACHE.move_to_end(key)
    while len(_CACHE) > 16 or (len(_CACHE) > 1 and sum(x.nbytes+m.nbytes for x, m in _CACHE.values()) > 256*1024**2):
        _CACHE.popitem(last=False)
    return outputs
