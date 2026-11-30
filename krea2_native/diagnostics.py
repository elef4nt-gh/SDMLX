"""Opt-in instrumentation/experiments; no public UI or persistent settings."""
import hashlib
import json
import logging
import os
import time
import mlx.core as mx
import numpy as np


def enabled(name):
    return os.environ.get(name,'0')=='1'


class PhaseProfile:
    def __init__(self, contract):
        self.contract=contract
        self.phases={};self.steps=[]
        mx.synchronize()
        self.started=self.last=time.perf_counter()

    def mark(self, name):
        mx.synchronize()
        now=time.perf_counter();self.phases[name]=now-self.last;self.last=now

    def start_steps(self):
        self.step_last=time.perf_counter()

    def step(self):
        now=time.perf_counter();self.steps.append(now-self.step_last);self.step_last=now

    def report(self):
        result={'contract':self.contract,'phases_s':self.phases,'step_s':self.steps,
                'total_s':time.perf_counter()-self.started,
                'active_mlx_bytes':mx.get_active_memory(),
                'note':'diagnostic phase synchronization; total excludes outer node/upstream work'}
        logging.info('SDMLX Krea profile: %s',json.dumps(result,sort_keys=True))
        return result


def reference_fingerprint(tokens, positions):
    # Computed once per sampling call only when the diagnostic cache is enabled.
    parts=[]
    for value in (tokens,positions):
        array=np.array(value.astype(mx.float32))
        parts.append((tuple(value.shape),str(value.dtype),hashlib.sha256(array.tobytes()).hexdigest()))
    return tuple(parts)


class ReferenceKVCache:
    """Single owner/entry, explicit byte ceiling, released with the transformer."""
    def __init__(self, max_bytes=256*1024**2):
        self.max_bytes=max_bytes;self.clear()

    def clear(self):
        self.owner=None;self.key=None;self.value=None;self.nbytes=0

    def get(self, owner, key):
        if self.owner is owner and self.key==key:return self.value
        self.clear()
        return None

    def put(self, owner, key, value):
        self.clear()
        nbytes=sum(k.nbytes+v.nbytes for k,v in value)
        if nbytes<=self.max_bytes:
            self.owner=owner;self.key=key;self.value=value;self.nbytes=nbytes


REFERENCE_KV_CACHE=ReferenceKVCache()
