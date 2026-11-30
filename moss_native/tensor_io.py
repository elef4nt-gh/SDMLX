"""Bounded Safetensors tensor reads, including Comfy ConvRot input formats.

Reconstruction follows the pinned Comfy eager dense-fallback semantics recorded
in LTX25_LEGACY_QUANT_METADATA_2026-10-17, without importing the Suite.
"""
from pathlib import Path
import json
import struct
import numpy as np
import mlx.core as mx
from .contract import header


def fp8(raw):
    raw = np.asarray(raw, np.uint8)
    sign = np.where(raw & 128, -1., 1.).astype(np.float32)
    e, m = ((raw >> 3) & 15).astype(np.int16), (raw & 7).astype(np.float32)
    value = np.where(e == 0, sign * m * np.float32(2**-9),
                     sign * np.exp2(e.astype(np.float32)-7) * (1+m/8)).astype(np.float32)
    value[(e == 15) & (m == 7)] = np.nan
    return value


def regular_hadamard(size):
    h4 = np.array([[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]], np.float32)
    h = h4
    while h.shape[0] < size:
        h = np.kron(h, h4)
    if h.shape[0] != size:
        raise ValueError("ConvRot group must be a power of four")
    return h / np.float32(size**.5)


def hadamard(size):
    return mx.array(regular_hadamard(size))


class TensorFile:
    def __init__(self, path):
        self.path = Path(path)
        self.header = header(path)
        with self.path.open('rb') as f:
            self.start = 8 + struct.unpack('<Q', f.read(8))[0]

    def raw(self, key):
        v = self.header[key]
        a, b = v['data_offsets']
        dtype = {'BF16':'<u2','F16':'<f2','F32':'<f4','I8':'i1','U8':'u1',
                 'F8_E4M3':'u1','I64':'<i8','U32':'<u4'}[v['dtype']]
        with self.path.open('rb') as f:
            f.seek(self.start+a)
            return np.frombuffer(f.read(b-a), dtype=dtype).copy().reshape(v['shape'])

    def array(self, key):
        v, a = self.header[key], self.raw(key)
        if v['dtype'] == 'BF16':
            a = (a.astype(np.uint32) << 16).view(np.float32)
        elif v['dtype'] == 'F8_E4M3':
            a = fp8(a)
        if not np.isfinite(a).all():
            raise ValueError(f"Nonfinite tensor: {key}")
        return a

    def descriptor(self, key):
        desc_key = key.removesuffix('.weight') + '.comfy_quant'
        if desc_key not in self.header:
            return None
        if self.header[desc_key]['dtype'] != 'U8':
            raise ValueError('Quant descriptor must be UTF8 bytes')
        config = json.loads(self.raw(desc_key).tobytes())
        allowed = {'format','convrot','convrot_groupsize','group_size'}
        if not isinstance(config, dict) or set(config)-allowed:
            raise ValueError('Unsupported quantization descriptor fields')
        if config.get('format') not in {'int8_tensorwise','asym_w4a8_int8'}:
            raise ValueError('Unsupported MOSS text quantization')
        if config.get('convrot', False) not in (True, False):
            raise ValueError('Invalid ConvRot flag')
        if config['format']=='asym_w4a8_int8' and config.get('convrot') is not True:
            raise ValueError('W4A8 requires its declared ConvRot basis')
        return config

    def tensor(self, key):
        config = self.descriptor(key) if key.endswith('.weight') else None
        if config is None:
            dtype = self.header[key]['dtype']
            if dtype not in {'BF16','F32','F16','I64'}:
                raise ValueError(f'Quantized tensor lacks descriptor: {key}')
            return mx.array(self.array(key), dtype={'BF16':mx.bfloat16,'F32':mx.float32,
                            'F16':mx.float16,'I64':mx.int64}[dtype])
        base = key.removesuffix('.weight')
        def side(s):
            name=base+'.'+s
            value=fp8(self.raw(name)) if s=='weight_s_rel' and self.header[name]['dtype']=='U8' else self.array(name)
            if not np.isfinite(value).all():raise ValueError(f'Nonfinite sidecar: {name}')
            return mx.array(value, dtype=mx.float32)
        raw = self.raw(key)
        if raw.ndim != 2 or self.header[key]['dtype'] not in {'I8','U8'}:
            raise ValueError('Invalid packed weight geometry')
        n, k = raw.shape
        if config['format'] == 'int8_tensorwise':
            if base+'.weight_correction' in self.header:
                raise ValueError('INT8 correction is not a supported source format')
            if self.header[key]['dtype'] != 'I8':
                raise ValueError('INT8 weights must be signed')
            scale = side('weight_scale')
            if scale.shape not in {(n,1), ()}:
                raise ValueError('Invalid INT8 scales')
            weight = mx.array(raw, dtype=mx.float32) * scale
            rotate = config.get('convrot', False)
        else:
            group = config.get('group_size',16)
            k *= 2
            if type(group) is not int or group != 16 or k % group:
                raise ValueError('Unsupported W4A8 group')
            packed = mx.array(raw.view(np.uint8))
            codes = mx.stack((packed & 15, packed >> 4), -1).reshape(n,k).astype(mx.int32)
            codebook = side('weight_codebook')
            rel, channel = side('weight_s_rel'), side('weight_s_channel')
            if codebook.shape != (16,) or rel.shape != (n,k//group) or channel.shape != (n,):
                raise ValueError('Invalid W4A8 sidecar shapes')
            values = codebook[codes].reshape(n,k//group,group) * rel[...,None]
            weight = mx.clip(mx.round(values),-127,127) * channel[:,None,None]
            correction = base+'.weight_correction'
            if correction in self.header:
                corr = side('weight_correction')
                if corr.shape != (k//group,n):
                    raise ValueError('Invalid W4A8 correction')
                weight = weight + corr.T[...,None]
            weight = weight.reshape(n,k).astype(mx.bfloat16).astype(mx.float32)
            rotate = True
        if rotate:
            size = config.get('convrot_groupsize',256)
            if type(size) is not int or k % size:
                raise ValueError('Invalid ConvRot group')
            weight = mx.matmul(weight.reshape(n,k//size,size), hadamard(size).T,
                               stream=mx.cpu).reshape(n,k)
        return weight.astype(mx.bfloat16)


class TensorSource:
    """Single file or exact HF shard index; never follow an index outside root."""
    def __init__(self, path, stem='model'):
        path = Path(path).expanduser().resolve(strict=True)
        self.files, self.mapping = {}, {}
        if path.is_file():
            source = TensorFile(path)
            self.files[str(path)] = source
            self.mapping = {k:str(path) for k in source.header}
        else:
            index = path / (stem+'.safetensors.index.json')
            mapping = json.loads(index.read_text())['weight_map'] if index.exists() else None
            names = set(mapping.values()) if mapping else {stem+'.safetensors'}
            for name in sorted(names):
                p = (path/name).resolve(strict=True)
                if not p.is_relative_to(path):
                    raise ValueError('Shard escapes model directory')
                source = TensorFile(p)
                if self.mapping.keys() & source.header.keys():
                    raise ValueError('Duplicate tensor across shards')
                self.files[str(p)] = source
                self.mapping.update({k:str(p) for k in source.header})
            if mapping is not None and (mapping.keys()!=self.mapping.keys() or
                    any(Path(self.mapping[k]).name!=mapping[k] for k in mapping)):
                raise ValueError('HF index and actual shard contents disagree')
        self.header = {k:self.files[p].header[k] for k,p in self.mapping.items()}

    def tensor(self, key):
        return self.files[self.mapping[key]].tensor(key)
