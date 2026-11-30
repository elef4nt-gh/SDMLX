"""Qwen2.1 image VAE in Comfy/Wan2.2 single-file tensor layout."""
from pathlib import Path
import json
import re

from .contract import read_header

_SHAPES = json.loads((Path(__file__).with_name('vae_reference_shapes.json')).read_text())


def reference_key(key):
    for prefix, target in (('conv1.', 'quant_conv.'), ('conv2.', 'post_quant_conv.')):
        if key.startswith(prefix):
            return target + key[len(prefix):]
    key = re.sub(r'^(encoder|decoder)\.conv1\.', r'\1.conv_in.', key)
    key = re.sub(r'^(encoder|decoder)\.head\.0\.', r'\1.norm_out.', key)
    key = re.sub(r'^(encoder|decoder)\.head\.2\.', r'\1.conv_out.', key)
    key = re.sub(r'^(encoder|decoder)\.middle\.1\.', r'\1.mid_block.attentions.0.', key)
    key = re.sub(r'^(encoder|decoder)\.middle\.0\.', r'\1.mid_block.resnets.0.', key)
    key = re.sub(r'^(encoder|decoder)\.middle\.2\.', r'\1.mid_block.resnets.1.', key)
    key = re.sub(r'^encoder\.downsamples\.(\d+)\.downsamples\.([01])\.', r'encoder.down_blocks.\1.resnets.\2.', key)
    key = re.sub(r'^encoder\.downsamples\.(\d+)\.downsamples\.2\.', r'encoder.down_blocks.\1.downsampler.', key)
    key = re.sub(r'^decoder\.upsamples\.(\d+)\.upsamples\.([012])\.', r'decoder.up_blocks.\1.resnets.\2.', key)
    key = re.sub(r'^decoder\.upsamples\.(\d+)\.upsamples\.3\.', r'decoder.up_blocks.\1.upsampler.', key)
    return (key.replace('.residual.0.gamma', '.norm1.gamma')
            .replace('.residual.2.', '.conv1.')
            .replace('.residual.3.gamma', '.norm2.gamma')
            .replace('.residual.6.', '.conv2.')
            .replace('.shortcut.', '.conv_shortcut.'))


def looks_like(path):
    try:
        header = read_header(path)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return (header.get('encoder.conv1.weight', {}).get('shape') == [96, 4, 1, 3, 3]
            or header.get('decoder.conv1.weight', {}).get('shape') == [1152, 64, 1, 3, 3])


def inspect(path):
    path = Path(path).expanduser().resolve(strict=True)
    stat = path.stat()
    header = read_header(path)
    mapping = {}
    for key, entry in header.items():
        target = reference_key(key)
        if target in mapping:
            raise ValueError(f'Qwen21 VAE duplicate mapped tensor: {target}')
        shape = entry['shape']
        if len(shape) == 5:
            if shape[2] != 1:
                raise ValueError(f'Qwen21 VAE temporal kernel must be 1: {key}')
            shape = shape[:2] + shape[3:]
        if entry.get('dtype') not in ('BF16', 'F16', 'F32'):
            raise ValueError(f'Qwen21 VAE unsupported dtype: {key}')
        if _SHAPES.get(target) != shape:
            raise ValueError(f'Qwen21 VAE incompatible tensor: {key}')
        mapping[target] = key
    if set(mapping) != set(_SHAPES):
        raise ValueError('Qwen21 VAE incomplete tensor coverage: ' + ', '.join(sorted(set(_SHAPES) - set(mapping))[:5]))
    after = path.stat()
    if (after.st_size, after.st_mtime_ns, after.st_ino) != (stat.st_size, stat.st_mtime_ns, stat.st_ino):
        raise ValueError('Qwen21 VAE changed while inspecting')
    return {'type': 'qwen21', 'model_family': 'qwen21', 'component': 'vae',
            'source': str(path), 'cache_key': ('qwen21-vae-file', str(path), stat.st_size, stat.st_mtime_ns, stat.st_ino)}


def load_mapping(path):
    """Return Diffusers-to-Comfy tensor names after full structural validation."""
    inspect(path)
    return {reference_key(key): key for key in read_header(path)}
