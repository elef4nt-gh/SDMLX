"""Structural contract for Comfy's Qwen3-VL 8B BF16 single-file encoder."""
from pathlib import Path
import json
import math

ASSETS = Path(__file__).parent.parent / 'resources' / 'qwen21'
OFFICIAL_NAME = 'qwen3vl_8b_bf16.safetensors'
OFFICIAL_VAE = 'qwen_image_2.1_vae_bf16.safetensors'


def identity(path):
    path = Path(path).expanduser().resolve(strict=True)
    st = path.stat()
    return (str(path), st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)


def inspect(path):
    from .contract import read_header
    before = identity(path)
    header = read_header(path)
    expected = json.loads((ASSETS / 'comfy_bf16_header.json').read_text())
    if set(header) != set(expected):
        raise ValueError('Qwen21 single-file encoder tensor inventory is incomplete or unsupported')
    end = 0
    for name, tensor in sorted(header.items(), key=lambda item: item[1]['data_offsets']):
        spec = expected[name]
        if tensor.get('shape') != spec['shape'] or tensor.get('dtype') != spec['dtype']:
            raise ValueError(f'Qwen21 single-file encoder has an unsupported tensor: {name}')
        offsets = tensor['data_offsets']
        if offsets[0] != end or offsets[1] - offsets[0] != math.prod(spec['shape']) * 2:
            raise ValueError(f'Qwen21 single-file encoder has invalid tensor offsets: {name}')
        end = offsets[1]
    if identity(path) != before:
        raise ValueError('Qwen21 single-file encoder changed during validation')
    return Path(before[0]), before


def tokenizer_dir():
    import folder_paths
    path = Path(folder_paths.__file__).resolve().parent / 'comfy' / 'text_encoders' / 'qwen25_tokenizer'
    for name in ('vocab.json', 'merges.txt', 'tokenizer_config.json'):
        if not (path / name).is_file():
            raise FileNotFoundError(f'Qwen21 requires the Comfy tokenizer file: {path / name}')
    return path


def vision_config():
    return json.loads((ASSETS / 'config.json').read_text())['vision_config']
