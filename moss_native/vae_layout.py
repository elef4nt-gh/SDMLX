"""Inspect the whole FLUX.2 autoencoder using headers alone."""
import json
from functools import lru_cache

from .contract import ASSETS

if __package__ == 'moss_native':  # Isolated worker, suite root on PYTHONPATH.
    from sdmlx_qwen_native.flux2_vae_keys import normalize_vae_key
else:
    from ..sdmlx_qwen_native.flux2_vae_keys import normalize_vae_key


@lru_cache(maxsize=2)
def expected_shapes(decoder_width):
    reference = json.loads((ASSETS / 'vae_header.json').read_text())
    reference.pop('__metadata__', None)
    shapes = {k: tuple(v['shape']) for k, v in reference.items()}
    if decoder_width == 128:
        # Only feature axes of the decoder grow. Latent, RGB and kernel axes stay fixed.
        widths = {96: 128, 192: 256, 384: 512}
        for key, shape in shapes.items():
            if key.startswith('decoder.'):
                shapes[key] = tuple(widths.get(n, n) for n in shape)
    return shapes


def inspect_layout(header):
    shape = header.get('decoder.conv_in.weight', {}).get('shape')
    if shape not in ([384, 32, 3, 3], [512, 32, 3, 3]):
        raise ValueError('Expected a small or full FLUX.2 VAE with 32 unpacked latent channels')
    width = shape[0] // 4
    expected = expected_shapes(width)
    sources = {}
    for raw, tensor in header.items():
        key = normalize_vae_key(raw) if raw != 'bn.num_batches_tracked' else raw
        dims = tuple(tensor['shape'])
        if key and '.mid_block.attentions.0.' in key and dims[2:] == (1, 1):
            dims = dims[:2]
        types = ('I64',) if key == 'bn.num_batches_tracked' else ('F32', 'BF16', 'F16')
        if key in sources or expected.get(key) != dims or tensor['dtype'] not in types:
            raise ValueError(f'Incompatible FLUX.2 VAE tensor: {raw}')
        sources[key] = raw
    if sources.keys() != expected.keys():
        raise ValueError('Incomplete FLUX.2 VAE checkpoint')
    return width, sources
