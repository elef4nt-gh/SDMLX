import copy
import json
import unittest

from ..moss_native.contract import ASSETS
from ..moss_native.vae_layout import inspect_layout


class MossVAELayoutTests(unittest.TestCase):
    def setUp(self):
        self.small = json.loads((ASSETS / 'vae_header.json').read_text())
        self.small.pop('__metadata__', None)

    def test_full_decoder_and_comfy_1x1_attention(self):
        full = copy.deepcopy(self.small)
        for key, tensor in full.items():
            if key.startswith('decoder.'):
                tensor['shape'] = [{96: 128, 192: 256, 384: 512}.get(n, n) for n in tensor['shape']]
        query = full.pop('decoder.mid_block.attentions.0.to_q.weight')
        query['shape'] += [1, 1]
        full['decoder.mid.attn_1.q.weight'] = query
        width, sources = inspect_layout(full)
        self.assertEqual(width, 128)
        self.assertEqual(sources['decoder.mid_block.attentions.0.to_q.weight'], 'decoder.mid.attn_1.q.weight')
        self.assertEqual(inspect_layout(self.small)[0], 96)

    def test_rejects_partial_widening_and_duplicate_projection(self):
        self.small['decoder.conv_in.weight']['shape'][0] = 512
        with self.assertRaises(ValueError):
            inspect_layout(self.small)
        self.small['decoder.conv_in.weight']['shape'][0] = 384
        self.small['decoder.mid.attn_1.q.weight'] = self.small['decoder.mid_block.attentions.0.to_q.weight']
        with self.assertRaises(ValueError):
            inspect_layout(self.small)
