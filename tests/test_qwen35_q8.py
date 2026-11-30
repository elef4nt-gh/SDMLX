"""Metadata and tiny real affine-Q8 gates; no trained9B weights or downloads."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
from safetensors.numpy import save_file

from .. import qwen35_local as local, qwen21_prompt as pe
from .test_qwen35_local import make_model

ORIGINAL_SHAPES = local.required_shapes


class Q8EnhancerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.original = self.root/'original'
        self.q8 = self.root/'q8'
        self.config = make_model(self.original)
        make_model(self.q8)
        self.config['quantization'] = {'bits': 8, 'group_size': 64, 'mode': 'affine'}
        self.config['quantization_config'] = dict(self.config['quantization'])
        self.write_config()
        mx.random.seed(42)
        dense = nn.Linear(64, 8, bias=False)
        quant = nn.QuantizedLinear.from_linear(dense, group_size=64, bits=8)
        self.weights = {'language_model.model.fixture.'+k: v
                        for k, v in tree_flatten(quant.parameters())}
        mx.save_safetensors(str(self.q8/'model.safetensors'), self.weights)
        patcher = patch.object(local, 'required_shapes', return_value={
            'model.language_model.fixture.weight': [8, 64]})
        patcher.start()
        self.addCleanup(patcher.stop)

    def write_config(self):
        (self.q8/'config.json').write_text(json.dumps(self.config))

    def test_real_mlx_q8_admission_local_routing_original_untouched(self):
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.original.iterdir()}
        with patch.object(local, 'roots', return_value=[self.root]), patch.object(pe, '_download') as download:
            options = local.local_options()
            selection = next(k for k,v in options.items() if v == str(self.q8))
            clip = pe.pe_clip(selection, 'qwen21_pe_i2i')
            self.assertEqual(clip['local_model']['format'], 'mlx-qwen35-9b-q8-v1')
            self.assertEqual(pe.ensure_pe_model(clip), self.q8)
            self.assertEqual(len(options), 2)
            download.assert_not_called()
        self.assertEqual(before, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.original.iterdir()})

    def test_bad_quantization_and_mismatched_metadata_rejected(self):
        for quant in ({'bits': 4, 'group_size': 64}, {'bits': 8, 'group_size': 32},
                      {'bits': 8, 'group_size': 64, 'mode': 'mxfp8'},
                      {'bits': 8, 'group_size': 64, 'language_model.foo': {'bits': 4}}):
            with self.subTest(quant=quant):
                self.config['quantization'] = quant
                self.write_config()
                with self.assertRaisesRegex(ValueError, 'Q8/group64'):
                    local.inspect_model(self.q8)

    def test_missing_scales_wrong_dtype_and_hf_layout_rejected(self):
        for failure in ('missing', 'dtype', 'hf'):
            weights = {k: np.asarray(v) for k,v in self.weights.items()}
            key = 'language_model.model.fixture.scales'
            if failure == 'missing':
                del weights[key]
            elif failure == 'dtype':
                weights[key] = weights[key].astype(np.uint32)
            else:
                weights = {k.replace('language_model.model', 'model.language_model'): v for k,v in weights.items()}
            save_file(weights, str(self.q8/'model.safetensors'))
            with self.subTest(failure=failure), self.assertRaisesRegex(ValueError, 'Q8'):
                local.inspect_model(self.q8)

    def test_dense_matrices_are_not_mistaken_for_q8(self):
        save_file({'language_model.model.fixture.weight': np.zeros((8,64), np.float32)},
                  str(self.q8/'model.safetensors'))
        with self.assertRaisesRegex(ValueError, 'no packed'):
            local.inspect_model(self.q8)

    def test_shape_mapping_conv_vision_and_no_second_norm_offset(self):
        shapes = {'model.language_model.fixture.weight': [8,64],
                  'model.language_model.layers.0.linear_attn.conv1d.weight': [8,1,4],
                  'model.language_model.norm.weight': [64],
                  'model.visual.patch_embed.proj.weight': [8,3,2,16,16]}
        header = {k: {'shape': list(v.shape), 'dtype': 'U32' if v.dtype == mx.uint32 else 'F32'}
                  for k,v in self.weights.items()}
        header.update({local.mlx_key(k): {'shape': shape, 'dtype': 'BF16'} for k,shape in (
            ('model.language_model.layers.0.linear_attn.conv1d.weight', [8,4,1]),
            ('model.language_model.norm.weight', [64]),
            ('model.visual.patch_embed.proj.weight', [8,2,16,16,3]))})
        with patch.object(local, 'required_shapes', return_value=shapes):
            local.validate_q8_tensors(header)
            header['vision_tower.patch_embed.proj.weight']['shape'] = [8,3,2,16,16]
            with self.assertRaisesRegex(ValueError, 'MLX tensor'):
                local.validate_q8_tensors(header)

    def test_q8_file_change_invalidates_descriptor(self):
        descriptor = local.inspect_model(self.q8)
        (self.q8/'tokenizer_config.json').write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError, 'files changed'):
            pe.ensure_pe_model({'local_model': descriptor, 'pe_type': 'qwen21_pe_t2i'})

    def test_all_original_9b_anchor_shapes_have_correct_q8_layout(self):
        # Header-only: exercise every real anchor without allocating9B weights.
        original_shapes = ORIGINAL_SHAPES()
        headers = {}
        for key, shape in original_shapes.items():
            mapped, shape = local.mlx_key(key), list(shape)
            if mapped.startswith('language_model.') and len(shape) == 2:
                headers[mapped] = {'shape':[shape[0],shape[1]//4], 'dtype':'U32'}
                for suffix in ('.scales','.biases'):
                    headers[mapped[:-7]+suffix] = {'shape':[shape[0],shape[1]//64],'dtype':'BF16'}
            else:
                if 'conv1d.weight' in mapped:
                    shape = [shape[0],shape[2],shape[1]]
                elif mapped.endswith('patch_embed.proj.weight'):
                    shape = [shape[0],shape[2],shape[3],shape[4],shape[1]]
                headers[mapped] = {'shape':shape,'dtype':'BF16'}
        with patch.object(local,'required_shapes',return_value=original_shapes):
            local.validate_q8_tensors(headers)


if __name__ == '__main__':
    unittest.main()
