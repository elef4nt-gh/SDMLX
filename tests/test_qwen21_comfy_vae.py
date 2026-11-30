import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import mlx.core as mx
import mlx.nn as nn
from safetensors.numpy import save_file

from .. import nodes
from ..qwen21_native import vae_comfy, runtime
from ..qwen21_native.contract import WeightTarget


class Qwen21ComfyVAETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.header = json.loads((Path(__file__).parent / 'fixtures/qwen21_comfy_vae_header.json').read_text())

    def test_complete_real_header_mapping_and_negative_cases(self):
        with tempfile.NamedTemporaryFile(suffix='.safetensors') as file, mock.patch.object(vae_comfy, 'read_header', return_value=self.header):
            self.assertTrue(vae_comfy.looks_like(file.name))
            handle = vae_comfy.inspect(file.name)
            self.assertEqual(handle['type'], 'qwen21')
            mapping = vae_comfy.load_mapping(file.name)
            self.assertEqual(len(mapping), 238)
            self.assertEqual(sum('.time_conv.' in key for key in mapping), 12)
            self.assertEqual(len(set(mapping.values())), 238)
            runtime_keys = {item.from_pattern[0] for item in runtime.Qwen21WeightMapping.get_vae_mapping()}
            self.assertEqual(len(runtime_keys), 226)
            self.assertEqual(set(mapping) - runtime_keys, {key for key in mapping if '.time_conv.' in key})
            broken = copy.deepcopy(self.header)
            broken.pop('decoder.head.2.bias')
            with mock.patch.object(vae_comfy, 'read_header', return_value=broken):
                with self.assertRaisesRegex(ValueError, 'incomplete'):
                    vae_comfy.inspect(file.name)
            broken = copy.deepcopy(self.header)
            broken['decoder.conv1.weight']['shape'][2] = 3
            with mock.patch.object(vae_comfy, 'read_header', return_value=broken):
                with self.assertRaisesRegex(ValueError, 'temporal kernel'):
                    vae_comfy.inspect(file.name)
            broken = copy.deepcopy(self.header)
            broken['decoder.conv1.weight']['dtype'] = 'I8'
            with mock.patch.object(vae_comfy, 'read_header', return_value=broken):
                with self.assertRaisesRegex(ValueError, 'dtype'):
                    vae_comfy.inspect(file.name)

    def test_loader_routes_qwen21_before_old_qwen_without_loading_weights(self):
        handle = {'type': 'qwen21', 'component': 'vae', 'source': '/vae'}
        with mock.patch.object(nodes, 'sdmlx_vae_path', return_value=('/vae', 'vae', 'vae')), \
             mock.patch.object(vae_comfy, 'looks_like', return_value=True), \
             mock.patch.object(vae_comfy, 'inspect', return_value=handle):
            self.assertEqual(nodes.SDMLX_VAELoader().load_vae('vae'), (handle,))

    def test_actual_singleton_axis_conversion_matches_reference_weights(self):
        class SmallModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = mx.zeros((2, 3, 3, 1))
        weights = np.arange(18, dtype=np.float32).reshape(2, 1, 3, 3)
        with tempfile.TemporaryDirectory() as tmp:
            reference, community = Path(tmp) / 'reference', Path(tmp) / 'community.safetensors'
            (reference / 'vae').mkdir(parents=True)
            (reference / 'vae/config.json').write_text(json.dumps({'latents_mean': [0], 'latents_std': [1]}))
            save_file({'original': weights}, str(reference / 'vae/weights.safetensors'))
            save_file({'comfy': np.expand_dims(weights, 2)}, str(community))
            mapping = [WeightTarget('weight', ['original'], lambda x: x.transpose(0, 2, 3, 1))]
            identity = {'cache_key': ('fixture',)}
            original_model, community_model = SmallModel(), SmallModel()
            for model in (original_model, community_model):
                model.LATENTS_MEAN, model.LATENTS_STD = np.array([0], dtype=np.float32), np.array([1], dtype=np.float32)
            with mock.patch.object(runtime.Qwen21WeightMapping, 'get_vae_mapping', return_value=mapping), \
                 mock.patch.object(vae_comfy, 'inspect', return_value=identity), \
                 mock.patch.object(vae_comfy, 'load_mapping', return_value={'original': 'comfy'}):
                runtime.load_component(reference, 'vae', original_model)
                runtime.load_component(community, 'vae', community_model)
            np.testing.assert_array_equal(np.array(original_model.weight), np.array(community_model.weight))


if __name__ == '__main__':
    unittest.main()
