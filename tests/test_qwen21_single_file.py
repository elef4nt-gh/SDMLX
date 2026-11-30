"""Single-file contract and package resolution with tiny, isolated fixtures."""
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from .. import qwen21_assets as assets, qwen21_nodes
from ..qwen21_native import contract, single_file, vae_comfy
from ..qwen21_native.native.weights.qwen21_weight_mapping import Qwen21WeightMapping


class SingleFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.encoder = self.root / single_file.OFFICIAL_NAME
        self.encoder.write_bytes(b'fixture')
        expected = json.loads((single_file.ASSETS / 'comfy_bf16_header.json').read_text())
        end = 0
        self.header = {}
        for name, spec in sorted(expected.items()):
            size = math.prod(spec['shape']) * 2
            self.header[name] = {**spec, 'data_offsets': [end, end + size]}
            end += size

    def test_official_inventory_and_language_mapping(self):
        with mock.patch.object(contract, 'read_header', return_value=self.header):
            path, stamp = single_file.inspect(self.encoder)
        self.assertEqual(path, self.encoder.resolve())
        self.assertEqual(stamp, single_file.identity(self.encoder))
        for item in Qwen21WeightMapping.get_text_encoder_mapping():
            self.assertIn(item.from_pattern[0].replace('model.language_model.', 'model.', 1), self.header)
        self.assertEqual(sum(k.startswith('model.visual.') for k in self.header), 351)

    def test_missing_wrong_shape_and_overlapping_weights_fail(self):
        for damage in ('missing', 'shape', 'overlap'):
            values = {k: dict(v) for k, v in self.header.items()}
            key = next(iter(values))
            if damage == 'missing':
                del values[key]
            elif damage == 'shape':
                values[key]['shape'] = [1]
            else:
                values[key]['data_offsets'] = [1, 2]
            with self.subTest(damage=damage), mock.patch.object(contract, 'read_header', return_value=values):
                with self.assertRaises(ValueError):
                    single_file.inspect(self.encoder)

    def test_single_pair_resolution_missing_and_ambiguous(self):
        vae = self.root / single_file.OFFICIAL_VAE
        with mock.patch.object(assets, 'roots', return_value=[self.root]), \
             mock.patch.object(single_file, 'inspect', return_value=(self.encoder, ('id',))):
            with self.assertRaisesRegex(FileNotFoundError, single_file.OFFICIAL_VAE):
                assets.single_file_components()
            vae.touch()
            with mock.patch.object(vae_comfy, 'inspect', return_value={'source': str(vae)}):
                self.assertEqual(assets.single_file_components(), (self.encoder, {'source': str(vae)}))
            other = self.root / 'other'
            other.mkdir()
            (other / single_file.OFFICIAL_NAME).touch()
            with mock.patch.object(assets, 'roots', return_value=[self.root, other]):
                with self.assertRaisesRegex(ValueError, 'multiple'):
                    assets.single_file_components()

    def test_selected_encoder_replacement_invalidates_handle(self):
        handle, _ = assets.component_handles(self.encoder)
        self.assertEqual(qwen21_nodes.require_component(handle, 'clip'), str(self.encoder.resolve()))
        self.encoder.write_bytes(b'changed fixture')
        with self.assertRaisesRegex(ValueError, 'changed since selection'):
            qwen21_nodes.require_component(handle, 'clip')

    def test_actual_safetensors_language_mapping_loads_without_shards(self):
        import numpy as np
        import torch
        import mlx.core as mx
        import mlx.nn as nn
        from safetensors.torch import save_file
        from ..qwen21_native import runtime
        from ..qwen21_native.contract import WeightTarget

        save_file({'model.embed_tokens.weight': torch.tensor([[1., 2.], [3., 4.]])}, str(self.encoder))
        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = mx.zeros((2, 2))
        with mock.patch.object(single_file, 'inspect', return_value=(self.encoder, single_file.identity(self.encoder))), \
             mock.patch.object(runtime.Qwen21WeightMapping, 'get_text_encoder_mapping', return_value=[
                 WeightTarget('weight', ['model.language_model.embed_tokens.weight'])]):
            model = runtime.load_component(self.encoder, 'text_encoder', Tiny())
        np.testing.assert_array_equal(np.asarray(model.weight), [[1., 2.], [3., 4.]])

    def test_explicit_download_publishes_a_single_file_without_replacing_existing(self):
        from types import SimpleNamespace
        from ..qwen21_assets import download_single_encoder
        staging_source = self.root/'staging.safetensors'
        staging_source.write_bytes(b'official fixture')
        self.encoder.unlink()
        def inspect(path):
            path = Path(path).resolve(strict=True)
            return path, single_file.identity(path)
        with mock.patch.object(assets, 'roots', return_value=[self.root]), \
             mock.patch.object(single_file, 'inspect', side_effect=inspect), \
             mock.patch.object(assets.shutil, 'disk_usage', return_value=SimpleNamespace(free=30*1024**3)), \
             mock.patch('huggingface_hub.hf_hub_download', return_value=str(staging_source)) as fetch:
            self.assertEqual(download_single_encoder(), self.encoder.resolve())
            self.assertEqual(self.encoder.read_bytes(), b'official fixture')
            self.assertEqual(self.encoder.stat().st_nlink, 1)
            self.assertEqual(download_single_encoder(), self.encoder.resolve())
            fetch.assert_called_once()

    def test_comfy_tokenizer_is_resolved_from_the_comfy_install(self):
        import folder_paths
        path = single_file.tokenizer_dir()
        self.assertEqual(path, Path(folder_paths.__file__).resolve().parent/'comfy'/'text_encoders'/'qwen25_tokenizer')
        self.assertTrue((path/'tokenizer_config.json').is_file())
