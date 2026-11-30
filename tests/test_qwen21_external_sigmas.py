"""Comfy SIGMAS through the existing Qwen21 sampler, without model weights."""
import ast
from pathlib import Path
from types import SimpleNamespace
import time
import unittest
from unittest import mock

import numpy as np
import torch
import mlx.core as mx

from .release_scope import RELEASE_030
from .. import nodes, qwen21_nodes as qwen, qwen21_assets as assets
from ..qwen21_sigmas import read_sigmas
from ..qwen21_native import runtime


class Qwen21ExternalSigmasTests(unittest.TestCase):
    def setUp(self):
        from comfy_extras.nodes_custom_sampler import ManualSigmas
        self.sigmas = ManualSigmas.execute('1, .978453, .95418, .926626, .89508, .845148, .704534, .414568, 0')[0]
        _, self.vae = assets.component_handles('/vae')
        self.model = {'model_family': 'qwen21', 'source': '/model', 'transformer_checkpoint': {}, 'loras': []}
        self.pos = {'model_family': 'qwen21', 'family': 'qwen21', 'prompt': 'p'}
        self.neg = {**self.pos, 'prompt': ''}
        self.canvas = {'samples': torch.zeros((1, 4, 8, 8))}

    def test_actual_comfy_node_through_suite_sampler(self):
        original = self.sigmas.clone()
        self.assertIn('sigmas', nodes.SDMLX_KSampler.INPUT_TYPES()['optional'])
        with mock.patch.object(runtime, 'generate', return_value=(np.zeros((1, 64, 64, 4), np.float32), np.zeros((1, 64, 4, 4), np.float32))) as generate, \
             mock.patch.object(qwen.comfy.model_management, 'unload_all_models'), \
             mock.patch.object(qwen.comfy.utils, 'ProgressBar') as bar:
            nodes.SDMLX_KSampler().sample(self.model, self.vae, self.pos, self.neg, self.canvas,
                42, 25, 1., 'euler', 'simple', False, 1., 'None', 1., 'off', False, sigmas=self.sigmas)
        self.assertEqual(generate.call_args.args[6], 8)
        self.assertEqual(generate.call_args.kwargs['external_sigmas'], original.tolist())
        bar.assert_called_once_with(8)
        self.assertTrue(torch.equal(self.sigmas, original))

    def test_validation_and_fixed_profile_conflicts(self):
        invalid = [[], [0.], [1., .4], [1., .5, .5, 0.], [1., -.1, 0.],
                   [1., float('nan'), 0.], [.9, .2, 0.], [[1., 0.]],
                   [True, False], torch.tensor([[1., 0.]]), torch.tensor([1, 0])]
        for values in invalid:
            with self.subTest(values=values), self.assertRaises(ValueError):
                read_sigmas(values)
        with mock.patch.object(runtime, 'generate') as generate:
            with self.assertRaisesRegex(ValueError, 'fixed Speed Patch'):
                qwen.sample(self.model, self.vae, self.pos, self.neg, self.canvas, 42, 8, 1.,
                    'euler', 'simple', 1., speed_patch='Qwen Image 2.1 / Qwen Turbo r128 / 8-step', sigmas=self.sigmas)
            generate.assert_not_called()
        with mock.patch.object(nodes, 'require_sdmlx_runtime_pairing'):
            with self.assertRaisesRegex(ValueError, 'only for Qwen'):
                nodes.SDMLX_KSampler().sample({'model_family': 'sdxl'}, self.vae, self.pos, self.neg, self.canvas,
                    42, 8, 1., 'euler', 'simple', False, 1., 'None', 1., 'off', False, sigmas=self.sigmas)

    @unittest.skipIf(RELEASE_030, "Manual standard patch profile is development-only")
    def test_standard_adapter_keeps_its_lora_with_manual_schedule(self):
        from .. import qwen21_speed_patches
        label = 'Qwen Image 2.1 / Qwen Turbo r128 / standard'
        output = (np.zeros((1, 64, 64, 4), np.float32), np.zeros((1, 64, 4, 4), np.float32))
        with mock.patch.object(qwen21_speed_patches, 'ensure_asset', return_value=Path('/adapter')), \
             mock.patch.object(qwen.comfy.model_management, 'unload_all_models'), \
             mock.patch.object(runtime, 'generate', return_value=output) as generate:
            qwen.sample(self.model, self.vae, self.pos, self.neg, self.canvas, 42, 25, 1.,
                'euler', 'simple', 1., speed_patch=label, sigmas=self.sigmas)
        self.assertEqual(generate.call_args.kwargs['external_sigmas'], self.sigmas.tolist())
        self.assertEqual(generate.call_args.kwargs['normal_loras'][0]['path'], '/adapter')

    def test_actual_euler_loop_observes_each_manual_sigma(self):
        path = Path(runtime.__file__)
        tree = ast.parse(path.read_text())
        generate = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'generate')
        loop = next(n for n in ast.walk(generate) if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == 'step')
        predict = next(n for n in ast.walk(generate) if isinstance(n, ast.FunctionDef) and n.name == 'predict')
        code = compile(ast.Module(body=[predict, loop], type_ignores=[]), str(path), 'exec')
        seen, progress = [], []
        curve = np.asarray(read_sigmas(self.sigmas), dtype=np.float32)
        def model(step, config, x, branch):
            seen.append(float(config.scheduler.sigmas[step]))
            return np.ones_like(x)
        ns = dict(np=np, time=time, steps=len(curve)-1, latents=np.ones((1, 2, 64), np.float32),
            step_times=[], interrupt=lambda: None, adapter=None, resolved_schedule='none',
            mx=SimpleNamespace(float32=np.float32, bfloat16=np.float32, eval=lambda _: None),
            conditioning=None, config=SimpleNamespace(scheduler=SimpleNamespace(sigmas=curve)),
            encoded=[0], do_cfg=False, cfg=1., sigmas=curve, progress=progress.append,
            preview_callback=None, model=model, solver=None, flow=None, draw_noise=None, sampler_name="euler")
        exec(code, ns)
        self.assertEqual(seen, curve[:-1].tolist())
        self.assertEqual(progress, list(range(1, 9)))
        np.testing.assert_allclose(ns['latents'], 0., atol=1e-6)

    def test_native_generate_uses_manual_curve_and_interval_count(self):
        from ..qwen21_native.native.model.qwen21_transformer import qwen21_transformer
        from ..qwen21_native.native.model.qwen21_vae import qwen21_vae
        seen, progress = [], []
        class FakeModel:
            def parameters(self):
                return {}
            def __call__(self, step, config, latents, encoded):
                seen.append(float(config.scheduler.sigmas[step]))
                return mx.ones_like(latents)
        class FakeVAE:
            post_quant_conv = SimpleNamespace(conv=SimpleNamespace(weight=SimpleNamespace(dtype=mx.float32)))
            def decode(self, latent):
                return mx.zeros((1, 4, 2, 2))
        def component(root, name, model, interrupt):
            return FakeModel() if name == 'transformer' else FakeVAE()
        with mock.patch.object(runtime.residency, 'source_key', return_value=('synthetic-source',)), \
             mock.patch.object(runtime, 'validate_source', return_value=('/source', {})), \
             mock.patch.object(runtime, 'load_component', side_effect=component), \
             mock.patch.object(runtime, 'encode_text', return_value=[mx.zeros((1, 1))]), \
             mock.patch.object(runtime, 'release_memory'), \
             mock.patch.object(qwen21_transformer, 'Qwen21Transformer', return_value=None), \
             mock.patch.object(qwen21_vae, 'Qwen21VAE', return_value=None):
            self.addCleanup(runtime.residency.clear)
            _, latent = runtime.generate('/source', 'p', '', 1, 32, 32, 25, 1.,
                noise=np.ones((1, 64, 2, 2), np.float32), external_sigmas=self.sigmas.tolist(), progress=progress.append)
        self.assertEqual(seen, self.sigmas[:-1].tolist())
        self.assertEqual(progress, list(range(1, 9)))
        np.testing.assert_allclose(latent, 0., atol=1e-6)
