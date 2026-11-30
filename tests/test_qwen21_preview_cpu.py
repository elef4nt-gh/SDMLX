"""Native-reference RGB projection and actual Euler-loop hooks on CPU only."""
import ast
import importlib.util
import os
from pathlib import Path
import sys
import time
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

SUITE = Path(os.environ.get('SDMLX_TEST_SUITE', Path(__file__).resolve().parents[1]))
def reference_source():
    if path := os.environ.get('SDMLX_PREVIEW_REFERENCE'):
        return Path(path)
    spec = importlib.util.find_spec('latent_preview')
    if not spec or not spec.origin:
        raise RuntimeError('Put the ComfyUI root on PYTHONPATH or set SDMLX_PREVIEW_REFERENCE')
    return Path(spec.origin)
spec = importlib.util.spec_from_file_location('qwen21_cpu_preview', SUITE / 'qwen21_preview.py')
preview_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preview_module)


class Progress:
    def __init__(self, steps):
        self.steps, self.calls = steps, []

    def update_absolute(self, *args):
        self.calls.append(args)


def extracted(path, names, namespace):
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if getattr(n, 'name', None) in names]
    exec(compile(tree, str(path), 'exec'), namespace)


class Qwen21PreviewCPUTests(unittest.TestCase):
    def test_projection_matches_native_comfy_pixels_and_does_not_mutate_x0(self):
        management = types.SimpleNamespace(directml_enabled=False,
            device_supports_non_blocking=lambda _: False)
        namespace = dict(torch=torch, Image=Image, MAX_PREVIEW_RESOLUTION=512,
                         comfy=types.SimpleNamespace(model_management=management))
        extracted(reference_source(), {'LatentPreviewer', 'Latent2RGBPreviewer', 'preview_to_image'}, namespace)
        bridge = preview_module.Qwen21Preview(Progress(3), 3)
        native = namespace['Latent2RGBPreviewer'](bridge.factors.T.tolist(), bridge.bias.tolist())
        x0 = np.random.default_rng(2).normal(size=(1, 64, 3, 7)).astype(np.float32) * 5.
        original = x0.copy()
        bridge.capture(1, x0)
        expected = native.decode_latent_to_preview(torch.from_numpy(x0))
        np.testing.assert_array_equal(np.array(bridge.frame[1]), np.array(expected))
        np.testing.assert_array_equal(x0, original)
        self.assertEqual(bridge.frame[0], 'JPEG')
        self.assertEqual(bridge.frame[1].mode, 'RGB')
        self.assertEqual(bridge.frame[1].size, (7, 3))

    def test_progress_has_single_matching_frame_then_releases_it(self):
        bar = Progress(3); bridge = preview_module.Qwen21Preview(bar, 3, 320)
        bridge.capture(1, np.zeros((1, 64, 2, 4), dtype=np.float32))
        bridge.update(1); bridge.update(2)
        self.assertEqual(bar.calls[0][:2], (1, 3))
        self.assertEqual(bar.calls[0][2][2], 320)
        self.assertEqual(bar.calls[1], (2, 3, None))
        self.assertIsNone(bridge.frame)
        bridge.capture(2, np.zeros((1, 64, 2, 4), dtype=np.float32))
        bridge.update(3)
        self.assertIsNone(bar.calls[-1][2])

    def test_invalid_preview_does_not_abort_progress_or_reuse_old_frame(self):
        bar = Progress(3); bridge = preview_module.Qwen21Preview(bar, 3)
        bridge.capture(1, np.zeros((1, 64, 2, 2), dtype=np.float32)); bridge.update(1)
        with self.assertLogs(level='WARNING') as log:
            bridge.capture(2, np.zeros((1, 4, 2, 2), dtype=np.float32)); bridge.update(2)
            bridge.capture(3, np.full((1, 64, 2, 2), np.nan)); bridge.update(3)
        self.assertEqual(len(log.output), 1)
        self.assertEqual(bar.calls[-2:], [(2, 3, None), (3, 3, None)])

    def test_actual_euler_loop_is_identical_with_and_without_preview(self):
        tree = ast.parse((SUITE / 'qwen21_native/runtime.py').read_text())
        generate = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'generate')
        loop = next(n for n in ast.walk(generate) if isinstance(n, ast.For)
                    and isinstance(n.target, ast.Name) and n.target.id == 'step')
        predict = next(n for n in ast.walk(generate) if isinstance(n, ast.FunctionDef) and n.name == 'predict')
        code = compile(ast.Module(body=[predict, loop], type_ignores=[]), 'actual-qwen-euler-loop', 'exec')
        results = []
        initial = np.random.default_rng(3).normal(size=(1, 8, 64)).astype(np.float32)
        for enabled in (False, True):
            bar = Progress(3); bridge = preview_module.Qwen21Preview(bar, 3)
            ns = dict(np=np, time=time, steps=3, latents=initial.copy(), width=64, height=32,
                sampler_name='euler', solver=None, flow=None, draw_noise=None,
                step_times=[], interrupt=lambda: None, adapter=None, resolved_schedule='none',
                mx=types.SimpleNamespace(float32=np.float32, bfloat16=np.float32, eval=lambda _: None),
                conditioning=None, config=None, encoded=[0., .5], do_cfg=True, cfg=2.,
                sigmas=[1., .6, .2, 0.], progress=bridge.update if enabled else bar.update_absolute,
                preview_callback=bridge.capture if enabled else None,
                model=lambda step, config, x, branch: x * .125 + branch)
            extracted(SUITE / 'qwen21_native/contract.py', {'validate_canvas', 'unpack_latent'}, ns)
            exec(code, ns)
            results.append(ns['latents'].copy())
            self.assertEqual(len(bar.calls), 3)
            self.assertEqual([c[0] for c in bar.calls], [1, 2, 3])
            if enabled:
                self.assertTrue(all(c[2][0] == 'JPEG' for c in bar.calls))
                self.assertTrue(all(c[2][1].size == (4, 2) for c in bar.calls))
            else:
                self.assertTrue(all(len(c) == 1 for c in bar.calls))
        np.testing.assert_array_equal(results[0], results[1])

    def test_sampler_preview_off_is_lazy_and_on_wires_progress_and_x0(self):
        package = types.ModuleType('preview_fixture'); package.__path__ = []
        qwen = types.ModuleType('preview_fixture.qwen21_nodes'); qwen.__package__ = 'preview_fixture'
        native = types.ModuleType('preview_fixture.qwen21_native'); native.__path__ = []
        runtime = types.ModuleType('preview_fixture.qwen21_native.runtime')
        contract = types.ModuleType('preview_fixture.qwen21_native.contract')
        speed = types.ModuleType('preview_fixture.qwen21_speed_patches')
        preview = types.ModuleType('preview_fixture.qwen21_preview')
        latent_preview = types.ModuleType('latent_preview'); latent_preview.MAX_PREVIEW_RESOLUTION = 256
        preview.Qwen21Preview = preview_module.Qwen21Preview
        contract.validate_canvas = lambda *_: None
        speed.runtime_options = lambda *_args, **_kwargs: {}
        bars, options = [], []

        def bar(steps):
            p = Progress(steps); bars.append(p); return p

        def generate(*args, **kwargs):
            options.append(kwargs)
            for i in (1, 2):
                if 'preview_callback' in kwargs:
                    kwargs['preview_callback'](i, np.zeros((1, 64, 2, 4), dtype=np.float32))
                kwargs['progress'](i)
            return np.zeros((1, 32, 64, 4), dtype=np.float32), np.zeros((1, 64, 2, 4), dtype=np.float32)

        runtime.generate = generate
        qwen.__dict__.update(torch=torch, FAMILY='qwen21',
            comfy=types.SimpleNamespace(utils=types.SimpleNamespace(ProgressBar=bar),
                model_management=types.SimpleNamespace(unload_all_models=lambda: None,
                    throw_exception_if_processing_interrupted=lambda: None)))
        extracted(SUITE / 'qwen21_nodes.py', {'require_component', 'sample'}, qwen.__dict__)
        modules = {m.__name__: m for m in (package, qwen, native, runtime, contract, speed, latent_preview)}
        model = dict(source='/model', transformer_checkpoint={})
        vae = dict(type='qwen21', component='vae', source='/vae')
        pos = dict(prompt='p'); neg = dict(prompt='')
        latent = dict(samples=torch.zeros((1, 64, 2, 4)))
        with patch.dict(sys.modules, modules):
            qwen.sample(model, vae, pos, neg, latent, 1, 2, 1., 'euler', 'simple', 1.)
            self.assertNotIn('preview_fixture.qwen21_preview', sys.modules)
            self.assertNotIn('preview_callback', options[-1])
            with patch.dict(sys.modules, {preview.__name__: preview}):
                qwen.sample(model, vae, pos, neg, latent, 1, 2, 1., 'euler', 'simple', 1., preview=True)
        self.assertTrue(all(len(c) == 1 for c in bars[0].calls))
        self.assertTrue(all(c[2][0] == 'JPEG' and c[2][2] == 256 for c in bars[1].calls))

    def test_standard_sampler_forwards_preview_and_keeps_other_kwargs(self):
        tree = ast.parse((SUITE / 'nodes.py').read_text())
        cls = next(c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == 'SDMLX_KSampler')
        call = next(n for n in ast.walk(cls) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name) and n.func.id == 'sample_qwen21')
        kwargs = {k.arg: k.value for k in call.keywords}
        self.assertEqual(ast.unparse(kwargs['preview']), 'preview')
        self.assertIn('speed_patch', kwargs)
        self.assertIn('patch_strength', kwargs)


if __name__ == '__main__':
    unittest.main()
