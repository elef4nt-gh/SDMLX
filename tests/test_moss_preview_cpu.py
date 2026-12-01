"""MOSS preview contracts with native Comfy reference and CPU-only fixtures.

No Suite initializer, MLX import, model weights, Comfy server or GPU execution.
Adapted from source SHA256
30a45c412f93e782153f929a74a09eb1bdd40edd81ce89c4d58b9c74883a3d7b.
The historical HF loop oracle is retained; independent native preview arithmetic
is covered by the separate Comfy sampling CPU contract tests.
"""
import ast
import builtins
from contextlib import contextmanager
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch


SUITE = Path(os.environ.get('SDMLX_TEST_SUITE', Path(__file__).resolve().parents[1]))
PREFIX = '_moss_preview_cpu_fixture'
EXECUTION_CONTRACT = 'comfy-moss-t2i-v1'
MX = types.SimpleNamespace(float32=np.float32, bfloat16=np.float32,
    array=np.array, all=np.all, isfinite=np.isfinite, eval=lambda *args: None)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


preview = load_module('moss_preview_cpu', SUITE / 'moss_native/preview.py')


def extracted(path, names, namespace):
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if getattr(n, 'name', None) in names]
    exec(compile(tree, str(path), 'exec'), namespace)


def module(name, **attributes):
    value = types.ModuleType(name)
    value.__dict__.update(attributes)
    return value


@contextmanager
def packages(extra=None):
    package = module(PREFIX, __path__=[str(SUITE)])
    native = module(PREFIX + '.moss_native', __path__=[])
    entries = {PREFIX: package, PREFIX + '.moss_native': native,
        PREFIX + '.moss_native.preview': preview,
        PREFIX + '.moss_native.comfy_inputs': module('comfy_inputs',
            EXECUTION_CONTRACT=EXECUTION_CONTRACT),
        PREFIX + '.qwen21_prompt': module(PREFIX + '.qwen21_prompt',
            ensure_python=lambda: sys.executable)}
    entries.update(extra or {})
    with mock.patch.dict(sys.modules, entries):
        yield entries


class Progress:
    def __init__(self, steps=0):
        self.steps, self.calls = steps, []

    def update_absolute(self, *args):
        self.calls.append(args)


class ProjectionTests(unittest.TestCase):
    def native(self):
        root = os.environ.get('SDMLX_COMFY_REFERENCE') or os.environ.get('COMFYUI_ROOT')
        if root:
            comfy_root = Path(root)
        else:
            spec = importlib.util.find_spec('folder_paths')
            if spec is None or spec.origin is None:
                raise RuntimeError('Set COMFYUI_ROOT to the ComfyUI source checkout')
            comfy_root = Path(spec.origin).parent
        namespace = {'LatentFormat': object}
        extracted(comfy_root / 'comfy/latent_formats.py', {'Flux2'}, namespace)
        latent_format = namespace['Flux2']()
        namespace.update(torch=torch, Image=Image, MAX_PREVIEW_RESOLUTION=512,
            comfy=types.SimpleNamespace(model_management=types.SimpleNamespace(
                directml_enabled=False, device_supports_non_blocking=lambda _: False)))
        extracted(comfy_root / 'latent_preview.py',
            {'LatentPreviewer', 'Latent2RGBPreviewer', 'preview_to_image'}, namespace)
        native = namespace['Latent2RGBPreviewer'](latent_format.latent_rgb_factors,
            latent_format.latent_rgb_factors_bias, latent_format.latent_rgb_factors_reshape)
        return latent_format, native

    def test_native_coefficients_layout_pixels_and_first_batch(self):
        latent_format, native = self.native()
        factors, bias = preview.projection()
        np.testing.assert_array_equal(factors, np.asarray(latent_format.latent_rgb_factors, np.float32))
        np.testing.assert_array_equal(bias, np.asarray(latent_format.latent_rgb_factors_bias, np.float32))
        x0 = np.random.default_rng(42).normal(size=(2, 128, 3, 7)).astype(np.float32) * 4
        original = x0.copy()
        actual = preview.project(x0, factors, bias)
        expected = np.array(native.decode_latent_to_preview(torch.from_numpy(x0)))
        self.assertEqual(actual.shape, (6, 14, 3))
        self.assertEqual(actual.dtype, np.uint8)
        # Different CPU matmul backends can cross one uint8 rounding boundary.
        self.assertLessEqual(np.abs(actual.astype(int) - expected.astype(int)).max(), 1)
        np.testing.assert_array_equal(x0, original)
        x0[1] = np.nan
        np.testing.assert_array_equal(preview.project(x0, factors, bias), actual)

    def test_channel_patch_order_independent_impulses(self):
        factors = np.zeros((32, 3), np.float32)
        factors[7] = (1., .5, -.5)
        x0 = np.zeros((1, 128, 2, 3), np.float32)
        # Channel 7, subpixel y=1/x=0, latent y=0/x=2 -> pixel y=1/x=4.
        x0[0, 7 * 4 + 2, 0, 2] = 1.
        actual = preview.project(x0, factors, np.zeros(3, np.float32))
        expected = np.full((4, 6, 3), 127, np.uint8)
        expected[1, 4] = (255, 191, 63)
        np.testing.assert_array_equal(actual, expected)

    def test_frame_bound_and_aspect(self):
        factors, bias = preview.projection()
        pixels = preview.project(np.zeros((1, 128, 5, 13), np.float32), factors, bias, 7)
        self.assertEqual(pixels.shape, (3, 7, 3))
        self.assertEqual(preview.frame_limit(50000), preview.MAX_FRAME_SIZE)
        self.assertEqual(preview.frame_limit(0), 1)

    def test_invalid_projection_input(self):
        factors, bias = preview.projection()
        for value in (np.zeros((1, 32, 2, 3)), np.zeros((0, 128, 2, 3)),
                      np.zeros((1, 128, 0, 3)), np.full((1, 128, 2, 3), np.nan)):
            with self.subTest(shape=value.shape), self.assertRaises(ValueError):
                preview.project(value, factors, bias)

    def test_atomic_writer_replaces_one_frame_and_drops_stale_or_failed_frame(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            writer = preview.PreviewWriter(root)
            writer.capture(1, 3, np.zeros((1, 128, 2, 3), np.float32))
            self.assertEqual(preview.read_preview(root, 1, 3).shape, (4, 6, 3))
            self.assertIsNone(preview.read_preview(root, 2, 3))
            self.assertIsNone(preview.read_preview(root, 1, 4))
            writer.capture(2, 3, np.ones((1, 128, 2, 3), np.float32))
            self.assertIsNone(preview.read_preview(root, 1, 3))
            self.assertEqual([p.name for p in root.iterdir()], ['preview.npz'])
            with self.assertLogs(level='WARNING') as records:
                writer.capture(3, 3, np.full((1, 128, 2, 3), np.nan))
                writer.capture(3, 3, np.zeros((1, 4, 2, 3)))
            self.assertEqual(len(records.output), 1)
            self.assertIsNone(preview.read_preview(root, 3, 3))

    def test_reader_rejects_bad_pixels_and_oversized_payload(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for pixels in (np.zeros((2, 3, 3), np.float32),
                           np.zeros((2, 3, 4), np.uint8), np.zeros((0, 3, 3), np.uint8)):
                np.savez(root / 'preview.npz', step=1, total=2, pixels=pixels)
                with self.assertRaises(ValueError):
                    preview.read_preview(root, 1, 2)
            with (root / 'preview.npz').open('wb') as stream:
                stream.truncate(preview.MAX_FRAME_SIZE ** 2 * 3 + 4097)
            with self.assertRaisesRegex(ValueError, 'Oversized'):
                preview.read_preview(root, 1, 2)

    def test_bridge_matching_frame_one_use_and_native_tuple(self):
        bar = Progress()
        bridge = preview.PreviewBridge(bar, 320)
        bridge.capture(1, 3, np.full((2, 4, 3), 123, np.uint8))
        bridge.update(1, 3)
        self.assertEqual(bar.calls[0][:2], (1, 3))
        fmt, image, size = bar.calls[0][2]
        self.assertEqual((fmt, image.mode, image.size, size), ('JPEG', 'RGB', (4, 2), 320))
        bridge.update(2, 3)
        self.assertEqual(bar.calls[-1], (2, 3, None))
        bridge.capture(2, 3, np.zeros((2, 4, 3), np.uint8))
        bridge.update(3, 3)
        self.assertEqual(bar.calls[-1], (3, 3, None))
        self.assertIsNone(bridge.frame)


class SamplingAndRoutingTests(unittest.TestCase):
    def test_actual_sampling_loop_cfg1_cfg3_preview_is_observational(self):
        namespace = {'np': np, 'mx': MX, 'Recipe': types.SimpleNamespace,
                     'math': math, '__package__': PREFIX + '.moss_native'}
        extracted(SUITE / 'moss_native/sampling.py', {'sample'}, namespace)
        sample = namespace['sample']
        curve = np.array([1., .6, .2, 0.], np.float32)
        noise = np.random.default_rng(42).normal(size=(2, 128, 2, 3)).astype(np.float32)
        for cfg in (1., 3.):
            with self.subTest(cfg=cfg):
                outputs, call_sets = [], []
                for enabled in (False, True):
                    calls, frames, progress, timeline = [], [], [], []
                    def model(latent, t, context, mask, **kwargs):
                        velocity = latent * np.float32(.125) + np.float32(context)
                        calls.append((latent.copy(), velocity.copy(), kwargs))
                        return velocity
                    def record_progress(step, total):
                        progress.append((step, total)); timeline.append(('progress', step))
                    def record_frame(step, total, x0):
                        frames.append((step, total, x0.copy())); timeline.append(('preview', step))
                    with packages():
                        # Default execution_contract='hf' intentionally retains
                        # the original preview equation and negative block22.
                        result = sample(model, noise, (.2, None), (-.1, None),
                            types.SimpleNamespace(cfg=cfg, skip_layer=22), curve=curve,
                            callback=record_progress, preview_callback=record_frame if enabled else None)
                    outputs.append(result); call_sets.append(calls)
                    self.assertEqual(progress, [(1, 3), (2, 3), (3, 3)])
                    if enabled:
                        self.assertEqual(len(frames), 3)
                        self.assertEqual(timeline, [(kind, step) for step in (1, 2, 3)
                            for kind in ('preview', 'progress')])
                        for i, (step, total, x0) in enumerate(frames):
                            offset = i * (2 if cfg != 1 else 1)
                            old, cond, _ = calls[offset]
                            pred = cond
                            if cfg != 1:
                                uncond = calls[offset + 1][1]
                                pred = uncond + cfg * (cond - uncond)
                                self.assertEqual(calls[offset + 1][2], {'skip_layers': (22,)})
                            expected = old[:1] - curve[i] * pred[:1]
                            self.assertEqual((step, total, x0.shape), (i + 1, 3, (1, 128, 2, 3)))
                            np.testing.assert_array_equal(x0, expected)
                        np.testing.assert_array_equal(frames[-1][2], result[:1])
                    else:
                        self.assertEqual(frames, [])
                np.testing.assert_array_equal(outputs[0], outputs[1])
                self.assertEqual(len(call_sets[0]), 3 if cfg == 1 else 6)
                self.assertEqual(len(call_sets[0]), len(call_sets[1]))
                for off, on in zip(*call_sets):
                    np.testing.assert_array_equal(off[0], on[0])
                    np.testing.assert_array_equal(off[1], on[1])

    def test_moss_node_wires_frames_lazily_and_keeps_final_decode(self):
        bars, requests = [], []
        curve = np.array([1., .5, 0.], np.float32)
        features = np.arange(2 * 256, dtype=np.float32).reshape(2, 1, 256)
        rope = np.arange(8 * 128, dtype=np.float32).reshape(1, 8, 128)
        derived = mock.Mock(return_value=({'timestep_features': features,
            'positive_rotary_sin_cos': rope}, 'float16'))
        precision = mock.Mock(return_value='bf16')
        schedule = mock.Mock(return_value=curve)
        def bar(steps):
            value = Progress(steps); bars.append(value); return value
        def run(request, arrays, interrupt, progress, **kwargs):
            requests.append((request.copy(), kwargs.copy()))
            self.assertNotIn('negative', arrays)
            self.assertNotIn('negative_rotary_sin_cos', arrays)
            self.assertEqual(request['execution_contract'], EXECUTION_CONTRACT)
            self.assertEqual(request['precision'], 'bf16')
            self.assertEqual(request['lora_temporary_dtype'], 'float16')
            np.testing.assert_array_equal(arrays['curve'], curve)
            np.testing.assert_array_equal(arrays['timestep_features'], features)
            np.testing.assert_array_equal(arrays['positive_rotary_sin_cos'], rope)
            for step in (1, 2):
                if 'preview' in kwargs:
                    kwargs['preview'](step, 2, np.full((4, 6, 3), step, np.uint8))
                progress(step, 2)
            return {'latent': np.full((1, 128, 2, 3), .25, np.float32)}
        management = module('comfy.model_management', unload_all_models=lambda: None,
            throw_exception_if_processing_interrupted=lambda: None)
        utils = module('comfy.utils', ProgressBar=bar)
        comfy = module('comfy', __path__=[], model_management=management, utils=utils)
        entries = {
            'comfy': comfy, 'comfy.model_management': management, 'comfy.utils': utils,
            'latent_preview': module('latent_preview', MAX_PREVIEW_RESOLUTION=256),
            PREFIX + '.nodes': module('nodes', MEMORY_CACHE_POLICY={'mode': 'balanced'}),
            PREFIX + '.moss_native.lora': module('lora', inspect_adapter=mock.Mock()),
            PREFIX + '.moss_native.sampling': module('sampling', Recipe=types.SimpleNamespace,
                sigmas=lambda _: np.array([1., .5, 0.], np.float32)),
            PREFIX + '.moss_native.comfy_inputs': module('comfy_inputs',
                EXECUTION_CONTRACT=EXECUTION_CONTRACT, derived_inputs=derived,
                model_precision=precision, sampling_curve=schedule),
            PREFIX + '.moss_native.backend': module('backend', run=run),
        }
        decoder = mock.Mock(return_value='final image')
        ns = dict(__package__=PREFIX, np=np, mx=MX, torch=torch, math=math, FAMILY='moss-image',
            verify=lambda *a: None, resolve_vae=lambda *a: None,
            canvas_shape=lambda _: (1, 128, 2, 3), as_mlx=np.asarray,
            seeded_noise=lambda *a: np.zeros((1, 128, 2, 3), np.float32),
            encode_conditions=lambda *a: [(np.zeros((1, 2, 4), np.float32), np.ones((1, 2), bool))],
            release_memory=lambda: None, vae_execute=decoder)
        extracted(SUITE / 'moss_nodes.py', {'sample'}, ns)
        results = []
        for enabled in (False, True):
            with self.subTest(preview=enabled), packages(entries):
                original_import = builtins.__import__
                def guarded_import(name, *args, **kwargs):
                    if not enabled and name in ('moss_native.preview', 'latent_preview'):
                        raise AssertionError('Preview imported on disabled parent path')
                    return original_import(name, *args, **kwargs)
                with mock.patch('builtins.__import__', side_effect=guarded_import):
                    image, latent = ns['sample']({'path': 'tiny'}, {}, {}, {}, {'samples': np.zeros((1,4,4,6), np.float32)}, 42, 2, 1.,
                        'euler', 'simple', preview=enabled)
                results.append(latent['samples'].numpy())
                self.assertEqual(image, 'final image')
                precision.assert_called_with('tiny')
                schedule.assert_called_with('simple', 2)
                self.assertEqual(derived.call_args.args[1:], ((1, 128, 2, 3), {'positive': 2}))
                np.testing.assert_array_equal(derived.call_args.args[0], curve)
                self.assertIs(decoder.call_args.args[1], latent)
                request, options = requests[-1]
                self.assertEqual('preview' in request, enabled)
                self.assertEqual('preview' in options, enabled)
                self.assertEqual([call[:2] for call in bars[-1].calls], [(1, 2), (2, 2)])
                if enabled:
                    self.assertEqual(request['preview_size'], 256)
                    self.assertTrue(all(call[2][0] == 'JPEG' for call in bars[-1].calls))
                else:
                    self.assertTrue(all(len(call) == 2 for call in bars[-1].calls))
        self.assertEqual(decoder.call_count, 2)
        np.testing.assert_array_equal(*results)

    def test_worker_lazy_preview_and_preview_before_matching_progress(self):
        calls = []
        loader = mock.Mock(return_value=object())
        merger = mock.Mock()
        features = np.arange(256, dtype=np.float32).reshape(1, 1, 256)
        rope = np.arange(8 * 128, dtype=np.float32).reshape(1, 8, 128)
        def sample(model, noise, positive, negative, recipe, callback, curve, **kwargs):
            calls.append(kwargs)
            self.assertIs(model, loader.return_value)
            self.assertIsNone(negative)
            self.assertEqual(kwargs['execution_contract'], EXECUTION_CONTRACT)
            self.assertIsNone(kwargs['negative_rotary'])
            np.testing.assert_array_equal(kwargs['timestep_features'], features)
            np.testing.assert_array_equal(kwargs['positive_rotary'], rope)
            if 'preview_callback' in kwargs:
                kwargs['preview_callback'](1, 1, np.zeros((1, 128, 2, 3), np.float32))
                self.assertTrue((root / 'preview.npz').exists())
                self.assertFalse((root / 'progress.json').exists())
            callback(1, 1)
            return noise
        entries = {
            PREFIX + '.moss_native.model': module('model', load_transformer=loader),
            PREFIX + '.moss_native.lora': module('lora', merge_comfy_adapters=merger),
            PREFIX + '.moss_native.sampling': module('sampling', Recipe=types.SimpleNamespace, sample=sample),
        }
        versions = {'mlx': '0.32.2', 'mlx-vlm': '0.7.4', 'transformers': '5.14.0'}
        ns = dict(__package__=PREFIX + '.moss_native', Path=Path, json=json,
                  os=os, np=np, mx=MX, math=math, version=versions.__getitem__)
        extracted(SUITE / 'moss_native/worker.py', {'main'}, ns)
        for enabled in (False, True):
            with self.subTest(preview=enabled), tempfile.TemporaryDirectory() as temp, packages(entries):
                root = Path(temp)
                (root / 'request.json').write_text(json.dumps(dict(action='sample', path='tiny',
                    steps=1, cfg=1., loras=[{'path': 'adapter', 'identity': [1, 2, 3], 'strength_model': .5}],
                    preview=enabled, preview_size=4, precision='bf16',
                    execution_contract=EXECUTION_CONTRACT, lora_temporary_dtype='float16')))
                np.savez(root / 'input.npz', noise=np.zeros((1, 128, 2, 3), np.float32),
                    positive=np.zeros((1, 2, 4), np.float32), positive_mask=np.ones((1, 2), bool),
                    curve=np.array([1., 0.], np.float32), timestep_features=features,
                    positive_rotary_sin_cos=rope)
                original_import = builtins.__import__
                def guarded_import(name, *args, **kwargs):
                    if not enabled and name == 'preview':
                        raise AssertionError('Preview imported on disabled path')
                    return original_import(name, *args, **kwargs)
                with mock.patch('builtins.__import__', side_effect=guarded_import):
                    ns['main'](root)
                loader.assert_called_with('tiny', precision='bf16')
                merger.assert_called_with(loader.return_value,
                    [{'path': 'adapter', 'identity': (1, 2, 3), 'strength_model': .5}],
                    temporary_dtype='float16')
                self.assertEqual(json.loads((root / 'progress.json').read_text()), {'step': 1, 'total': 1})
                self.assertEqual((root / 'preview.npz').exists(), enabled)
                self.assertEqual('preview_callback' in calls[-1], enabled)
                with np.load(root / 'result.npz', allow_pickle=False) as result:
                    np.testing.assert_array_equal(result['latent'], np.zeros((1, 128, 2, 3), np.float32))
                if enabled:
                    self.assertEqual(preview.read_preview(root, 1, 1).shape, (3, 4, 3))

    def test_normal_ksampler_routes_existing_checkbox(self):
        tree = ast.parse((SUITE / 'nodes.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SDMLX_KSampler')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'sample')
        ns = dict(__package__=PREFIX, SDMLX_VERBOSE_LOGS=False,
            require_sdmlx_runtime_pairing=lambda *a, **k: None,
            require_family_sampler=lambda *a, **k: None,
            sdmlx_runtime_family=lambda value: value['type'],
            output_is_connected=lambda *a: True, speed_patch_override=lambda value, _: value)
        extracted(SUITE / 'png_prompt.py', {'sampler_outputs', 'image_with_prompt'}, ns)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(SUITE / 'nodes.py'), 'exec'), ns)
        target = mock.Mock(return_value=('image', 'latent'))
        with packages({PREFIX + '.moss_nodes': module('moss_nodes', sample=target)}):
            for enabled in (False, True):
                result = ns['sample'](None, {'type': 'moss-image'}, {}, {}, {}, {}, 42,
                    8, 1., 'euler', 'moss', False, 1., 'None', 1., 'off', enabled)
                self.assertEqual(result, ('image', 'latent'))
                self.assertIs(target.call_args.kwargs['preview'], enabled)


class BackendTransportTests(unittest.TestCase):
    def backend(self):
        return load_module(PREFIX + '.moss_native.backend', SUITE / 'moss_native/backend.py')

    def child_factory(self, source, roots, children):
        original = subprocess.Popen
        def launch(args, **kwargs):
            roots.append(Path(args[-1]))
            child = original([sys.executable, '-B', '-c', source, args[-1]], **kwargs)
            children.append(child)
            return child
        return launch

    def test_real_child_frames_stale_invalid_final_drain_and_one_progress_each(self):
        source = '''
import json, os, sys, time
from pathlib import Path
import numpy as np
root = Path(sys.argv[1])
def frame(step):
    with (root/'preview.tmp').open('wb') as stream:
        np.savez(stream, step=np.int64(step), total=np.int64(5),
                 pixels=np.full((2,3,3), step, np.uint8))
    os.replace(root/'preview.tmp', root/'preview.npz')
def progress(step):
    (root/'progress.tmp').write_text(json.dumps(dict(step=step, total=5)))
    os.replace(root/'progress.tmp', root/'progress.json')
def wait_ack(step):
    deadline = time.monotonic()+5
    while not (root/f'ack{step}').exists():
        if time.monotonic()>deadline: raise RuntimeError('Missing parent acknowledgement')
        time.sleep(.01)
frame(1); progress(1); wait_ack(1)
frame(3); progress(2); wait_ack(2)
progress(3); wait_ack(3)
(root/'preview.npz').write_bytes(b'invalid frame')
progress(4); wait_ack(4)
frame(5); progress(5)
np.savez(root/'result.npz', latent=np.array([42], np.float32))
'''
        roots, children, events, frames = [], [], [], []
        backend = self.backend()
        def progress(step, total):
            events.append((step, total))
            (roots[0] / f'ack{step}').touch()
        with packages(), mock.patch.object(backend.subprocess, 'Popen',
                side_effect=self.child_factory(source, roots, children)), self.assertLogs(level='WARNING') as logs:
            result = backend.run({'action': 'sample', 'preview': True}, {}, lambda: None, progress,
                preview=lambda step, total, pixels: frames.append((step, total, pixels.copy())))
        self.assertEqual(events, [(i, 5) for i in range(1, 6)])
        self.assertEqual([item[0] for item in frames], [1, 3, 5])
        self.assertEqual(len(logs.output), 1)
        for step, _, pixels in frames:
            self.assertTrue((pixels == step).all())
        np.testing.assert_array_equal(result['latent'], np.array([42], np.float32))
        self.assertTrue(all(child.poll() is not None for child in children))
        self.assertFalse(roots[0].exists())

    def test_cancellation_reaps_owned_child(self):
        backend = self.backend()
        roots, children = [], []
        with packages(), mock.patch.object(backend.subprocess, 'Popen',
                side_effect=self.child_factory('import time; time.sleep(20)', roots, children)):
            with self.assertRaisesRegex(InterruptedError, 'stop'):
                backend.run({'action': 'sample'}, {}, mock.Mock(side_effect=InterruptedError('stop')))
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].poll())
        self.assertFalse(roots[0].exists())

    def test_progress_exception_propagates_and_reaps_child(self):
        source = '''
import json, sys, time
from pathlib import Path
root=Path(sys.argv[1])
(root/'progress.json').write_text(json.dumps(dict(step=1,total=2)))
time.sleep(20)
'''
        backend = self.backend()
        roots, children = [], []
        with packages(), mock.patch.object(backend.subprocess, 'Popen',
                side_effect=self.child_factory(source, roots, children)):
            with self.assertRaisesRegex(InterruptedError, 'progress stop'):
                backend.run({'action': 'sample'}, {}, lambda: None,
                    mock.Mock(side_effect=InterruptedError('progress stop')))
        self.assertIsNotNone(children[0].poll())

    def test_worker_failure_is_not_an_optional_preview_failure(self):
        backend = self.backend()
        roots, children = [], []
        with packages(), mock.patch.object(backend.subprocess, 'Popen',
                side_effect=self.child_factory("import sys; print('real worker failure'); sys.exit(3)", roots, children)):
            with self.assertRaisesRegex(RuntimeError, 'real worker failure'):
                backend.run({'action': 'sample'}, {}, lambda: None,
                    lambda *a: None, preview=lambda *a: None)
        self.assertEqual(children[0].returncode, 3)


if __name__ == '__main__':
    unittest.main()
