"""Independent native-Comfy ER-SDE checks, using only tiny CPU arrays.

Run directly with the project's embedded Python. No Suite initializer, model
weights, GPU, server, M5 access or downloads are used. The pinned, verbatim
native definitions are a versioned test fixture, not production runtime code.
Set SDMLX_ER_SDE_REFERENCE to relocate that reference JSON. A missing bundled
fixture fails; only an intentionally absent external override skips. Full
model / image quality parity is outside these numerical checks.
"""
import ast
from contextlib import contextmanager
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch
import mlx.core as mx

mx.set_default_device(mx.cpu)
torch.set_default_device('cpu')
torch.set_num_threads(1)

SUITE = Path(os.environ.get('SDMLX_TEST_SUITE_ROOT', Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(SUITE))
REFERENCE = Path(os.environ.get('SDMLX_ER_SDE_REFERENCE',
    Path(__file__).resolve().parent / 'fixtures/moss_er_sde_native.json'))
REFERENCE_SHA256 = 'ae3cc4432b3bb599665dccd333b016a99ddaa20b9bda6826df7fb92a8cd2adb6'
PACKAGE = '_sdmlx_moss_er_sde_cpu'
package = types.ModuleType(PACKAGE)
package.__path__ = [str(SUITE / 'moss_native')]
sys.modules[PACKAGE] = package
sampling = importlib.import_module(PACKAGE + '.sampling')
inputs = importlib.import_module(PACKAGE + '.comfy_inputs')
CONTRACT = inputs.EXECUTION_CONTRACT


def value(array):
    return np.array(array.astype(mx.float32))


def extracted(path, name, namespace):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module([node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def native_modules(record):
    modules = {}
    for name in ('comfy', 'comfy.model_sampling', 'comfy.model_management',
                 'comfy.supported_models', 'comfy.samplers', 'comfy.k_diffusion',
                 'comfy.k_diffusion.sampling'):
        module = types.ModuleType(name)
        module.__path__ = []
        modules[name] = module
        if '.' in name:
            parent, child = name.rsplit('.', 1)
            setattr(modules[parent], child, module)
    modules['comfy.model_management'].get_torch_device = lambda: torch.device('cpu')
    modules['comfy.supported_models'].MOSSImage = types.SimpleNamespace(
        sampling_settings=record['moss_sampling_settings'])
    common = {'torch': torch, 'math': math, 'comfy': modules['comfy'],
              'trange': lambda n, disable=None: range(n),
              'utils': types.SimpleNamespace(append_dims=lambda x, n:
                  x.reshape(x.shape + (1,) * (n - x.ndim)))}
    for module_name, source_name in (
            ('comfy.model_sampling', 'comfy/model_sampling.py'),
            ('comfy.samplers', 'comfy/samplers.py'),
            ('comfy.k_diffusion.sampling', 'comfy/k_diffusion/sampling.py')):
        namespace = modules[module_name].__dict__
        namespace.update(common)
        code = record['files'][source_name]['definitions']
        exec(compile(code, source_name, 'exec'), namespace)
    return modules


class NativeFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not REFERENCE.is_file():
            if 'SDMLX_ER_SDE_REFERENCE' in os.environ:
                raise unittest.SkipTest('Explicit external ER-SDE reference override is unavailable')
            raise AssertionError('Bundled ER-SDE native reference fixture is missing')
        data = REFERENCE.read_bytes()
        if hashlib.sha256(data).hexdigest() != REFERENCE_SHA256:
            raise AssertionError('Native ER-SDE reference drift; inspect before updating its hash')
        cls.record = json.loads(data)
        cls.modules = native_modules(cls.record)
        cls.ms = cls.modules['comfy.model_sampling']
        cls.native = cls.modules['comfy.k_diffusion.sampling']
        cls.samplers = cls.modules['comfy.samplers']
        cls.flow = type('NativeMOSSFlow', (cls.ms.ModelSamplingDiscreteFlow, cls.ms.CONST), {})(
            types.SimpleNamespace(sampling_settings=cls.record['moss_sampling_settings']))

    @contextmanager
    def wired(self):
        with mock.patch.dict(sys.modules, self.modules):
            yield

    def curve(self, steps):
        return self.samplers.simple_scheduler(self.flow, steps).numpy()

    def prepared(self, steps):
        with self.wired():
            return inputs.prepare_er_sde(self.curve(steps))


class ERSDEArithmetic(NativeFixture):
    shape = (2, 128, 1, 1)

    def run_pair(self, steps, cfg=1., preview=True, noise_seed=42):
        raw_curve = self.curve(steps)
        curve, coeffs = self.prepared(steps)
        rng = np.random.default_rng(43)
        initial = rng.normal(size=self.shape).astype(np.float32)
        # Predetermined BF16 velocities isolate the integrator from model math.
        positive = torch.from_numpy(rng.normal(size=(steps,) + self.shape).astype(
            np.float32)).to(torch.bfloat16).float()
        negative = torch.from_numpy(rng.normal(size=(steps,) + self.shape).astype(
            np.float32)).to(torch.bfloat16).float()
        draw = self.native.default_noise_sampler(torch.empty(self.shape), seed=noise_seed)
        bank = np.stack([draw(None, None).numpy() for _ in range(steps - 1)]) if steps > 1 else np.empty(
            (0,) + self.shape, np.float32)
        native_in, native_preview, native_sigmas, native_calls = [], [], [], []
        state = {'step': 0, 'draw': 0}

        def denoiser(x, sigma, **extra_args):
            i = state['step']
            native_in.append(x.clone().numpy())
            native_sigmas.append(float(sigma[0]))
            def calc_batch(args):
                native_calls.append(args['conds'])
                pos = self.flow.calculate_denoised(sigma, positive[i], x)
                neg = self.flow.calculate_denoised(sigma, negative[i], x) if args['conds'][1] is not None else torch.zeros_like(pos)
                return [pos, neg]
            result = self.samplers.sampling_function(None, x, sigma, 'negative', 'positive', cfg,
                model_options={'sampler_calc_cond_batch_function': calc_batch})
            state['step'] += 1
            return result

        denoiser.inner_model = types.SimpleNamespace(model_patcher=types.SimpleNamespace(
            get_model_object=lambda name: self.flow))
        def noise_sampler(sigma, next_sigma):
            i = state['draw']; state['draw'] += 1
            np.testing.assert_array_equal([sigma.item(), next_sigma.item()], curve[i:i + 2])
            return torch.from_numpy(bank[i].copy())

        expected = self.native.sample_er_sde(denoiser, torch.from_numpy(initial.copy()),
            torch.from_numpy(raw_curve.copy()), extra_args={'seed': noise_seed}, disable=True,
            noise_sampler=noise_sampler,
            callback=lambda event: native_preview.append(event['denoised'][:1].clone().numpy()))
        self.assertEqual(state['draw'], steps - 1)
        actual_in, actual_preview, progress, calls = [], [], [], []
        features = np.arange(steps * self.shape[0] * 256, dtype=np.float32).reshape(
            steps, self.shape[0], 256)
        pos_rope, neg_rope = object(), object()
        state['step'] = -1
        def model(x, t, context, mask, **kwargs):
            self.assertIsInstance(x, mx.array, 'Integrator must retain an MLX latent')
            if context == 'positive':
                state['step'] += 1
                actual_in.append(value(x))
            i = state['step']
            calls.append((context, float(t), kwargs))
            self.assertIs(kwargs['rotary_sin_cos'], pos_rope if context == 'positive' else neg_rope)
            np.testing.assert_array_equal(kwargs['timestep_features'], features[i])
            if context == 'negative':
                self.assertEqual(kwargs['skip_layers'], ())
            source = positive if context == 'positive' else negative
            return mx.array(source[i].numpy()).astype(mx.bfloat16)

        actual = sampling.sample(model, mx.array(initial), ('positive', None),
            None if math.isclose(cfg, 1.) else ('negative', None),
            sampling.Recipe(steps=steps, cfg=cfg), curve=curve,
            sampler_name='er_sde', execution_contract=CONTRACT,
            er_sde_coefficients=coeffs, er_sde_noise=bank,
            timestep_features=features, positive_rotary=pos_rope,
            negative_rotary=None if math.isclose(cfg, 1.) else neg_rope,
            preview_callback=(lambda i, n, x: actual_preview.append(value(x))) if preview else None,
            callback=lambda i, n: progress.append((i, n)))
        # FP32 CPU arithmetic tolerance, fixed before observing the new port.
        # Per-step x comparisons prevent a terminal x0 assignment hiding faults.
        np.testing.assert_allclose(value(actual), expected.numpy(), rtol=3e-6, atol=3e-6)
        for got, wanted in zip(actual_in, native_in):
            np.testing.assert_allclose(got, wanted, rtol=3e-6, atol=3e-6)
        if preview:
            self.assertEqual(len(actual_preview), steps)
            for got, wanted in zip(actual_preview, native_preview):
                np.testing.assert_allclose(got, wanted, rtol=3e-6, atol=3e-6)
            np.testing.assert_array_equal(actual_preview[-1], value(actual)[:1])
        self.assertEqual(progress, [(i, steps) for i in range(1, steps + 1)])
        self.assertEqual(len(calls), steps * (1 if math.isclose(cfg, 1.) else 2))
        np.testing.assert_array_equal(native_sigmas, curve[:-1])
        np.testing.assert_array_equal([t for label, t, _ in calls if label == 'positive'],
                                      (curve[:-1] * np.float32(1000)).tolist())
        return value(actual)

    def test_orders_one_two_three_and_longer_curves_match_native_per_step(self):
        for steps in (1, 2, 3, 8, 25):
            with self.subTest(steps=steps):
                self.run_pair(steps)

    def test_cfg_and_near_one_follow_native_conditional_semantics(self):
        for cfg in (0., 2.5, 1. + 5e-10, 1. + 2e-9):
            with self.subTest(cfg=cfg):
                self.run_pair(8, cfg)

    def test_preview_is_observational(self):
        for cfg in (1., 2.5):
            with self.subTest(cfg=cfg):
                np.testing.assert_array_equal(self.run_pair(8, cfg, preview=True),
                                              self.run_pair(8, cfg, preview=False))

    def test_extra_noise_seed_changes_the_result_and_is_repeatable(self):
        a = self.run_pair(8, noise_seed=42)
        b = self.run_pair(8, noise_seed=43)
        np.testing.assert_array_equal(a, self.run_pair(8, noise_seed=42))
        self.assertTrue(np.any(a != b))

    def options(self, steps=3):
        curve, coeff = self.prepared(steps)
        return dict(curve=curve, execution_contract=CONTRACT, sampler_name='er_sde',
            er_sde_coefficients=coeff, er_sde_noise=np.zeros((steps - 1,) + self.shape, np.float32),
            timestep_features=np.zeros((steps, self.shape[0], 256), np.float32), positive_rotary=object())

    def test_missing_or_malformed_stream_fails_before_denoising(self):
        opts = self.options()
        changes = ({'er_sde_noise': None},
                   {'er_sde_noise': np.zeros((1,) + self.shape, np.float32)},
                   {'er_sde_noise': np.zeros((2,) + self.shape, np.float64)},
                   {'er_sde_coefficients': None},
                   {'er_sde_coefficients': np.zeros((3, 7), np.float32)},
                   {'er_sde_coefficients': np.full((3, 8), np.nan, np.float32)},
                   {'curve': self.curve(3)},
                   {'execution_contract': 'hf'})
        for changed in changes:
            with self.subTest(change=tuple(changed)):
                model = mock.Mock()
                with self.assertRaises((ValueError, TypeError)):
                    sampling.sample(model, mx.zeros(self.shape), (1, None), None,
                        sampling.Recipe(steps=3, cfg=1), **(opts | changed))
                model.assert_not_called()

    def test_nonfinite_noise_and_model_output_cannot_escape(self):
        opts = self.options()
        for name in ('noise', 'model'):
            with self.subTest(name=name):
                changed = dict(opts)
                if name == 'noise':
                    changed['er_sde_noise'] = np.full((2,) + self.shape, np.nan, np.float32)
                def model(*args, **kwargs):
                    return mx.full(self.shape, float('inf') if name == 'model' else .1)
                with self.assertRaises((ValueError, FloatingPointError)):
                    sampling.sample(model, mx.zeros(self.shape), (1, None), None,
                        sampling.Recipe(steps=3, cfg=1), **changed)

    def test_cancellation_precedes_model_and_noise_consumption(self):
        model = mock.Mock()
        with self.assertRaisesRegex(RuntimeError, 'cancelled'):
            sampling.sample(model, mx.zeros(self.shape), (1, None), None,
                sampling.Recipe(steps=3, cfg=1), **self.options(),
                cancelled=mock.Mock(side_effect=RuntimeError('cancelled')))
        model.assert_not_called()


class HostAndNoiseContract(NativeFixture):
    def test_reference_fixture_is_verbatim_and_matches_pinned_source(self):
        root = SUITE.parent / 'handoffs/2026-11-20-moss-comfy-parity/dit-reference'
        self.assertEqual(self.record['moss_sampling_settings'], {'shift': 5., 'multiplier': 1.})
        for relative, entry in self.record['files'].items():
            with self.subTest(source=relative):
                self.assertEqual(hashlib.sha256(entry['definitions'].encode()).hexdigest(),
                                 entry['definitions_sha256'])
                if (root / relative).is_file():
                    original = (root / relative).read_bytes()
                    self.assertEqual(hashlib.sha256(original).hexdigest(), entry['source_sha256'])
                    ast_original = ast.parse(original)
                    ast_fixture = ast.parse(entry['definitions'])
                    for node in ast_fixture.body:
                        source = next(n for n in ast_original.body if getattr(n, 'name', '') == node.name)
                        self.assertEqual(ast.dump(node), ast.dump(source))

    def test_first_sigma_is_native_flow_offset_without_scaling_initial_noise(self):
        for steps in (1, 2, 3, 8, 25):
            with self.subTest(steps=steps):
                raw = self.curve(steps)
                old = raw.copy()
                actual, coeff = self.prepared(steps)
                expected = self.native.offset_first_sigma_for_snr(torch.from_numpy(raw.copy()), self.flow).numpy()
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(raw, old)
                self.assertLess(actual[0], 1.)
                self.assertEqual(actual.dtype, np.float32)
                self.assertEqual(coeff.shape, (steps, 8))
                self.assertEqual(coeff.dtype, np.float32)
                self.assertTrue(np.isfinite(coeff).all())
                np.testing.assert_array_equal(coeff[-1], np.zeros(8, np.float32))

    def test_sigma_duplicates_are_rejected_only_for_er_sde(self):
        with self.wired():
            with self.assertRaises(ValueError):
                inputs.prepare_er_sde(np.array([1, 1, .5, 0], np.float32))
        # The validated Euler behavior permits repeated positive sigmas.
        result = sampling.sample(lambda *args, **kw: mx.ones((1, 128, 1, 1)),
            mx.zeros((1, 128, 1, 1)), (1, None), None, sampling.Recipe(cfg=1),
            curve=np.array([1, 1, .5, 0], np.float32), execution_contract=CONTRACT,
            timestep_features=np.zeros((3, 1, 256), np.float32), positive_rotary=object())
        np.testing.assert_array_equal(value(result), np.full((1, 128, 1, 1), -1., np.float32))

    def test_invalid_raw_curves_fail_before_host_execution(self):
        for curve in ([1], [1, 0, 0], [1.1, .5, 0], [1, .5, .6, 0], [1, float('nan'), 0]):
            with self.subTest(curve=curve), self.wired(), self.assertRaises(ValueError):
                inputs.prepare_er_sde(np.array(curve, np.float32))

    def test_memmap_draws_equal_native_cpu_generator_and_preserve_global_rng(self):
        shape = (2, 128, 1, 1)
        curve, _ = self.prepared(8)
        for seed in (0, 42, 1234):
            with self.subTest(seed=seed), tempfile.TemporaryDirectory() as temp, self.wired():
                state = torch.random.get_rng_state().clone()
                inputs.write_er_sde_noise(Path(temp), shape, seed, curve, mock.Mock())
                self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
                bank = np.load(Path(temp) / 'er_sde_noise.npy', mmap_mode='r', allow_pickle=False)
                self.assertIsInstance(bank, np.memmap)
                self.assertEqual(bank.shape, (7,) + shape)
                self.assertEqual(bank.dtype, np.float32)
                draw = self.native.default_noise_sampler(torch.empty(shape), seed=seed)
                for row in bank:
                    np.testing.assert_array_equal(row, draw(None, None).numpy())
                # Native CPU adds1; host must not pre-add another1 or reseed global state.
                expected_first = torch.randn(shape, generator=torch.Generator().manual_seed(seed + 1))
                np.testing.assert_array_equal(bank[0], expected_first.numpy())
                del bank

    def test_one_step_writes_readable_empty_noise_stream_without_rng(self):
        curve, _ = self.prepared(1)
        with tempfile.TemporaryDirectory() as temp, self.wired(), \
             mock.patch.object(self.native, 'default_noise_sampler', side_effect=AssertionError('no draw needed')):
            inputs.write_er_sde_noise(Path(temp), (1, 128, 1, 1), 42, curve, mock.Mock())
            bank = np.load(Path(temp) / 'er_sde_noise.npy', mmap_mode='r', allow_pickle=False)
            self.assertEqual(bank.shape, (0, 1, 128, 1, 1))
            self.assertEqual(bank.dtype, np.float32)

    def test_noise_stream_generation_is_interruptible(self):
        curve, _ = self.prepared(8)
        with tempfile.TemporaryDirectory() as temp, self.wired():
            interrupt = mock.Mock(side_effect=[None, None, RuntimeError('cancelled')])
            with self.assertRaisesRegex(RuntimeError, 'cancelled'):
                inputs.write_er_sde_noise(Path(temp), (1, 128, 1, 1), 42, curve, interrupt)


class DispatchContract(NativeFixture):
    def fake_package(self):
        name = '_moss_er_sde_route_cpu'
        modules = {}
        for suffix in ('', '.moss_native', '.nodes', '.moss_native.backend',
                       '.moss_native.lora', '.moss_native.model', '.qwen21_prompt'):
            module = types.ModuleType(name + suffix)
            module.__path__ = []
            modules[name + suffix] = module
        modules[name].__path__ = [str(SUITE)]
        modules[name + '.moss_native.sampling'] = sampling
        modules[name + '.moss_native.comfy_inputs'] = inputs
        modules[name + '.nodes'].MEMORY_CACHE_POLICY = {'mode': 'normal'}
        modules[name + '.moss_native.lora'].inspect_adapter = mock.Mock()
        modules[name + '.moss_native.lora'].merge_comfy_adapters = mock.Mock()
        modules[name + '.moss_native.model'].load_transformer = mock.Mock(return_value=object())
        return name, modules

    def test_parent_derives_features_after_sigma_offset_and_writes_native_noise(self):
        name, modules = self.fake_package()
        shape = (1, 128, 1, 1)
        initial = np.arange(128, dtype=np.float32).reshape(shape) / np.float32(100)
        adjusted, coefficients = self.prepared(3)
        derived_calls = []
        def derive(curve, actual_shape, lengths):
            derived_calls.append(curve.copy())
            np.testing.assert_array_equal(curve, adjusted)
            self.assertEqual(actual_shape, shape)
            return {'timestep_features': np.zeros((3, 1, 256), np.float32),
                    'positive_rotary_sin_cos': np.zeros((1, 4, 128), np.float32)}, 'float16'
        def run(request, arrays, interrupt, progress, **options):
            self.assertEqual(request['sampler_name'], 'er_sde')
            self.assertEqual(request['precision'], 'bf16')
            np.testing.assert_array_equal(arrays['curve'], adjusted)
            np.testing.assert_array_equal(arrays['er_sde_coefficients'], coefficients)
            np.testing.assert_array_equal(arrays['noise'], initial)
            with tempfile.TemporaryDirectory() as temp:
                options['prepare_inputs'](Path(temp))
                bank = np.load(Path(temp) / 'er_sde_noise.npy', allow_pickle=False)
                draw = self.native.default_noise_sampler(torch.empty(shape), seed=42)
                for row in bank:
                    np.testing.assert_array_equal(row, draw(None, None).numpy())
            return {'latent': np.zeros(shape, np.float32)}
        modules[name + '.moss_native.backend'].run = mock.Mock(side_effect=run)
        function = extracted(SUITE / 'moss_nodes.py', 'sample', {
            '__package__': name, 'math': math, 'np': np, 'mx': mx, 'torch': torch,
            'FAMILY': 'moss-image', 'verify': mock.Mock(), 'resolve_vae': mock.Mock(),
            'canvas_shape': lambda latent: shape, 'as_mlx': mx.array,
            'seeded_noise': lambda *args: mx.array(initial),
            'encode_conditions': lambda *args: [(mx.zeros((1, 3, 2)), np.ones((1, 3), bool))],
            'release_memory': mock.Mock(), 'vae_execute': mock.Mock(side_effect=AssertionError('decode off'))})
        utils = types.ModuleType('comfy.utils')
        utils.ProgressBar = lambda total: types.SimpleNamespace(update_absolute=mock.Mock())
        mm = self.modules['comfy.model_management']
        with self.wired(), mock.patch.dict(sys.modules, modules | {'comfy.utils': utils}), \
             mock.patch.object(self.modules['comfy'], 'utils', utils, create=True), \
             mock.patch.object(mm, 'unload_all_models', mock.Mock(), create=True), \
             mock.patch.object(mm, 'throw_exception_if_processing_interrupted', mock.Mock(), create=True), \
             mock.patch.object(inputs, 'derived_inputs', side_effect=derive), \
             mock.patch.object(inputs, 'model_precision', return_value='bf16'):
            image, latent = function({'path': 'unopened-model'}, {}, {}, {}, {'samples': np.zeros((1, 4, 2, 2), np.float32)},
                42, 3, 1., 'er_sde', 'simple', decode=False)
        self.assertIsNone(image)
        self.assertEqual(latent['samples'].shape, shape)
        self.assertEqual(len(derived_calls), 1)
        modules[name + '.moss_native.backend'].run.assert_called_once()

    def test_worker_reads_memmap_including_empty_stream_and_passes_coefficients(self):
        name, modules = self.fake_package()
        versions = {'mlx': '0.32.2', 'mlx-vlm': '0.7.4', 'transformers': '5.14.0'}
        function = extracted(SUITE / 'moss_native/worker.py', 'main', {
            '__package__': name + '.moss_native', 'Path': Path, 'json': json,
            'math': math, 'np': np, 'mx': mx, 'os': os, 'version': versions.__getitem__})
        shape = (1, 128, 1, 1)
        for steps in (1, 3):
            with self.subTest(steps=steps), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                curve, coeff = self.prepared(steps)
                bank = np.zeros((steps - 1,) + shape, np.float32)
                np.save(root / 'er_sde_noise.npy', bank)
                np.savez(root / 'input.npz', noise=np.zeros(shape, np.float32), curve=curve,
                    er_sde_coefficients=coeff, positive=np.zeros((1, 3, 2), np.float32),
                    positive_mask=np.ones((1, 3), bool), timestep_features=np.zeros((steps, 1, 256), np.float32),
                    positive_rotary_sin_cos=np.zeros((1, 4, 128), np.float32))
                (root / 'request.json').write_text(json.dumps({'action': 'sample',
                    'execution_contract': CONTRACT, 'sampler_name': 'er_sde', 'path': 'unopened-model',
                    'precision': 'fp32', 'loras': [], 'lora_temporary_dtype': 'float16',
                    'steps': steps, 'cfg': 1.}))
                def execute(model, noise, positive, negative, recipe, **kwargs):
                    self.assertEqual(kwargs['sampler_name'], 'er_sde')
                    self.assertIsInstance(kwargs['er_sde_noise'], np.memmap)
                    np.testing.assert_array_equal(kwargs['er_sde_noise'], bank)
                    np.testing.assert_array_equal(kwargs['er_sde_coefficients'], coeff)
                    self.assertIsNone(negative)
                    kwargs['callback'](steps, steps)
                    return mx.zeros(shape)
                with mock.patch.dict(sys.modules, modules), mock.patch.object(sampling, 'sample', side_effect=execute) as sample:
                    function(root)
                sample.assert_called_once()
                with np.load(root / 'result.npz', allow_pickle=False) as result:
                    np.testing.assert_array_equal(result['latent'], np.zeros(shape, np.float32))
                self.assertEqual(json.loads((root / 'progress.json').read_text()), {'step': steps, 'total': steps})

    def test_generic_sampler_menus_keep_default_without_family_policy(self):
        source = ast.parse((SUITE / 'nodes.py').read_text())
        sampler_assignment = next(n for n in source.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == 'SAMPLERS' for t in n.targets))
        samplers = ast.literal_eval(sampler_assignment.value)
        self.assertIn('er_sde', samplers)
        self.assertIn('res_multistep', samplers)
        namespace = {'SAMPLERS': samplers, 'SCHEDULERS': ['simple'], 'SEED_MAX': 2**64 - 1,
                     'speed_patch_options': lambda: ['None'], 'SPEED_PATCH_NONE': 'None',
                     'SDMLX_VERBOSE_LOGS': False, 'require_sdmlx_runtime_pairing': mock.Mock(),
                     'sdmlx_runtime_family': lambda model: model}
        namespace['speed_patch_families'] = lambda: {}
        namespace['speed_patch_widget'] = extracted(SUITE / 'nodes.py', 'speed_patch_widget', namespace)
        for class_name in ('SDMLX_KSampler', 'SDMLX_KSamplerAdvanced'):
            definition = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == class_name)
            methods = [n for n in definition.body if isinstance(n, ast.FunctionDef)
                       and n.name in ('INPUT_TYPES', 'sample')]
            node = ast.ClassDef(name=class_name, bases=[], keywords=[], body=methods, decorator_list=[])
            exec(compile(ast.fix_missing_locations(ast.Module([node], type_ignores=[])), 'nodes.py', 'exec'), namespace)
        standard = namespace['SDMLX_KSampler']
        self.assertEqual(standard.INPUT_TYPES()['required']['sampler_name'][0], samplers)
        self.assertEqual(standard.INPUT_TYPES()['required']['sampler_name'][1]['default'], 'euler')
        self.assertEqual(namespace['SDMLX_KSamplerAdvanced'].INPUT_TYPES()['required']['sampler_name'][0], samplers)
        self.assertNotIn('only for MOSS', ast.get_source_segment((SUITE / 'nodes.py').read_text(),
            next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'SDMLX_KSampler')))

    def test_prepare_cancellation_cleans_temporary_files_before_worker_spawn(self):
        name, modules = self.fake_package()
        modules[name + '.qwen21_prompt'].ensure_python = lambda: 'unused-python'
        process = types.SimpleNamespace(Popen=mock.Mock(side_effect=AssertionError('must not spawn')))
        function = extracted(SUITE / 'moss_native/backend.py', 'run', {
            '__package__': name + '.moss_native', '__file__': str(SUITE / 'moss_native/backend.py'),
            'Path': Path, 'tempfile': tempfile, 'json': json, 'np': np, 'os': os, 'subprocess': process})
        for failing_stage in ('prepare', 'after-prepare'):
            roots = []
            def prepare(root):
                roots.append(root)
                (root / 'partial-stream.npy').write_bytes(b'partial')
                if failing_stage == 'prepare':
                    raise RuntimeError('cancelled')
            interrupt = mock.Mock(side_effect=[None, RuntimeError('cancelled')])
            with self.subTest(stage=failing_stage), mock.patch.dict(sys.modules, modules), \
                 self.assertRaisesRegex(RuntimeError, 'cancelled'):
                function({'action': 'sample'}, {'noise': np.zeros((1,), np.float32)},
                    interrupt, prepare_inputs=prepare)
            self.assertEqual(len(roots), 1)
            self.assertFalse(roots[0].exists())
        process.Popen.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
