"""Tiny independent native-Comfy solver oracles. CPU only; no model weights.

Fixture definitions are verbatim pinned Comfy source. The production plan and
stepper are imported without executing the Suite initializer. Full-model or
MPS parity is not implied by these arithmetic/transport checks.
"""
from contextlib import contextmanager
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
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
REFERENCE = Path(__file__).resolve().parent / 'fixtures/native_samplers_comfy.json'
REFERENCE_SHA256 = '38f4728f4c535e2ea37a97c62e505e8cb8f53d34c820368b236f8c975ae5c28c'
PACKAGE = '_sdmlx_native_samplers_cpu'
package = types.ModuleType(PACKAGE)
package.__path__ = [str(SUITE)]
sys.modules[PACKAGE] = package
host = importlib.import_module(PACKAGE + '.native_samplers.host')
mlx_solver = importlib.import_module(PACKAGE + '.native_samplers.mlx')


def load_reference():
    raw = REFERENCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != REFERENCE_SHA256:
        raise AssertionError('Pinned native sampler fixture drift')
    record = json.loads(raw)
    for file in record['files'].values():
        if hashlib.sha256(file['definitions'].encode()).hexdigest() != file['definitions_sha256']:
            raise AssertionError('Native function definition drift')
    return record


def native_modules(record):
    """Reusable exact-source oracle namespace for family integration tests."""
    modules = {}
    for name in ('comfy', 'comfy.model_sampling', 'comfy.model_management',
                 'comfy.model_patcher', 'comfy.k_diffusion',
                 'comfy.k_diffusion.sampling', 'comfy.samplers'):
        module = types.ModuleType(name)
        module.__path__ = []
        modules[name] = module
        if '.' in name:
            parent, child = name.rsplit('.', 1)
            setattr(modules[parent], child, module)
    modules['comfy.model_management'].get_torch_device = lambda: torch.device('cpu')
    common = {'torch': torch, 'math': math, 'comfy': modules['comfy'],
              'trange': lambda n, disable=None: range(n), 'detail': lambda *a, **k: None,
              'utils': types.SimpleNamespace(append_dims=lambda x, n:
                  x.reshape(x.shape + (1,) * (n - x.ndim)))}
    for module_name, source_name in (
            ('comfy.model_sampling', 'comfy/model_sampling.py'),
            ('comfy.k_diffusion.sampling', 'comfy/k_diffusion/sampling.py'),
            ('comfy.samplers', 'comfy/samplers.py')):
        namespace = modules[module_name].__dict__
        namespace.update(common)
        exec(compile(record['files'][source_name]['definitions'], source_name, 'exec'), namespace)
    return modules


def as_numpy(value):
    return np.array(value.astype(mx.float32))


class NativeFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules = native_modules(load_reference())
        cls.ms = cls.modules['comfy.model_sampling']
        cls.native = cls.modules['comfy.k_diffusion.sampling']
        cls.samplers = cls.modules['comfy.samplers']

    @contextmanager
    def wired(self):
        with mock.patch.dict(sys.modules, self.modules):
            yield

    def flow(self, shift=1., noise_scale=1., flux=False):
        base = self.ms.ModelSamplingFlux if flux else self.ms.ModelSamplingDiscreteFlow
        result = type('NativeFlow', (base, self.ms.CONST), {})(types.SimpleNamespace(
            sampling_settings={'shift': shift, 'noise_scale': noise_scale}))
        result.noise_scale = noise_scale
        return result

    def eps(self, edm=False):
        result = (self.ms.EDM if edm else self.ms.EPS)()
        result.sigma_data = 1.
        return result

    def plan(self, name, curve, model_sampling, s_noise=1.):
        with self.wired():
            return host.prepare_plan(name, curve, model_sampling, device='cpu', s_noise=s_noise)


class GenericArithmetic(NativeFixture):
    shape = (2, 3, 2, 3)

    def pair(self, name, curve, model_sampling, *, s_noise=1., seed=19):
        curve = np.array(curve, np.float32)
        plan = self.plan(name, curve, model_sampling, s_noise)
        solver = mlx_solver.Stepper(plan)
        initial = np.random.default_rng(42).normal(size=self.shape).astype(np.float32)
        draws = np.random.default_rng(seed).normal(size=(len(curve) - 1,) + self.shape).astype(np.float32)
        state, events = {'draws': 0}, []

        def model(x, sigma, **kwargs):
            # An x-dependent nonlinear predictor reveals intermediate-state
            # errors even when the terminal branch assigns denoised directly.
            return (x * .17 + x.square() * .013 + sigma.reshape(-1, 1, 1, 1) * .07).tanh()
        model.inner_model = types.SimpleNamespace(model_patcher=types.SimpleNamespace(
            get_model_object=lambda _: model_sampling))

        def noise(sigma, next_sigma):
            index = state['draws']
            state['draws'] += 1
            return torch.from_numpy(draws[index].copy())

        native = getattr(self.native, 'sample_' + name)
        expected = native(model, torch.from_numpy(initial.copy()), torch.from_numpy(curve.copy()),
            extra_args={'seed': seed}, s_noise=s_noise, noise_sampler=noise, disable=True,
            callback=lambda e: events.append({k: v.clone().numpy() if isinstance(v, torch.Tensor) else v
                                              for k, v in e.items()}))
        x = mx.array(initial)
        consumed = 0
        for i in range(len(curve) - 1):
            np.testing.assert_allclose(as_numpy(x), events[i]['x'], rtol=3e-6, atol=3e-6)
            self.assertEqual(float(plan['sigmas'][i]), float(events[i]['sigma']))
            # The predictor intentionally uses the same CPU math on both sides
            # so only integrator differences enter this test.
            denoised = model(torch.from_numpy(as_numpy(x)), torch.full((self.shape[0],),
                float(plan['sigmas'][i]))).numpy()
            np.testing.assert_allclose(denoised, events[i]['denoised'], rtol=3e-6, atol=3e-6)
            draw = None
            if solver.needs_noise(i):
                draw = draws[consumed]
                consumed += 1
            x = solver.step(i, x, mx.array(denoised), noise=draw)
            self.assertIsInstance(x, mx.array)
            self.assertEqual(x.dtype, mx.float32)
        self.assertEqual(consumed, state['draws'])
        self.assertEqual(len(events), len(curve) - 1)
        np.testing.assert_allclose(as_numpy(x), expected.numpy(), rtol=3e-6, atol=3e-6)
        return as_numpy(x), plan, events, consumed

    def test_flow_stages_full_partial_and_positive_terminal(self):
        curves = ([1, 0], [1, .4, 0], [1, .7, .3, 0],
                  [1, .81, .57, .29, .11, 0], [.82, .65, .39, .13, 0],
                  [.92, .73, .41, .19])
        for name in ('er_sde', 'res_multistep'):
            for shift, flux in ((1., False), (3., False), (1.15, True)):
                for curve in curves:
                    with self.subTest(name=name, shift=shift, flux=flux, curve=curve):
                        self.pair(name, curve, self.flow(shift, flux=flux))

    def test_eps_and_edm_allow_sigmas_above_one(self):
        for name in ('er_sde', 'res_multistep'):
            for edm in (False, True):
                for curve in ([14.6, 0], [14.6, 5.2, 2.7, .91, .08, 0],
                              [3.7, 2.2, .91, .4]):
                    with self.subTest(name=name, edm=edm, curve=curve):
                        self.pair(name, curve, self.eps(edm))

    def test_noise_scale_nonunit_zero_and_negative_follow_native(self):
        for name in ('er_sde', 'res_multistep'):
            for model_scale, s_noise in ((1.7, .6), (1., 0.), (0., 1.), (1., -1.)):
                with self.subTest(name=name, model_scale=model_scale, s_noise=s_noise):
                    self.pair(name, [.9, .7, .4, .1], self.flow(noise_scale=model_scale), s_noise=s_noise)

    def test_res_is_seed_independent_and_er_consumes_positive_terminal(self):
        curve = [.9, .7, .4, .1]
        a, _, _, count = self.pair('res_multistep', curve, self.flow(), seed=1)
        b, _, _, other = self.pair('res_multistep', curve, self.flow(), seed=2)
        np.testing.assert_array_equal(a, b)
        self.assertEqual((count, other), (0, 0))
        a, _, _, count = self.pair('er_sde', curve, self.flow(), seed=1)
        b, _, _, _ = self.pair('er_sde', curve, self.flow(), seed=2)
        self.assertEqual(count, 3)
        self.assertFalse(np.array_equal(a, b))

    def test_terminal_res_keeps_euler_rounding_and_er_assigns_x0(self):
        initial = mx.array([1e8, -1e8, 3.25])
        denoised = mx.array([.1, -.1, .2])
        res = mlx_solver.Stepper(self.plan('res_multistep', [.5, 0], self.eps()))
        er = mlx_solver.Stepper(self.plan('er_sde', [.5, 0], self.eps()))
        expected = torch.from_numpy(as_numpy(initial))
        x0 = torch.from_numpy(as_numpy(denoised))
        expected = expected + ((expected - x0) / .5) * -.5
        np.testing.assert_array_equal(as_numpy(res.step(0, initial, denoised)), expected.numpy())
        np.testing.assert_array_equal(as_numpy(er.step(0, initial, denoised)), as_numpy(denoised))
        self.assertFalse(np.array_equal(expected.numpy(), as_numpy(denoised)))

    def test_partial_invocation_restarts_history(self):
        for name in ('er_sde', 'res_multistep'):
            with self.subTest(name=name):
                self.pair(name, [.57, .29, .11, 0], self.flow())


class HostAndContract(NativeFixture):
    def test_only_er_const_changes_first_sigma_and_original_stays_intact(self):
        original = np.array([1, .7, .2, 0], np.float32)
        for name in ('er_sde', 'res_multistep'):
            for model_sampling in (self.flow(3), self.flow(1.15, flux=True), self.eps()):
                plan = self.plan(name, original, model_sampling)
                expected = torch.from_numpy(original.copy())
                if name == 'er_sde':
                    expected = self.native.offset_first_sigma_for_snr(expected, model_sampling)
                np.testing.assert_array_equal(plan['sigmas'], expected.numpy())
                np.testing.assert_array_equal(original, np.array([1, .7, .2, 0], np.float32))
                self.assertEqual(original[0], 1.)
                self.assertEqual(plan['coefficients'].dtype, np.float32)
        partial = np.array([.8, .5, .2], np.float32)
        np.testing.assert_array_equal(self.plan('er_sde', partial, self.flow())['sigmas'], partial)

    def test_native_cpu_stream_seed_offset_layout_and_global_rng(self):
        shape = (2, 4, 2, 3)
        for seed in (0, 19, 2**63 + 7):
            with self.subTest(seed=seed), self.wired():
                before = torch.random.get_rng_state().clone()
                draw = host.noise_sampler(shape, seed, device='cpu')
                native = self.native.default_noise_sampler(torch.empty(shape), seed)
                direct = torch.Generator(device='cpu').manual_seed(seed + 1)
                for _ in range(3):
                    actual = draw(.8, .5)
                    np.testing.assert_array_equal(actual, native(None, None).numpy())
                    np.testing.assert_array_equal(actual, torch.randn(shape, generator=direct).numpy())
                self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_native_max_cpu_seed_overflow_is_not_replaced_by_wraparound(self):
        with self.assertRaises((ValueError, RuntimeError)) as native_error:
            self.native.default_noise_sampler(torch.empty((1,)), 2**64 - 1)
        with self.wired(), self.assertRaises(type(native_error.exception)) as actual_error:
            host.noise_sampler((1,), 2**64 - 1, device='cpu')
        self.assertEqual(str(actual_error.exception), str(native_error.exception))

    def test_no_dense_prototype_allocation(self):
        with self.wired(), mock.patch.object(torch, 'empty', wraps=torch.empty) as allocate:
            host.noise_sampler((2, 128, 64, 64), 19, device='cpu')
        self.assertEqual(allocate.call_args.args, ((),))

    def test_invalid_curves_and_plans_fail_without_model_access(self):
        for name in ('er_sde', 'res_multistep'):
            for curve in ([1], [1, 1, .2, 0], [.5, .7, 0], [1, 0, 0],
                          [1, -.1], [1, float('nan'), 0], [[1, 0]]):
                with self.subTest(name=name, curve=curve), self.assertRaises(ValueError):
                    self.plan(name, curve, self.flow())
        with self.assertRaises(ValueError):
            self.plan('unsupported', [1, 0], self.flow())
        with self.assertRaises(ValueError):
            self.plan('er_sde', [1.2, 1.1, 0], self.flow())

    def test_step_history_requires_sequence_and_matching_noise(self):
        plan = self.plan('er_sde', [.9, .5, .1], self.flow())
        solver = mlx_solver.Stepper(plan)
        x = mx.zeros((2, 3))
        with self.assertRaises(ValueError):
            solver.step(1, x, x, noise=np.zeros((2, 3), np.float32))
        with self.assertRaises(ValueError):
            solver.step(0, x, x)
        with self.assertRaises(ValueError):
            solver.step(0, x, x, noise=np.zeros((3, 2), np.float32))
        solver.step(0, x, x, noise=np.zeros((2, 3), np.float32))
        with self.assertRaises(ValueError):
            solver.step(0, x, x, noise=np.zeros((2, 3), np.float32))

    def test_normal_package_import_does_not_import_numerical_runtimes(self):
        code = ('import sys; sys.path.insert(0, ' + repr(str(SUITE)) + '); '
                'import native_samplers; '
                'assert "torch" not in sys.modules and "mlx.core" not in sys.modules')
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_outer_noise_scaling_uses_original_endpoints(self):
        # Exercise the unmodified native KSAMPLER wrapper with a recording
        # solver, independently proving what the caller must retain.
        for model_sampling in (self.flow(noise_scale=1.7), self.eps()):
            curve = torch.tensor([.8, .4, .2])
            noise, latent = torch.ones((1, 2, 2, 2)), torch.full((1, 2, 2, 2), .3)
            captured = {}
            if not isinstance(model_sampling, self.ms.CONST):
                model_sampling.sigma_max = torch.tensor(1.)
            def solve(model, x, sigmas, **kwargs):
                captured['input'] = x.clone()
                captured['curve'] = sigmas.clone()
                return x
            wrapped = types.SimpleNamespace(inner_model=types.SimpleNamespace(model_sampling=model_sampling))
            sampler = self.samplers.KSAMPLER(solve)
            result = sampler.sample(wrapped, curve, {'seed': 1}, None, noise.clone(), latent.clone())
            expected = model_sampling.noise_scaling(curve[0], noise, latent, False)
            np.testing.assert_array_equal(captured['input'].numpy(), expected.numpy())
            np.testing.assert_array_equal(captured['curve'].numpy(), curve.numpy())
            np.testing.assert_array_equal(result.numpy(), model_sampling.inverse_noise_scaling(curve[-1], expected).numpy())


if __name__ == '__main__':
    unittest.main(verbosity=2)
