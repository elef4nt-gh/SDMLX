"""Exercise the real SDXL loop with a tiny deterministic CPU UNet stand-in.

The independent oracle is Comfy's solver, not the shared MLX stepper. No
weights, GPU, Comfy server or remote machine are used. Run through the normal
CPU Suite test harness so Comfy's device policy is CPU before its imports.
"""
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock
import sys
import unittest

import mlx.core as mx
import numpy as np
import torch

from .. import nodes
from .test_native_samplers_cpu import load_reference, native_modules

REFERENCE_MODULES = native_modules(load_reference())
REFERENCE_MODULES['comfy.model_management'].throw_exception_if_processing_interrupted = lambda: None
native = REFERENCE_MODULES['comfy.k_diffusion.sampling']
EPS = REFERENCE_MODULES['comfy.model_sampling'].EPS

mx.set_default_device(mx.cpu)


class SDXLNativeSamplerTests(unittest.TestCase):
    def run_case(self, name, *, cfg=1., mask=False, start=0, end=3,
                 terminal_zero=True, preview=False, incoming=None, add_noise=True):
        curve = np.array([5., 2., .6, 0.], np.float32)
        times = np.array([900., 600., 100., 0.], np.float32)
        source = np.linspace(-.4, .7, 2*2*3*4, dtype=np.float32).reshape(2, 2, 3, 4)
        if incoming is not None:
            source = incoming
        fixed_noise = np.full_like(source, .23)
        mask_value = np.broadcast_to(np.array([0., .35, 1.], np.float32)[None, None, :, None],
                                     (2, 2, 3, 1)).copy() if mask else None
        seed = 41
        forwards, previews = [], []

        def unet(x, timestep, encoder_x, **_):
            forwards.append(np.array(x))
            return x*.15 + encoder_x.reshape(-1, 1, 1, 1)*.04 + timestep.reshape(-1, 1, 1, 1)/100000.

        positive = {'cond': mx.full((2, 1, 1), .7), 'pooled': mx.zeros((2, 1)), 'text': 'positive'}
        negative = {'cond': mx.full((2, 1, 1), -.2), 'pooled': mx.zeros((2, 1)), 'text': 'negative'}
        replacements = {
            'configure_mlx_memory_limits': mock.Mock(), 'release_mlx_cache_memory_after_sampling': mock.Mock(),
            'get_unet_model': mock.Mock(return_value=unet),
            'prepare_scheduled_loras_for_unet': mock.Mock(return_value={}),
            'get_step_denoiser': mock.Mock(return_value=None),
            'maybe_run_conditioning_guard': mock.Mock(return_value=None),
            'scheduler_sigmas_and_timesteps': mock.Mock(return_value=(curve, times)),
            'SDMLX_CONDITIONING_DIAGNOSTICS': False, 'SDMLX_NAN_DIAGNOSTICS': False,
            'get_sdxl_system_previewer': mock.Mock(return_value=(None, None)),
            'make_comfy_progress_bar': mock.Mock(return_value=None),
            'decode_system_preview_bytes': lambda x, *_: previews.append(np.array(x)),
        }
        with ExitStack() as stack:
            stack.enter_context(mock.patch.dict(sys.modules, REFERENCE_MODULES))
            for attr, value in replacements.items():
                stack.enter_context(mock.patch.object(nodes, attr, value))
            stack.enter_context(mock.patch.object(mx.random, 'normal', return_value=mx.array(fixed_noise)))
            output = nodes.sample_latents(
                {'cache_key': 'synthetic', 'weights': {}}, positive, negative, 24, 16,
                seed, 3, cfg, 'simple', name, False, False, True, False,
                preview=preview, initial_latents=mx.array(source),
                noise_mask=mx.array(mask_value) if mask else None,
                start_at_step=start, end_at_step=end, force_full_denoise=terminal_zero,
                add_noise=add_noise,
                terminal_progress=False)
        actual = np.array(output)
        selected = curve[start:end+1].copy()
        if terminal_zero and end < 3:
            selected[-1] = 0.
        x = torch.from_numpy(source + fixed_noise*selected[0] if add_noise
                             else source*np.sqrt(np.float32(1)+selected[0]**2))
        # Existing SDXL public latent state is normalized at positive sigma.
        # Compare it with Comfy's unscaled solver output using that exact ABI.
        native_calls = []
        def denoise(raw, sigma, **_):
            index = len(native_calls)
            s = sigma[0]
            model_raw = raw
            if mask:
                m = torch.from_numpy(mask_value)
                preserved = torch.from_numpy(source) + torch.from_numpy(fixed_noise)*s
                model_raw = model_raw*m + preserved*(1-m)
            normalized = model_raw/torch.sqrt(1+s*s)
            pos = normalized*.15 + .7*.04 + float(times[start+index])/100000.
            if cfg > 1:
                neg = normalized*.15 - .2*.04 + float(times[start+index])/100000.
                prediction = neg + cfg*(pos-neg)
            else:
                prediction = pos
            out = model_raw-prediction*s
            if mask:
                out = out*m + torch.from_numpy(source)*(1-m)
            native_calls.append(out.clone())
            return out
        denoise.inner_model = SimpleNamespace(model_patcher=SimpleNamespace(get_model_object=lambda _: EPS()))
        noise = native.default_noise_sampler(torch.empty((2, 4, 2, 3)), seed=seed)
        def draw(a, b):
            return noise(a, b).permute(0, 2, 3, 1).contiguous()
        result = getattr(native, 'sample_'+name)(denoise, x, torch.from_numpy(selected),
            extra_args={'seed': seed}, noise_sampler=draw, disable=True)
        expected = (result/torch.sqrt(torch.tensor(1+selected[-1]**2))).numpy()
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=3e-6)
        self.assertEqual(len(forwards), end-start)
        if preview:
            self.assertEqual(len(previews), end-start)
            for actual_preview, expected_preview in zip(previews, native_calls):
                np.testing.assert_allclose(actual_preview, expected_preview.numpy(), rtol=2e-5, atol=3e-6)
        return actual

    def test_full_cfg_and_native_bchw_noise(self):
        for name in ('er_sde', 'res_multistep'):
            for cfg in (1., 2.5):
                with self.subTest(name=name, cfg=cfg):
                    self.run_case(name, cfg=cfg)

    def test_soft_masks_and_observational_preview(self):
        for name in ('er_sde', 'res_multistep'):
            with self.subTest(name=name):
                plain = self.run_case(name, mask=True)
                shown = self.run_case(name, mask=True, preview=True)
                np.testing.assert_array_equal(plain, shown)

    def test_advanced_positive_terminal_and_forced_zero(self):
        for name in ('er_sde', 'res_multistep'):
            for start, end, force in ((0, 2, False), (1, 3, False), (0, 2, True)):
                with self.subTest(name=name, start=start, end=end, force=force):
                    self.run_case(name, start=start, end=end, terminal_zero=force, mask=True)

    def test_shared_menus_and_defaults(self):
        for cls in (nodes.SDMLX_KSampler, nodes.SDMLX_KSamplerAdvanced,
                    nodes.SDMLX_InpaintDetailer, nodes.SDMLX_HiresFix):
            fields = cls.INPUT_TYPES()['required']
            self.assertIn('er_sde', fields['sampler_name'][0])
            self.assertIn('res_multistep', fields['sampler_name'][0])
            self.assertEqual(fields['sampler_name'][1]['default'], 'euler')

    def test_advanced_continues_normalized_output_without_adding_noise(self):
        for name in ('er_sde', 'res_multistep'):
            with self.subTest(name=name):
                partial = self.run_case(name, end=2, terminal_zero=False)
                self.run_case(name, start=2, incoming=partial, add_noise=False)
