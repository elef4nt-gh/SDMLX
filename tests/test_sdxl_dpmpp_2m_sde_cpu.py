"""SDXL dpmpp_2m_sde against stock ComfyUI's seeded Brownian-tree sampler. CPU only.

The oracle is Comfy's own sample_dpmpp_2m_sde with its default noise sampler, i.e.
BrownianTreeNoiseSampler(x, sigma_min, sigma_max, seed=seed, cpu=True) built from
extra_args['seed'], so the stochastic path at eta=1 is compared step for step at the
same seed. Comfy modules are imported from the checkout the tests run inside (they are
not in the pinned native_samplers fixture). No weights, GPU or Comfy server are used.
"""
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock
import unittest

import mlx.core as mx
import numpy as np
import torch

from .. import nodes
from ..native_samplers.host import brownian_noise_sampler

mx.set_default_device(mx.cpu)


class BrownianNoiseTests(unittest.TestCase):
    def test_per_step_draws_match_comfy_brownian_tree(self):
        from comfy.k_diffusion.sampling import BrownianTreeNoiseSampler
        curve = np.array([14.6, 6.1, 2.2, 0.7, 0.1, 0.], np.float32)
        shape = (2, 4, 3, 5)
        for seed in (0, 41, 2**32 + 7):
            with self.subTest(seed=seed):
                ours = brownian_noise_sampler(shape, seed, curve)
                sigmas = torch.from_numpy(curve)
                theirs = BrownianTreeNoiseSampler(torch.zeros(shape), sigmas[sigmas > 0].min(),
                                                  sigmas.max(), seed=seed, cpu=True)
                # Comfy only draws for steps with a positive next sigma (no noise on the
                # final step to sigma 0, which is outside the tree's interval).
                for i in range(len(curve) - 2):
                    expected = theirs(sigmas[i], sigmas[i + 1]).numpy()
                    np.testing.assert_array_equal(ours(float(curve[i]), float(curve[i + 1])), expected)

    def test_seed_changes_noise(self):
        curve = np.array([5., 2., 0.], np.float32)
        a = brownian_noise_sampler((1, 4, 2, 3), 1, curve)(5., 2.)
        b = brownian_noise_sampler((1, 4, 2, 3), 2, curve)(5., 2.)
        self.assertFalse(np.array_equal(a, b))


class SDXLDpmpp2mSdeTests(unittest.TestCase):
    def run_case(self, *, cfg=1., mask=False, start=0, end=4, terminal_zero=True, seed=41):
        from comfy.k_diffusion import sampling as native
        from comfy.model_sampling import EPS

        curve = np.array([5., 2., .6, .2, 0.], np.float32)
        times = np.array([900., 600., 100., 30., 0.], np.float32)
        source = np.linspace(-.4, .7, 2*2*3*4, dtype=np.float32).reshape(2, 2, 3, 4)
        fixed_noise = np.full_like(source, .23)
        mask_value = np.broadcast_to(np.array([0., .35, 1.], np.float32)[None, None, :, None],
                                     (2, 2, 3, 1)).copy() if mask else None
        forwards = []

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
        }
        with ExitStack() as stack:
            for attr, value in replacements.items():
                stack.enter_context(mock.patch.object(nodes, attr, value))
            stack.enter_context(mock.patch.object(mx.random, 'normal', return_value=mx.array(fixed_noise)))
            output = nodes.sample_latents(
                {'cache_key': 'synthetic', 'weights': {}}, positive, negative, 24, 16,
                seed, 4, cfg, 'simple', 'dpmpp_2m_sde', False, False, True, False,
                initial_latents=mx.array(source),
                noise_mask=mx.array(mask_value) if mask else None,
                start_at_step=start, end_at_step=end, force_full_denoise=terminal_zero,
                terminal_progress=False)
        actual = np.array(output)

        selected = curve[start:end+1].copy()
        if terminal_zero and end < 4:
            selected[-1] = 0.
        # SDMLX keeps NHWC latents; Comfy's Brownian tree draws in its own BCHW layout.
        x = torch.from_numpy(source + fixed_noise*selected[0]).permute(0, 3, 1, 2).contiguous()
        src = torch.from_numpy(source).permute(0, 3, 1, 2)
        m = torch.from_numpy(mask_value).permute(0, 3, 1, 2) if mask else None
        noise = torch.from_numpy(fixed_noise).permute(0, 3, 1, 2)
        calls = []

        def denoise(raw, sigma, **_):
            index = len(calls)
            s = sigma[0]
            model_raw = raw
            if mask:
                preserved = src + noise*s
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
                out = out*m + src*(1-m)
            calls.append(out)
            return out
        denoise.inner_model = SimpleNamespace(model_patcher=SimpleNamespace(get_model_object=lambda _: EPS()))
        # noise_sampler=None: Comfy builds its own seeded BrownianTreeNoiseSampler (cpu=True).
        result = native.sample_dpmpp_2m_sde(denoise, x, torch.from_numpy(selected),
                                            extra_args={'seed': seed}, disable=True)
        expected = (result/torch.sqrt(torch.tensor(1+selected[-1]**2))).permute(0, 2, 3, 1).numpy()
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=3e-6)
        self.assertEqual(len(forwards), end-start)
        return actual

    def test_eta1_stochastic_path_matches_comfy_seeded_sampler(self):
        for cfg in (1., 2.5):
            with self.subTest(cfg=cfg):
                self.run_case(cfg=cfg)

    def test_seed_reaches_the_brownian_tree(self):
        a = self.run_case(seed=1)
        b = self.run_case(seed=2)
        self.assertFalse(np.array_equal(a, b))

    def test_soft_mask_and_advanced_ranges(self):
        for start, end, force in ((0, 4, True), (0, 2, False), (1, 4, True)):
            with self.subTest(start=start, end=end, force=force):
                self.run_case(mask=True, start=start, end=end, terminal_zero=force)

    def test_in_sdxl_sampler_menus(self):
        for cls in (nodes.SDMLX_KSampler, nodes.SDMLX_KSamplerAdvanced):
            self.assertIn('dpmpp_2m_sde', cls.INPUT_TYPES()['required']['sampler_name'][0])

    def test_other_families_reject_it_up_front(self):
        # The shared sampler nodes also serve Qwen, Qwen 2.1, Krea2 and MOSS, whose
        # solvers do not implement dpmpp_2m_sde.
        for family in ('qwen', 'qwen21', 'krea2', 'moss-image'):
            with self.subTest(family=family), \
                    mock.patch.object(nodes, 'sdmlx_runtime_family', return_value=family):
                with self.assertRaisesRegex(ValueError, 'only available for SDXL'):
                    nodes.require_family_sampler('dpmpp_2m_sde', {}, 'SDMLX KSampler')
                nodes.require_family_sampler('er_sde', {}, 'SDMLX KSampler')
        with mock.patch.object(nodes, 'sdmlx_runtime_family', return_value='sdxl'):
            nodes.require_family_sampler('dpmpp_2m_sde', {}, 'SDMLX KSampler')

    def test_ksampler_guards_before_family_dispatch(self):
        # Without the guard this would reach the MOSS sampler with placeholder inputs and
        # fail there with an unrelated error instead.
        with mock.patch.object(nodes, 'require_sdmlx_runtime_pairing'), \
                mock.patch.object(nodes, 'sdmlx_runtime_family', return_value='moss-image'):
            with self.assertRaisesRegex(ValueError, 'only available for SDXL'):
                nodes.SDMLX_KSampler().sample(
                    {}, {}, {}, {}, {}, 1, 4, 5.0, 'dpmpp_2m_sde', 'simple', False,
                    denoise=1.0, speed_patch='None', patch_strength=1.0,
                    spectrum_acceleration='off', preview=False)

if __name__ == '__main__':
    unittest.main(verbosity=2)
