"""Author CFG++ contract through the real X0 boundary, no trained weights.

Identical supplied noise, FP32 sampler state, BF16 DiT input/output. The Torch
oracle runs Comfy's actual CFG++ source, not a second copy of our update rule.
"""
import ast
from functools import partial
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import torch

from .. import ltx2_sampling as sampling
from .. import ltx2_identity_math as identity_math
from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime
activate_vendored_ltx2_runtime()
from ltx_core_mlx.model.transformer.model import X0Model
from ltx_core_mlx.conditioning.types.latent_cond import LatentState
from ltx_pipelines_mlx.distilled import DistilledPipeline


def comfy_sampler():
    source = Path(os.environ['COMFYUI_ROOT']) / 'comfy/k_diffusion/sampling.py'
    tree = ast.parse(source.read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and
                 n.name in ('sample_euler_ancestral_cfg_pp', 'get_ancestral_step')]
    for n in tree.body:
        n.decorator_list = []
    ns = dict(torch=torch, partial=partial, trange=lambda n, **kw: range(n),
              sigma_to_half_log_snr=lambda s, **kw: -s.logit(),
              to_d=lambda x, s, d: (x-d)/s,
              comfy=SimpleNamespace(model_patcher=SimpleNamespace(
                  set_model_options_post_cfg_function=lambda o, f, **kw: {'post': f})))
    exec(compile(tree, str(source), 'exec'), ns)
    return ns['sample_euler_ancestral_cfg_pp']


class AuthorNumericsTests(unittest.TestCase):
    def test_real_x0_boundary_matches_comfy_with_same_noise(self):
        from comfy.model_sampling import CONST
        # Includes the author's tightly spaced high sigmas; shape is deliberately
        # small but uses real X0Model, masks and BF16 velocity output.
        initial = np.linspace(-1.1, 1.3, 16, dtype=np.float32).reshape(1, 4, 4)
        for strength in (0., .5, 1.):
            with self.subTest(start_strength=strength):
                mask = np.ones((1, 4, 1), np.float32); mask[:, 0] = 1-strength
                clean = np.full_like(initial, .375)
                mt, ct = torch.tensor(mask), torch.tensor(clean)
                expected_x0 = []
                class TorchModel:
                    inner_model = SimpleNamespace(model_patcher=SimpleNamespace(
                        get_model_object=lambda _: CONST()))
                    def __call__(self, x, sigma, **kw):
                        inp = x*mt + ct*(1-mt)
                        # Model boundary only: the actual sampler state stays FP32.
                        def velocity(context):
                            return (inp.to(torch.bfloat16).float()*.125 +
                                    sigma[:, None, None]*.375 + context*.0625).to(torch.bfloat16).float()
                        # Preserve SDMLX's existing per-token X0 convention for
                        # optional I2V. Author parity is the unmasked case.
                        s = sigma[:, None, None]*mt
                        p = inp-s*velocity(1.)
                        n = inp-s*velocity(-1.)
                        kw['model_options']['post']({'denoised':p, 'uncond_denoised':n})
                        p = p*mt+ct*(1-mt)
                        expected_x0.append(p.numpy())
                        return p
                expected = comfy_sampler()(TorchModel(), torch.tensor(initial),
                    torch.tensor(sampling.STAGE1), noise_sampler=lambda *a: torch.full_like(ct, .2317))
                seen = []
                class Velocity:
                    def __call__(self, video_latent, audio_latent, timestep,
                                 video_text_embeds, **kw):
                        seen.append((video_latent.dtype, timestep.dtype, float(timestep.item())))
                        context = video_text_embeds.item()
                        def v(x):
                            return (x.astype(mx.bfloat16).astype(mx.float32)*.125 +
                                    timestep[:, None, None]*.375 + context*.0625).astype(mx.bfloat16)
                        return v(video_latent), v(audio_latent)
                plan = sampling.sampling_plan(sampling.CUSTOM, 8, 0,
                    stage1_sampler='euler_ancestral_cfg_pp', resolution_mode='Full')
                control = sampling.DistilledControl(plan, {}, 42, 'positive', 'negative')
                control.contexts = tuple(mx.array([c]) for c in (1., 1., -1., -1.))
                state = LatentState(mx.array(initial), mx.array(clean), mx.array(mask), mx.zeros((1,4,3)))
                actual_x0 = []
                step = identity_math.cfgpp_step
                def capture(x,p,n,noise,s,t):
                    actual_x0.append(np.asarray(p.astype(mx.float32)))
                    return step(x,p,n,noise,s,t)
                with patch.object(mx.random, 'normal', side_effect=lambda shape, **kw: mx.full(shape, .2317)), \
                     patch.object(identity_math, 'cfgpp_step', side_effect=capture):
                    actual = control.denoise(1, model=X0Model(Velocity()), video_state=state,
                        audio_state=state, sigmas=list(sampling.STAGE1))
                result = np.asarray(actual.video_latent.astype(mx.float32))
                error = float(np.max(np.abs(result-expected.numpy())))
                print('author_cfgpp_x0', dict(strength=strength, max_abs_error=error,
                      calls=control.calls, sigma_dtypes=sorted(set(str(x[1]) for x in seen))))
                np.testing.assert_allclose(result, expected.numpy(), atol=4e-6, rtol=4e-6)
                np.testing.assert_allclose(np.stack(actual_x0[::2]), np.stack(expected_x0), atol=4e-6, rtol=4e-6)
                self.assertTrue(all(x[0] == mx.bfloat16 and x[1] == mx.float32 for x in seen))
                self.assertEqual(control.calls, [14, 0])
                if strength == 1:
                    np.testing.assert_array_equal(result[:, 0], clean[:, 0])

    def test_stage_precision_switches_do_not_change_euler_flags(self):
        for first in sampling.METHODS:
            for second in sampling.METHODS:
                plan=sampling.sampling_plan(sampling.CUSTOM,8,3,first,second,resolution_mode='Full')
                control=sampling.DistilledControl(plan,{},42,'p','n')
                control.contexts=(None,None,None,None)
                kw=control.kwargs()
                self.assertEqual(kw['stage1_fp32_state'],first!='euler')
                self.assertEqual(kw['stage2_fp32_state'],second!='euler')
        plan=sampling.sampling_plan('model standard',8,0,'euler_ancestral_cfg_pp','euler_ancestral_cfg_pp')
        control=sampling.DistilledControl(plan,{},42,'p','n')
        control.contexts=(None,None,None,None)
        kw=control.kwargs()
        self.assertFalse(kw['stage1_fp32_state']);self.assertFalse(kw['stage2_fp32_state'])

    def test_pipeline_initial_noise_precision_is_method_local(self):
        class Stop(Exception): pass
        for method in ('euler', 'euler_ancestral_cfg_pp'):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as tmp:
                pipe = DistilledPipeline(tmp, low_memory=False)
                pipe.dit = object(); pipe.vae_encoder = object(); pipe._loaded = True
                pipe._pre_denoise_flush = lambda *a: None
                plan = sampling.sampling_plan(sampling.CUSTOM, 8, 0,
                    stage1_sampler=method, resolution_mode='Full')
                control = sampling.DistilledControl(plan, {}, 42, 'p', 'n')
                control.contexts = tuple(mx.ones((1,2,4)) for _ in range(4))
                def inspect(**kw):
                    for name, seed in (('video', 42), ('audio', 43)):
                        state = kw[name+'_state']
                        mx.random.seed(seed)
                        expected = mx.random.normal(state.latent.shape)
                        dtype = mx.float32 if method != 'euler' else mx.bfloat16
                        self.assertEqual(state.latent.dtype, dtype)
                        np.testing.assert_array_equal(np.asarray(state.latent.astype(mx.float32)),
                            np.asarray(expected.astype(dtype).astype(mx.float32)))
                    raise Stop
                with self.assertRaises(Stop):
                    pipe.generate_two_stage('p', height=64, width=128, num_frames=9,
                        frame_rate=24., full_resolution=True, seed=42,
                        **(control.kwargs() | dict(stage1_denoise=inspect)))


if __name__ == '__main__':
    unittest.main()
