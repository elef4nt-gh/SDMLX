"""Actual one-stage MSR orchestration vs Comfy numerical boundary, no weights."""
import ast
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import torch

from .release_scope import RELEASE_030

if RELEASE_030:
    raise unittest.SkipTest("Development-only module: ltx_msr_author_numerics")

from .. import ltx2_msr as msr, ltx2_msr_runtime as runtime, ltx2_runtime as rt
from .. import ltx2_identity_session as sessions
from ..ltx2_sampling import STAGE1
from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime

activate_vendored_ltx2_runtime()
from ltx_core_mlx.components.patchifiers import VideoLatentPatchifier, AudioPatchifier
from ltx_core_mlx.utils.positions import compute_audio_token_count


def comfy_function(path, name, namespace):
    node = next(n for n in ast.walk(ast.parse(path.read_text()))
                if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def supplied_initial(shape):
    return np.linspace(-.7, .9, math.prod(shape), dtype=np.float32).reshape(shape)


class MSRAuthorNumericsTests(unittest.TestCase):
    def tearDown(self):
        sessions.release()

    def run_author(self, frames=17, fps=50.):
        import ltx_pipelines_mlx
        calls, steps, encodes, noise_calls = [], [], [], []

        class Velocity:
            transformer_blocks = []
            def parameters(self):
                return {}
            def __call__(self, video_latent, audio_latent, timestep, **kwargs):
                calls.append((video_latent, audio_latent, timestep, kwargs['video_timesteps']))
                return (mx.full(video_latent.shape, .1875, dtype=mx.bfloat16),
                        mx.full(audio_latent.shape, .1875, dtype=mx.bfloat16))

        def encode(pixels):
            encodes.append(tuple(pixels.shape))
            return mx.full((1, 128, 3, 2, 2), .1)
        free = SimpleNamespace(free=lambda: None)
        pipe = SimpleNamespace(prompt_encoder=free, image_conditioner=free,
            vae_encoder=SimpleNamespace(encode=encode),
            video_patchifier=VideoLatentPatchifier(), audio_patchifier=AudioPatchifier(),
            video_decoder_block=free, audio_decoder_block=free,
            _load_vae_encoder=lambda: None,
            _load_transformer_with_optional_streaming=lambda p: Velocity(),
            _encode_text_with_negative=lambda *a: tuple(mx.ones((1, 2, 4)) for _ in range(4)))
        model = dict(model_family='ltx2', model_dir='fixture',
                     pipeline_contract='native_distilled', transformer='fixture.safetensors')
        latent = model | dict(width=64, height=64, frames=frames, frame_rate=fps,
            msr=dict(contract=msr.CONTRACT, profile=msr.AUTHOR, reference=torch.zeros(17, 64, 64, 3)))
        text = model | dict(text='test')
        def noise(shape, **kwargs):
            values = supplied_initial(shape) if len(noise_calls) < 2 else np.full(shape, .25, np.float32)
            noise_calls.append((shape, kwargs))
            return mx.array(values)
        original_step = runtime.__package__ + '.ltx2_msr_math.flow_ancestral_step'
        from ..ltx2_msr_math import flow_ancestral_step
        def step(x, p, n, s, t):
            steps.append((x, p, n, s, t))
            return flow_ancestral_step(x, p, n, s, t)
        with patch.object(msr, 'validate'), \
             patch.object(rt, 'resolve_gemma_model_id', return_value='fixture'), \
             patch.object(rt, 'configure_ltx2_runtime_loras'), \
             patch.object(rt, '_release_generation_components'), \
             patch.object(sessions, 'install_lifecycle_hooks'), \
             patch.object(sessions, 'session_key', return_value='fixture'), \
             patch.object(sessions, 'retention_allowed', return_value=False), \
             patch.object(ltx_pipelines_mlx, 'DistilledPipeline', return_value=pipe), \
             patch.object(rt, '_decode_outputs', return_value=(torch.empty(frames, 64, 64, 3), {})), \
             patch.object(mx.random, 'normal', side_effect=noise), \
             patch(original_step, side_effect=step):
            result = runtime.run_msr_pipeline(model, text, text, latent, model, 42)
        return result[2], calls, steps, encodes

    def test_actual_author_loop_matches_comfy_rf_with_same_supplied_noise(self):
        from comfy.model_sampling import CONST
        root = Path(os.environ['COMFYUI_ROOT'])
        sampler = comfy_function(root/'comfy/k_diffusion/sampling.py', 'sample_euler_ancestral_RF',
                                 dict(torch=torch, trange=lambda n, **kw: range(n)))
        actual, calls, steps, encodes = self.run_author()
        self.assertEqual(actual['model_calls'], 8)
        self.assertEqual(len(calls), 8)
        self.assertEqual(len(steps), 16)  # one video and audio update per interval
        self.assertEqual(encodes, [(1, 3, 17, 64, 64)])
        for video, audio, sigma, times in calls:
            self.assertEqual(video.dtype, mx.bfloat16)
            self.assertEqual(audio.dtype, mx.bfloat16)
            self.assertEqual(sigma.dtype, mx.float32)
            self.assertEqual(times.dtype, mx.float32)
            self.assertTrue(bool(mx.all(times[:, -12:] == 0)))
        for (video, audio, sigma, times), s in zip(calls, STAGE1[:-1]):
            np.testing.assert_array_equal(np.asarray(sigma), np.array([s], np.float32))
            np.testing.assert_array_equal(np.asarray(times[:, :-12]), np.full((1, 12), s, np.float32))
        self.assertTrue(all(x.dtype == p.dtype == n.dtype == mx.float32 for x, p, n, _, _ in steps))
        np.testing.assert_array_equal(np.asarray(steps[0][0]), supplied_initial((1, 12, 128)))
        class TorchModel:
            inner_model = SimpleNamespace(model_patcher=SimpleNamespace(
                get_model_object=lambda _: CONST()))
            def __call__(self, x, sigma, **kwargs):
                velocity = torch.full_like(x, .1875, dtype=torch.bfloat16).float()
                return CONST().calculate_denoised(sigma, velocity, x)
        for name, patchifier in (('video_latent', VideoLatentPatchifier()), ('audio_latent', AudioPatchifier())):
            tokens, _ = patchifier.patchify(actual[name])
            shape = tokens.shape
            expected = sampler(TorchModel(), torch.tensor(supplied_initial(shape)),
                torch.tensor(STAGE1, dtype=torch.float32),
                noise_sampler=lambda *a: torch.full(shape, .25), disable=True)
            error = float(np.max(np.abs(np.asarray(tokens.astype(mx.float32))-expected.numpy())))
            print('msr_author_rf_oracle', dict(component=name, max_abs_error=error))
            np.testing.assert_allclose(np.asarray(tokens), expected.numpy(), atol=4e-6, rtol=4e-6)

    def test_author_audio_length_uses_actual_comfy_ceil_while_native_round_is_unchanged(self):
        path = Path(os.environ['COMFYUI_ROOT'])/'comfy/ldm/lightricks/vae/audio_vae.py'
        count = comfy_function(path, 'num_of_latents_from_frames', dict(math=math))
        vae = SimpleNamespace(latents_per_second=25.)
        for frames, fps in ((17, 50.), (121, 24.), (49, 50.), (81, 25.), (121, 29.97)):
            with self.subTest(frames=frames, fps=fps):
                actual, _, _, _ = self.run_author(frames, fps)
                expected = count(vae, frames, fps)
                self.assertEqual(actual['audio_latent'].shape[2], expected)
                self.assertEqual(compute_audio_token_count(frames, fps), round(frames/fps*25.))
        self.assertEqual(compute_audio_token_count(121, 24.), 126)

    def test_shared_controller_only_adds_exact_nag_opt_out_from_predecessor(self):
        before = Path(os.environ.get('SDMLX_MSR_CONTROL_BEFORE',
            str(Path(__file__).resolve().parents[2]/'lab_snapshots/2026-10-17-msr-author-numerics/before/ltx2_msr_runtime.py')))
        def controller(path):
            tree = ast.parse(path.read_text())
            node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MSRControl')
            # Later user-approved NAG switch may add exactly this early return;
            # preserve the original author-fix guard for every other statement.
            expected = ast.parse('if not self.latent["msr"].get("nag_enabled", True):\n    return super().denoise(stage, **kwargs)').body[0]
            method = next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='denoise')
            method.body = [n for n in method.body if ast.dump(n,include_attributes=False)!=ast.dump(expected,include_attributes=False)]
            return ast.dump(node, include_attributes=False)
        self.assertEqual(controller(Path(runtime.__file__)), controller(before))


if __name__ == '__main__':
    unittest.main()
