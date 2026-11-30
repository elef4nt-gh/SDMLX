"""Tiny CPU-only Qwen sampler integrations against native Comfy algorithms."""
import contextlib
import io
import itertools
import os
from types import SimpleNamespace
import unittest
from unittest import mock

import mlx.core as mx
import numpy as np
import torch

from .. import qwen21_nodes, qwen21_assets, qwen_nodes
from ..native_samplers.flow import FlowStep
from ..qwen21_native import runtime, residency
from ..qwen21_native.native.model.qwen21_transformer import qwen21_transformer
from ..qwen21_native.native.model.qwen21_vae import qwen21_vae
from ..sdmlx_qwen_native.models.common.config.config import Config
from ..sdmlx_qwen_native.models.common.config.model_config import ModelConfig
from ..sdmlx_qwen_native.models.qwen.model.qwen_transformer.qwen_transformer import QwenTransformer
from ..sdmlx_qwen_native.models.qwen.sampling import install_sampler
from ..sdmlx_qwen_native.models.qwen.variants.txt2img import qwen_image
from comfy.model_sampling import ModelSamplingFlux, ModelSamplingDiscreteFlow, CONST
from comfy.k_diffusion import sampling as native


def oracle(sampler_name, initial, curve, sampling, velocity, draw):
    def denoiser(x, sigma, **kwargs):
        return x - sigma.reshape((-1,) + (1,) * (x.ndim - 1)) * velocity(x, sigma)
    denoiser.inner_model = SimpleNamespace(inner_model=SimpleNamespace(model_sampling=sampling), model_patcher=SimpleNamespace(
        get_model_object=lambda name: sampling))
    return getattr(native, 'sample_' + sampler_name)(denoiser, initial,
        torch.tensor(curve), extra_args={'seed': 43}, disable=True,
        **({} if sampler_name in ("heun", "dpmpp_2m") else {"noise_sampler": draw}))


class QwenNativeSamplerTests(unittest.TestCase):
    def setUp(self):
        self.old_device = mx.default_device()
        mx.set_default_device(mx.cpu)
        self.addCleanup(mx.set_default_device, self.old_device)
        self.device = mock.patch('comfy.model_management.get_torch_device', return_value=torch.device('cpu'))
        self.device.start()
        self.addCleanup(self.device.stop)
        residency.clear()
        self.addCleanup(residency.clear)

    def test_qwen21_actual_loop_matches_native_with_reference_cfg_and_preview(self):
        for name in ('er_sde', 'res_multistep', 'heun', 'dpmpp_2m', 'lcm', 'euler_ancestral'):
            for (references, cfg), scheduler in itertools.product(((False, 1.), (True, 2.)), ("manual", "beta")):
                with self.subTest(sampler=name, references=references, cfg=cfg, scheduler=scheduler):
                    residency.clear()
                    curve = [1., .75, .4, .125, 0.]
                    if scheduler == "beta":
                        from comfy.samplers import calculate_sigmas
                        mapping = ModelSamplingFlux(SimpleNamespace(sampling_settings={"shift": .69}))
                        curve = calculate_sigmas(mapping, "beta", 4).tolist()
                    initial = np.linspace(-1, 1, 256, dtype=np.float32).reshape(1, 64, 2, 2)
                    calls, progress, previews = [], [], []
                    class Model:
                        def parameters(self):
                            return {}
                        def __call__(self, sigma, config, x, encoded):
                            calls.append((float(sigma), float(encoded[0, 0].item()), None))
                            return x.astype(mx.float32) * .125 + encoded[0, 0].astype(mx.float32)
                        def edit(self, sigma, config, x, encoded, refs, slots, cache, **kwargs):
                            calls.append((float(sigma), float(encoded[0, 0].item()), id(cache)))
                            cache.setdefault('layers', [])
                            return x.astype(mx.float32) * .125 + encoded[0, 0].astype(mx.float32) + refs[0][0, 0, 0, 0]
                    class VAE:
                        post_quant_conv = SimpleNamespace(conv=SimpleNamespace(weight=SimpleNamespace(dtype=mx.float32)))
                        def decode(self, latent):
                            return mx.zeros((1, 4, 2, 2))
                    conditions = None
                    if references:
                        conditions = [{'family': 'qwen21', 'hidden': np.array([[v]], np.float32),
                            'reference_latents': [np.full((1, 64, 2, 2), .25, np.float32)], 'image_slots': [1]}
                            for v in (.5, .25)]
                    trace = (name, references, scheduler) == ('euler_ancestral', True, 'manual')
                    frames = []
                    native_frames = []
                    noise_trace = []
                    original_step = FlowStep.step
                    def trace_step(solver, index, x, denoised, **kw):
                        out = original_step(solver, index, x, denoised, **kw)
                        if trace:
                            frames.append([np.array(v) for v in (x, x.astype(mx.bfloat16).astype(mx.float32), denoised, out)])
                            if kw["noise"] is not None:
                                noise_trace.append(np.array(kw["noise"]))
                        return out
                    with mock.patch.object(FlowStep, 'step', trace_step), mock.patch.object(runtime.residency, 'source_key', return_value=('tiny',)), \
                         mock.patch.object(runtime, 'validate_source', return_value=('/source', {})), \
                         mock.patch.object(runtime, 'load_component', side_effect=lambda r, n, m, interrupt: Model() if n == 'transformer' else VAE()), \
                         mock.patch.object(runtime, 'encode_text', return_value=[mx.array([[.5]])]), \
                         mock.patch.object(runtime, 'release_memory'), \
                         mock.patch.object(qwen21_transformer, 'Qwen21Transformer', return_value=None), \
                         mock.patch.object(qwen21_vae, 'Qwen21VAE', return_value=None), contextlib.redirect_stdout(io.StringIO()):
                        _, result = runtime.generate('/source', 'positive', '', 43, 32, 32, 4, cfg,
                            noise=initial, conditioning=conditions, prefix_cache=references,
                            external_sigmas=curve if scheduler == "manual" else None,
                            scheduler_route="comfy_simple" if scheduler == "manual" else scheduler,
                            sampler_name=name, progress=progress.append,
                            preview_callback=lambda step, x0: previews.append((step, np.array(x0))))
                    class Sampling(ModelSamplingFlux, CONST):
                        pass
                    model_sampling = Sampling(SimpleNamespace(sampling_settings={'shift': .69}))
                    pack = lambda x: x.permute(0, 2, 3, 1).reshape(1, 4, 64)
                    native_draw = native.default_noise_sampler(torch.zeros_like(torch.from_numpy(initial)), seed=43)
                    ref_noise = []
                    def draw(a,b):
                        value = pack(native_draw(a,b))
                        if trace:
                            ref_noise.append(value.numpy())
                        return value
                    def velocity(x, sigma):
                        base = x.to(torch.bfloat16).float() * .125
                        pos = base + .5 + (.25 if references else 0.)
                        neg = base + .25 + (.25 if references else 0.)
                        guided = neg + cfg * (pos - neg) if cfg > 1 else pos
                        if trace:
                            native_frames.append([v.numpy() for v in (x, x.bfloat16().float(), x - sigma * guided)])
                        return guided
                    expected = oracle(name, pack(torch.from_numpy(initial)), curve, model_sampling, velocity, draw)
                    if trace:
                        for i,(a,b) in enumerate(zip(noise_trace,ref_noise)):
                            s,f = torch.tensor(curve[i:i+2])
                            down = f * (1+(f/s-1))
                            v = f**2 - down**2 * (1-f)**2 / (1-down)**2
                            print("QTRACE coeff",i, float(down/s),float((1-f)/(1-down)),float(v),float(v**.5),
                                  float(a[0,3,56]),float(np.max(abs(a-b))),flush=True)
                        for step, (m, ref) in enumerate(zip(frames,native_frames)):
                            ref = [*ref, native_frames[step+1][0] if step+1<len(frames) else expected.numpy()]
                            print("QTRACE sampler", step,
                                  [(float(a[0,3,56]),float(b[0,3,56]),float(np.max(abs(a-b)))) for a,b in zip(m,ref)],
                                  flush=True)
                    expected = expected.reshape(1, 2, 2, 64).permute(0, 3, 1, 2).numpy()
                    np.testing.assert_allclose(result, expected, rtol=2e-5, atol=2e-6)
                    self.assertEqual(progress, [1, 2, 3, 4])
                    self.assertEqual([step for step, _ in previews], progress)
                    self.assertEqual(len(calls), (7 if name == "heun" else 4) * (2 if cfg > 1 else 1))
                    self.assertLess(calls[0][0], 1.) if name == 'er_sde' else self.assertEqual(calls[0][0], 1.)
                    if references:
                        self.assertEqual(len({entry[2] for entry in calls[::2]}), 1)
                        self.assertNotEqual(calls[0][2], calls[1][2])

    def test_older_qwen_scheduler_matches_native_for_both_selected_curves(self):
        for name in ('er_sde', 'res_multistep', 'lcm', 'heun', 'dpmpp_2m', 'euler_ancestral'):
            for schedule in ('linear', 'comfy_aura_simple', 'beta'):
                with self.subTest(sampler=name, scheduler=schedule):
                    config = Config(ModelConfig.qwen_image(), num_inference_steps=4, width=32, height=32,
                                    scheduler=schedule, flow_shift=3.1 if schedule == 'comfy_aura_simple' else None)
                    original = config.scheduler
                    curve = np.array(original.sigmas)
                    initial = np.linspace(-1, 1, 256, dtype=np.float32).reshape(1, 4, 64)
                    install_sampler(config, name, 43)
                    x = mx.array(initial)
                    for i in range(4):
                        x = config.scheduler.step(x * .125 + .5, i, x, predict_velocity=lambda trial, t: trial * .125 + .5)
                    if schedule != 'comfy_aura_simple':
                        class Sampling(ModelSamplingFlux, CONST):
                            pass
                        model_sampling = Sampling(SimpleNamespace(sampling_settings={'shift': 1.15}))
                    else:
                        class Sampling(ModelSamplingDiscreteFlow, CONST):
                            pass
                        model_sampling = Sampling(SimpleNamespace(sampling_settings={'shift': 3.1, 'multiplier': 1.}))
                    draw_native = native.default_noise_sampler(torch.zeros((1, 16, 4, 4)), seed=43)
                    def draw(a, b):
                        z = draw_native(a, b).reshape(1, 16, 2, 2, 2, 2)
                        return z.permute(0, 2, 4, 1, 3, 5).reshape(1, 4, 64)
                    expected = oracle(name, torch.from_numpy(initial), curve, model_sampling,
                                      lambda x, sigma: x * .125 + .5, draw)
                    np.testing.assert_allclose(np.array(x), expected.numpy(), rtol=2e-5, atol=2e-6)
                    np.testing.assert_array_equal(np.array(original.sigmas), curve)

    def test_older_qwen_timestep_cache_separates_sampler_identity(self):
        config = Config(ModelConfig.qwen_image(), num_inference_steps=4, width=32, height=32)
        with mock.patch.dict(os.environ, {'SDMLX_QWEN_TIMESTEP_MOD_CACHE': '1'}):
            options = dict(t=0, config=config, hidden_dtype=mx.float32, batch_size=1, timestep_zero_index=None)
            euler_key = QwenTransformer._timestep_mod_cache_key(**options)
            install_sampler(config, 'er_sde', 43)
            er_key = QwenTransformer._timestep_mod_cache_key(**options)
            self.assertEqual(er_key[:-1], euler_key)
            self.assertEqual(er_key[-1], 'er_sde')

    def test_older_native_txt2img_loop_keeps_cfg_callbacks_and_generated_latent(self):
        for name in ('euler', 'er_sde', 'res_multistep', 'lcm', 'heun', 'dpmpp_2m', 'euler_ancestral'):
            with self.subTest(sampler=name):
                calls, progress, callbacks, input_dtypes = [], [], [], []
                initial = mx.ones((1, 4, 64), dtype=mx.float32)
                def transformer(**kwargs):
                    input_dtypes.append(kwargs['hidden_states'].dtype)
                    calls.append((float(kwargs['config'].scheduler.sigmas[kwargs['t']].item()),
                                  float(kwargs['encoder_hidden_states'][0, 0].item())))
                    return kwargs['hidden_states'] * .125 + kwargs['encoder_hidden_states'][0, 0]
                context = SimpleNamespace(before_loop=lambda x: None, after_loop=lambda x: None,
                    in_loop=lambda t, x: callbacks.append(int(t)), interruption=lambda *args, **kwargs: None)
                model = SimpleNamespace(model_config=ModelConfig.qwen_image(),
                    _sdmlx_wuli_qwen_2512_two_step_lora=False, vae=None, tiling_config=None,
                    prompt_cache=None, tokenizers={'qwen': None}, text_encoder=None, transformer=transformer,
                    callbacks=SimpleNamespace(start=lambda **kwargs: context), bits=None, lora_paths=[], lora_scales=[])
                with mock.patch.object(qwen_image.LatentCreator, 'create_for_txt2img_or_img2img', return_value=initial), \
                     mock.patch.object(qwen_image.QwenPromptEncoder, 'encode_prompt', return_value=(mx.array([[.5]]), None, mx.array([[.25]]), None)), \
                     mock.patch.object(qwen_image.VAEUtil, 'decode', side_effect=lambda **kwargs: kwargs['latent']), \
                     mock.patch.object(qwen_image.ImageUtil, 'to_image', side_effect=lambda **kwargs: kwargs), \
                     mock.patch.object(qwen_image.QwenImage, 'compute_guided_noise', wraps=qwen_image.QwenImage.compute_guided_noise) as guided:
                    result = qwen_image.QwenImage.generate_image(model, seed=43, prompt='p',
                        num_inference_steps=4, height=32, width=32, guidance=2., sampler_name=name,
                        scheduler='beta', flow_shift=3.1, progress_callback=lambda step, total: progress.append((step, total)))
                evaluations = 7 if name == "heun" else 4
                self.assertEqual(guided.call_count, evaluations)
                self.assertEqual(len(calls), 2 * evaluations)
                self.assertEqual(input_dtypes, [mx.float32] * (2 * evaluations))
                self.assertEqual(callbacks, [0, 1, 2, 3])
                self.assertEqual(progress, [(1, 4), (2, 4), (3, 4), (4, 4)])
                self.assertEqual(result['latent'].shape, (1, 16, 4, 4))
                self.assertTrue(bool(mx.all(mx.isfinite(result['latent'])).item()))
                self.assertLess(calls[0][0], 1.) if name == 'er_sde' else self.assertEqual(calls[0][0], 1.)

    def test_older_suite_forwards_sampler_to_both_native_variants(self):
        from PIL import Image
        for variant, version in (('qwen-image-edit', '2511'), ('qwen-image', '2512')):
            for name in ('er_sde', 'res_multistep', 'heun', 'dpmpp_2m'):
                with self.subTest(variant=variant, sampler=name):
                    seen = []
                    class Model:
                        def generate_image(self, *, sampler_name='euler', images=None, **kwargs):
                            seen.append(sampler_name)
                            return SimpleNamespace(image=Image.new('RGB', (32, 32)), latent=mx.zeros((1, 16, 4, 4)))
                    model = {'model_family': qwen_nodes.QWEN_MODEL_FAMILY, 'qwen_variant': variant,
                             'model_version': version, 'model_path': '/unused'}
                    images = [torch.zeros((1, 32, 32, 3))] if variant == 'qwen-image-edit' else []
                    positive = qwen_nodes._qwen_conditioning_entry('p', images)
                    negative = qwen_nodes._qwen_conditioning_entry('', [])
                    with mock.patch.object(qwen_nodes, '_load_qwen_model', return_value=Model()), \
                         mock.patch.object(qwen_nodes, 'ensure_qwen_acceleration_patch', return_value=None):
                        qwen_nodes.sample_qwen_image_edit(model, positive, negative, 32, 32, 43, 4, 1.,
                                                         'linear', None, sampler_name=name)
                    self.assertEqual(seen, [name])

    def test_qwen21_node_forwards_new_choice_and_external_curve(self):
        _, vae = qwen21_assets.component_handles('/source')
        model = {'model_family': 'qwen21', 'source': '/source', 'transformer_checkpoint': {}, 'loras': []}
        condition = {'family': 'qwen21', 'prompt': '', 'reference_latents': []}
        canvas = {'samples': torch.zeros((1, 64, 2, 2))}
        for name in ('er_sde', 'res_multistep'):
            with mock.patch.object(runtime, 'generate', return_value=(np.zeros((1, 32, 32, 4), np.float32), np.zeros((1, 64, 2, 2), np.float32))) as generate, \
                 mock.patch.object(qwen21_nodes.comfy.model_management, 'unload_all_models'):
                qwen21_nodes.sample(model, vae, condition, condition, canvas, 43, 4, 1., name,
                                    'simple', 1., sigmas=[1., .5, 0.])
                self.assertEqual(generate.call_args.kwargs['sampler_name'], name)
                self.assertEqual(generate.call_args.kwargs['external_sigmas'], [1., .5, 0.])
