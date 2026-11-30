"""Sampler routing, actual external curves and saved default parity; tiny models."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import torch

from .. import ltx2_nodes as nodes, ltx2_sampling as sampling, ltx2_runtime as rt
from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime


class ModesAndSigmasTests(unittest.TestCase):
    def test_four_explicit_modes_and_old_aliases_remain_admitted(self):
        modes = nodes.SDMLXLTX2Sampler.INPUT_TYPES()['required']['sampling_mode']
        self.assertEqual(modes[0][:4], ['distilled', 'dev', 'custom distilled', 'custom dev'])
        self.assertEqual(modes[1]['default'], 'distilled')
        for alias in ('custom', 'distilled custom', 'dev custom', 'model standard'):
            self.assertIn(alias, modes[0])

    def test_explicit_custom_distilled_matches_previous_comfy_custom(self):
        h = dict(model_family='ltx2', text='p')
        dev = dict(model_family='ltx2', pipeline_contract='dev_cfg')
        models = [dev | dict(execution_pipeline_contract='transient_merged_distilled', runtime_dmd={}),
                  h | dict(pipeline_contract='native_distilled'),
                  h | dict(pipeline_contract='merged_distilled')]
        for model in models:
            for resolution in ('legacy', 'Full', 'Half → Full'):
                for steps2 in (0, 2, 3):
                    calls = []
                    for mode in ('custom', 'custom distilled'):
                        with patch.object(nodes, 'run_distilled_pipeline', return_value=(1, 2, 3)) as run:
                            nodes.SDMLXLTX2Sampler().sample(model, h, h, h, model, 42, mode, 17, 2., .5,
                                stage1_steps=10, stage2_steps=steps2, resolution_mode=resolution)
                        calls.append(run.call_args)
                    self.assertEqual(calls[0], calls[1])
                    self.assertEqual(calls[1].kwargs['sampling']['image_preparation'], 'comfy-i2v')
                    if steps2 == 3:
                        self.assertEqual(calls[1].kwargs['sampling']['stage2_sigmas'], list(sampling.COMFY_STAGE2))

    def test_explicit_custom_dev_matches_previous_auto_and_old_dev_custom(self):
        h = dict(model_family='ltx2', text='p')
        model = h | dict(pipeline_contract='dev_cfg')
        calls = []
        for mode in ('custom', 'dev custom', 'custom dev'):
            with patch.object(nodes, 'run_dev_pipeline', return_value=(1, 2, 3)) as run:
                nodes.SDMLXLTX2Sampler().sample(model, h, h, h, model, 42, mode, 17, 2., .5,
                    stage1_steps=10, stage2_steps=0, resolution_mode='Half → Full',
                    sigmas=torch.tensor([1., .6, .2, 0.]))
            calls.append(run.call_args)
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(calls[0], calls[2])
        self.assertEqual(calls[2].args[-3:], (17, 2., .5))

    def test_explicit_custom_preserves_stage_distill_overrides(self):
        from .. import ltx2_distill_control as control
        h = dict(model_family='ltx2', text='p')
        model = h | dict(pipeline_contract='dev_cfg',
            execution_pipeline_contract='transient_merged_distilled', runtime_dmd={})
        for steps2 in (0, 2):
            calls = []
            for mode in ('custom', 'custom distilled'):
                with patch.object(control, 'stage_model', return_value=model) as staged, \
                     patch.object(nodes, 'run_distilled_pipeline', return_value=(1, 2, 3)):
                    nodes.SDMLXLTX2Sampler().sample(model, h, h, h, model, 42, mode, 17, 2., .5,
                        stage2_steps=steps2, stage1_distill_strength=.7, stage2_distill_strength=.5)
                calls.append(staged.call_args)
            self.assertEqual(calls[0], calls[1])
            self.assertEqual(calls[1].args, (model, 'distilled custom', .7, -1. if steps2 == 0 else .5))

    def test_explicit_custom_rejects_wrong_family_and_fixed_recipes(self):
        h = dict(model_family='ltx2', text='p')
        dev = h | dict(pipeline_contract='dev_cfg')
        distilled = h | dict(pipeline_contract='native_distilled')
        dmd = dev | dict(execution_pipeline_contract='transient_merged_distilled', runtime_dmd={})
        with patch.object(nodes, 'run_dev_pipeline') as run_dev, patch.object(nodes, 'run_distilled_pipeline') as run_dist:
            for model, mode in ((dev, 'custom distilled'), (distilled, 'custom dev'), (dmd, 'custom dev')):
                with self.subTest(mode=mode, model=model), self.assertRaises(ValueError):
                    nodes.SDMLXLTX2Sampler().sample(model, h, h, h, model, 42, mode, 17, 2., .5)
            for mode in ('custom distilled', 'custom dev'):
                with self.assertRaisesRegex(ValueError, 'fixed recipe'):
                    nodes.SDMLXLTX2Sampler().sample(distilled, h, h,
                        h | dict(pipeline_contract=nodes.KEYFRAME_PIPELINE_CONTRACT), distilled,
                        42, mode, 17, 2., .5)
            run_dev.assert_not_called()
            run_dist.assert_not_called()

    def test_explicit_custom_external_curves_and_refinement_off(self):
        h = dict(model_family='ltx2', text='p')
        model = h | dict(pipeline_contract='native_distilled')
        first = torch.tensor([1., .6, .2, 0.])
        for second in (torch.tensor([.7, .3, 0.]), torch.tensor([0.])):
            with patch.object(nodes, 'run_distilled_pipeline', return_value=(1, 2, 3)) as run:
                nodes.SDMLXLTX2Sampler().sample(model, h, h, h, model, 42, 'custom distilled', 17, 2., .5,
                    stage1_steps=99, stage2_steps=99, sigmas=first, refine_sigmas=second)
            self.assertEqual(run.call_args.kwargs['sampling']['stage1_sigmas'], first.tolist())
            self.assertEqual(run.call_args.kwargs['sampling']['stage2_sigmas'], second.tolist())
        with self.assertRaisesRegex(ValueError, 'one stage'):
            nodes.SDMLXLTX2Sampler().sample(model | dict(pipeline_contract='dev_cfg'), h, h, h,
                model, 42, 'custom dev', 17, 2., .5, refine_sigmas=torch.tensor([.7, 0.]))

    def test_comfy_default_and_custom_share_the_accepted_recipe(self):
        base = sampling.sampling_plan(sampling.COMFY, resolution_mode="Half → Full")
        self.assertEqual(sampling.sampling_plan("distilled", resolution_mode="Half → Full"), base)
        self.assertEqual(sampling.sampling_plan("custom", resolution_mode="Half → Full"), base)
        old = sampling.sampling_plan(sampling.CUSTOM, 8, 0)
        self.assertEqual(old["stage1_sigmas"], list(sampling.STAGE1))
        self.assertNotIn("image_preparation", old)
        self.assertEqual(sampling.sampling_plan("custom", 8, 0)["stage2_sigmas"], [0.])

    def test_real_comfy_sigmas_override_intervals_without_mutation(self):
        from comfy_extras.nodes_custom_sampler import ManualSigmas
        first = ManualSigmas.execute("1, .8, .4, .1, 0")[0]
        second = ManualSigmas.execute(".7, .2, 0")[0]
        original = first.clone()
        for mode in ("distilled", "custom"):
            plan = sampling.sampling_plan(mode, 99, 0, sigmas=first, refine_sigmas=second)
            self.assertEqual(plan["stage1_sigmas"], first.tolist())
            self.assertEqual(plan["stage2_sigmas"], second.tolist())
        self.assertTrue(torch.equal(first, original))
        plan = sampling.sampling_plan("custom", refine_sigmas=torch.tensor([0.]))
        self.assertEqual(plan["stage2_sigmas"], [0.])
        with self.assertRaises(ValueError):
            sampling.sampling_plan("distilled", refine_sigmas=torch.tensor([0.]))

    def test_invalid_curves_fail_before_loading_weights(self):
        invalid = [[], [0.], [1., .4], [1., .5, .5, 0.], [1., -.1, 0.],
                   [1., float("nan"), 0.], [1., float("inf"), 0.], [.9, .2, 0.],
                   [[1., 0.]], [True, False], torch.tensor([[1., 0.]]), torch.tensor([1, 0])]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                sampling.external_sigmas(value)
        with patch.object(rt, "resolve_gemma_model_id", side_effect=AssertionError("must not resolve/load")):
            with self.assertRaises(ValueError):
                rt.run_dev_pipeline({}, {}, {}, {}, {}, 42, 30, 3., 1., sigmas=[1., .2])

    def test_new_modes_route_by_model_contract_and_preserve_legacy_api(self):
        h = dict(model_family="ltx2", text="p")
        dev = dict(model_family="ltx2", pipeline_contract="dev_cfg")
        distilled = dict(model_family="ltx2", pipeline_contract="native_distilled")
        dmd = dev | dict(execution_pipeline_contract="transient_merged_distilled", runtime_dmd={})
        for model in (distilled, dmd):
            for mode in ("distilled", "custom"):
                with patch.object(nodes, "run_distilled_pipeline", return_value=(1, 2, 3)) as run:
                    nodes.SDMLXLTX2Sampler().sample(model, h, h, h, model, 42, mode, 17, 2., .5)
                plan = run.call_args.kwargs["sampling"]
                self.assertEqual(plan["resolution_mode"], "Half → Full")
                self.assertEqual(plan["stage2_sigmas"], list(sampling.COMFY_STAGE2))
        for mode in ("dev", "custom"):
            with patch.object(nodes, "run_dev_pipeline", return_value=(1, 2, 3)) as run:
                nodes.SDMLXLTX2Sampler().sample(dev, h, h, h, dev, 42, mode, 17, 2., .5)
            self.assertEqual(run.call_args.args[-3:], (30, 3., 1.) if mode == "dev" else (17, 2., .5))
        for model, mode in ((dev, "distilled"), (distilled, "dev"), (dmd, "dev")):
            with self.assertRaises(ValueError):
                nodes.SDMLXLTX2Sampler().sample(model, h, h, h, model, 42, mode, 30, 3., 1.)
        with patch.object(nodes, "run_distilled_pipeline", return_value=(1, 2, 3)) as run:
            nodes.SDMLXLTX2Sampler().sample(distilled, h, h, h, distilled, 42, "model standard", 30, 3., 1.)
        self.assertEqual(run.call_args.kwargs, {}, "old omitted-resolution API retains native dispatch")

    def test_connected_curves_override_preset_counts_and_reject_missing_stage(self):
        h = dict(model_family="ltx2", text="p")
        model = h | dict(pipeline_contract="native_distilled")
        first, second = torch.tensor([1., .4, 0.]), torch.tensor([.7, .2, 0.])
        with patch.object(nodes, "run_distilled_pipeline", return_value=(1, 2, 3)) as run:
            nodes.SDMLXLTX2Sampler().sample(model, h, h, h, model, 42, "distilled", 30, 3., 1.,
                                           sigmas=first, refine_sigmas=second)
        self.assertEqual(run.call_args.kwargs["sampling"]["stage1_sigmas"], first.tolist())
        self.assertEqual(run.call_args.kwargs["sampling"]["stage2_sigmas"], second.tolist())
        dev = model | dict(pipeline_contract="dev_cfg")
        with patch.object(nodes, "run_dev_pipeline", return_value=(1, 2, 3)) as run:
            nodes.SDMLXLTX2Sampler().sample(dev, h, h, h, dev, 42, "custom", 30, 3., 1., sigmas=first)
        self.assertEqual(run.call_args.kwargs["sigmas"], first.tolist())
        for base, latent in ((dev, h), (model, h | dict(pipeline_contract=nodes.KEYFRAME_PIPELINE_CONTRACT))):
            with self.assertRaisesRegex(ValueError, "one stage|fixed"):
                nodes.SDMLXLTX2Sampler().sample(base, h, h, latent, base, 42, "distilled" if base is model else "dev",
                                               30, 3., 1., refine_sigmas=second)

    def test_actual_tiny_dev_loop_uses_external_curve_and_preserves_default_bytes(self):
        activate_vendored_ltx2_runtime()
        from ltx_pipelines_mlx.ti2vid_one_stage import TI2VidOneStagePipeline
        from ltx_core_mlx.components.guiders import MultiModalGuiderParams
        class Model:
            def __init__(self): self.times = []
            def __call__(self, video_latent, audio_latent, timestep, **kw):
                self.times.append(float(timestep[0].item()))
                return video_latent * .1, audio_latent * .2
        with tempfile.TemporaryDirectory() as temp:
            pipe = TI2VidOneStagePipeline(temp, low_memory=False)
            pipe.dit = Model(); pipe.vae_encoder = object()
            pipe.load = lambda: None
            pipe._pre_denoise_flush = lambda *a: None
            pipe._encode_text_with_negative = lambda p: tuple(mx.ones((1, 2, 4)) for _ in range(4))
            guidance = MultiModalGuiderParams(cfg_scale=1., stg_scale=0., rescale_scale=0., modality_scale=1.)
            kw = dict(prompt="p", height=64, width=64, num_frames=9, frame_rate=24., seed=42,
                      num_steps=3, video_guider_params=guidance, audio_guider_params=guidance)
            normal = pipe.generate_one_stage_dev(**kw)
            before = Path(os.environ.get('SDMLX_LTX_ORIGINAL_DEV_PIPELINE',
                str(Path(__file__).resolve().parents[2]/'lab_snapshots/2026-10-16-ltx-sampler-modes/before/vendor/ti2vid_one_stage.py')))
            spec = importlib.util.spec_from_file_location('ltx_pipelines_mlx._before_dev_sigmas', before)
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            expected = module.TI2VidOneStagePipeline.generate_one_stage_dev(pipe, **kw)
            for a, b in zip(normal, expected):
                np.testing.assert_array_equal(np.asarray(a.view(mx.uint8)), np.asarray(b.view(mx.uint8)))
            pipe.dit.times.clear()
            curves = [1., .6, .2, 0.]
            with patch('ltx_pipelines_mlx.ti2vid_one_stage.ltx2_schedule', side_effect=AssertionError("explicit curve must win")):
                result = pipe.generate_one_stage_dev(**kw, sigmas=curves)
            mx.eval(result)
            np.testing.assert_allclose(pipe.dit.times, curves[:-1], atol=.004, rtol=0.)

