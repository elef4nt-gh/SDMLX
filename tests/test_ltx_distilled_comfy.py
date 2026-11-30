"""Small source-contract tests: no trained models, downloads or video jobs."""
import tempfile
from pathlib import Path
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import torch

from .. import ltx2_sampling as sampling, ltx2_nodes as nodes, ltx2_runtime as rt
from ..ltx2_comfy_image import ComfyImagePreparation
from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime


class ComfyPresetTests(unittest.TestCase):
    def test_fixed_curves_ignore_stale_custom_values_without_changing_old_plans(self):
        plan = sampling.sampling_plan(sampling.COMFY, 12, 0, "bad", "bad", "linear")
        self.assertEqual(plan["stage1_sigmas"], list(sampling.STAGE1))
        self.assertEqual(plan["stage2_sigmas"], [.85, .7250, .4219, 0.])
        self.assertEqual(plan["methods"], ("euler", "euler"))
        self.assertEqual(plan["stage2_image_strength"], 1.)
        for mode in ("model standard", sampling.CUSTOM):
            old = sampling.sampling_plan(mode)
            self.assertEqual(old["stage2_sigmas"], list(sampling.STAGE2))
            self.assertNotIn("image_preparation", old)
            self.assertNotIn("stage2_image_strength", old)

    def test_model_dispatch_geometry_and_fixed_recipe_rejection(self):
        text = dict(model_family="ltx2", text="p")
        models = [dict(model_family="ltx2", pipeline_contract=c) for c in
                  ("native_distilled", "merged_distilled")]
        models.append(dict(model_family="ltx2", pipeline_contract="dev_cfg",
                           execution_pipeline_contract="transient_merged_distilled", runtime_dmd={}))
        for model in models:
            for resolution in ("legacy", "Half → Full", "Full"):
                with patch.object(nodes, "run_distilled_pipeline", return_value=(1, 2, 3)) as run:
                    result = nodes.SDMLXLTX2Sampler().sample(
                        model, text, text, text, model, 42, sampling.COMFY, 99, 9., 9.,
                        stage1_steps=12, stage2_steps=0, resolution_mode=resolution)
                self.assertEqual(result, (1, 2, 3))
                plan = run.call_args.kwargs["sampling"]
                self.assertEqual(plan["resolution_mode"], "Full" if resolution == "Full" else "Half → Full")
                self.assertEqual(plan["stage2_sigmas"], list(sampling.COMFY_STAGE2))
        with self.assertRaisesRegex(ValueError, "needs a Distilled"):
            rt.resolve_ltx2_sampler_request(dict(model_family="ltx2", pipeline_contract="dev_cfg"),
                                           sampling.COMFY, 8, 1., 0.)
        for model, latent in ((models[0] | dict(model_version="2.5"), text),
                              (models[0], text | dict(pipeline_contract="keyframe_interpolation")),
                              (models[0], text | dict(best_faceid=dict(profile="character sheet"))),
                              (models[0], text | dict(msr=dict(profile="author recipe")))):
            expected=("Lab-only" if latent.get('msr') and
                      not Path(nodes.__file__).with_name('ltx2_lab_nodes.py').is_file()
                      else "shared LTX-2.3 preset")
            with self.assertRaisesRegex(ValueError, expected):
                nodes.SDMLXLTX2Sampler().sample(model, text, text, latent, model, 42,
                                               sampling.COMFY, 8, 1., 0.)

    def test_preparation_matches_actual_comfy_nodes_before_vae_boundary(self):
        from comfy_extras.nodes_post_processing import ResizeImageMaskNode
        from comfy_extras.nodes_lt import LTXVPreprocess
        from comfy.utils import common_upscale
        image = torch.linspace(0, 1, 97 * 131 * 3).reshape(1, 97, 131, 3)
        original = image.clone()
        for width, height in ((1280, 720), (448, 704)):
            expected = ResizeImageMaskNode.execute(image, "lanczos", dict(
                resize_type="scale dimensions", width=width, height=height, crop="center"))[0]
            expected = ResizeImageMaskNode.execute(expected, "area", dict(
                resize_type="scale longer dimension", longer_size=1536))[0]
            expected = LTXVPreprocess.execute(expected, 18)[0]
            prepared = ComfyImagePreparation(image, width, height)
            self.assertTrue(torch.equal(prepared.pixels, expected))
            for w, h in ((64, 96), (128, 192)):
                pixels = common_upscale(expected.movedim(-1, 1), w, h, "bilinear", "center")
                boundary = mx.array((pixels * 2 - 1).contiguous().numpy()).astype(mx.bfloat16)
                actual = prepared(SimpleNamespace(path="must-not-read", crf=99), h, w)
                np.testing.assert_array_equal(np.asarray(actual.view(mx.uint8)), np.asarray(boundary.view(mx.uint8)))
        self.assertTrue(torch.equal(image, original))

    def test_runtime_supplies_preparation_only_for_new_preset_with_image(self):
        class Pipeline:
            def __init__(self, *a, **kw):
                self.video_decoder_block = SimpleNamespace(free=lambda: None)
                self.audio_decoder_block = SimpleNamespace(free=lambda: None)
            def generate_two_stage(self, **kw):
                calls.append(kw)
                return mx.zeros(1), mx.zeros(1)
        calls = []
        model = dict(model_family="ltx2", model_dir="fixture", pipeline_contract="native_distilled")
        text = dict(model_family="ltx2", text="p")
        image = torch.zeros(1, 32, 48, 3)
        latent = dict(model_family="ltx2", width=64, height=64, requested_width=80,
                      requested_height=70, frames=9, frame_rate=24., image_strength=.7)
        with patch.dict(sys.modules, {"ltx_pipelines_mlx": SimpleNamespace(DistilledPipeline=Pipeline)}), \
             patch.object(rt, "validate_runtime_versions"), patch.object(rt, "configure_ltx2_pipeline_loras"), \
             patch.object(rt, "resolve_gemma_model_id", return_value="fixture"), \
             patch.object(rt, "_release_generation_components"), \
             patch.object(rt, "_comfy_progress", side_effect=lambda **k: nullcontext()), \
             patch.object(rt, "_decode_outputs", return_value=(torch.zeros(9, 64, 64, 3), {})), \
             patch.object(rt, "configure_ltx_image_ffmpeg"), \
             patch.object(sampling.DistilledControl, "prepare"), \
             patch.object(sampling.DistilledControl, "kwargs", return_value={}), \
             patch(f"{rt.__package__}.ltx2_comfy_image.ComfyImagePreparation", return_value="prepared") as prep:
            for mode, start in ((sampling.COMFY, image), (sampling.COMFY, None), ("model standard", image)):
                rt.run_distilled_pipeline(model, text, latent | dict(image=start), model, 42,
                                           sampling=sampling.sampling_plan(mode))
        prep.assert_called_once()
        self.assertIs(prep.call_args.args[0], image)
        self.assertEqual(prep.call_args.args[1:], (80, 70))
        self.assertEqual(calls[0]["image_preprocessor"], "prepared")
        self.assertEqual(calls[0]["images"][0].strength, .7)
        self.assertEqual(calls[0]["stage2_image_strength"], 1.)
        for call in calls[1:]:
            self.assertNotIn("image_preprocessor", call)
            self.assertNotIn("stage2_image_strength", call)

    def test_native_two_stages_preprocess_and_strength_do_not_mutate_stage1(self):
        activate_vendored_ltx2_runtime()
        from ltx_pipelines_mlx.distilled import DistilledPipeline
        from ltx_pipelines_mlx.utils.args import ImageConditioningInput
        from ltx_pipelines_mlx.utils.helpers import create_noised_state
        from ltx_pipelines_mlx.utils import _orchestration
        class Model:
            def __call__(self, video_latent, audio_latent, **kw):
                return video_latent * .1, audio_latent * .2
        for full in (False, True):
            for strength in (0., .7, 1.):
                with tempfile.TemporaryDirectory() as temp:
                    pipe = DistilledPipeline(temp, low_memory=False)
                    pipe.dit = Model()
                    encoded, prepared, conditions = [], [], []
                    def encode(pixels):
                        encoded.append(pixels.shape)
                        return mx.full((1, 128, 1, pixels.shape[-2]//32, pixels.shape[-1]//32), .25)
                    pipe.vae_encoder = SimpleNamespace(encode=encode, denormalize_latent=lambda x: x, normalize_latent=lambda x: x)
                    pipe.upsampler = lambda x: mx.repeat(mx.repeat(x, 2, axis=-1), 2, axis=-2)
                    pipe.load = lambda **kw: None
                    pipe._load_text_encoder = lambda: None
                    pipe._encode_text = lambda p: (mx.ones((1, 2, 4)), mx.ones((1, 2, 4)))
                    pipe._pre_denoise_flush = lambda *a: None
                    def preprocess(img, enc_h, enc_w):
                        prepared.append((img.path, enc_h, enc_w))
                        return mx.ones((1, 3, enc_h, enc_w))
                    original = _orchestration.combined_image_conditionings
                    def capture(*a, **kw):
                        result = original(*a, **kw)
                        conditions.extend(result)
                        return result
                    masks = []
                    def noise(*a, **kw):
                        state = create_noised_state(*a, **kw)
                        if kw.get("conditionings"):
                            masks.append(float(state.denoise_mask[0, 0, 0].item()))
                        return state
                    with patch.object(_orchestration, "combined_image_conditionings", side_effect=capture), \
                         patch("ltx_pipelines_mlx.distilled.create_noised_state", side_effect=noise), \
                         patch("ltx_pipelines_mlx.utils.media_io.load_image_and_preprocess", side_effect=AssertionError("no native CRF33 loader")):
                        video, audio = pipe.generate_two_stage(
                            "p", height=64, width=64, num_frames=9, frame_rate=24., seed=42,
                            full_resolution=full, images=[ImageConditioningInput("not-a-file", 0, strength)],
                            image_preprocessor=preprocess, stage2_image_strength=1.,
                            stage1_sigmas=list(sampling.STAGE1), stage2_sigmas=list(sampling.COMFY_STAGE2))
                        mx.eval(video, audio)
                    self.assertEqual(len(encoded), 1 if full else 2)
                    self.assertEqual(prepared[0][1:], (64, 64) if full else (32, 32))
                    self.assertEqual(prepared[-1][1:], (64, 64))
                    self.assertTrue(all(item.strength == strength for item in conditions))
                    self.assertAlmostEqual(masks[0], 1-strength, places=6)
                    self.assertEqual(masks[-1], 0.)
                    np.testing.assert_array_equal(np.asarray(video[:, :, 0].astype(mx.float32)), .25)

