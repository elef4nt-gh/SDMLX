"""Real crop/composite CPU tensors; AST-loaded code, no Suite/Comfy/MLX import."""
import ast
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image


SUITE = Path(os.environ.get("SDMLX_TEST_SUITE", Path(__file__).resolve().parents[1]))


def extract(path, names, namespace):
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if getattr(n, "name", None) in names]
    exec(compile(tree, str(path), "exec"), namespace)


class Qwen21DetailerCPUTests(unittest.TestCase):
    def setUp(self):
        self.package = types.ModuleType("qwen21_detailer_fixture")
        self.package.__path__ = []
        self.nodes = types.ModuleType(self.package.__name__ + ".nodes")
        self.nodes.__dict__.update(
            torch=torch, np=np, math=math, Image=Image,
            HIRES_RESIZE_METHODS=["lanczos", "bicubic", "bilinear"],
            SPEED_PATCH_NONE="None", SDMLX_VERBOSE_LOGS=False, is_mlx_array=lambda _: False,
            SDXL_ONLY_SAMPLERS=("dpmpp_2m_sde",),
        )
        extract(SUITE / "nodes.py", {
            "mask_to_chw", "normalize_nonempty_mask", "mask_bounds",
            "crop_bbox_by_factor", "align_bbox_size_to_multiple", "round_up_to_multiple",
            "detailer_guide_render_size", "resize_image_tensor", "composite_inpaint_detailer_crop",
            "sdmlx_tensor_check_mask", "sdmlx_tensor_gaussian_blur_mask", "speed_patch_override",
            "_canonical_sdmlx_family", "sdmlx_runtime_family", "require_sdmlx_family",
            "sdmlx_conditioning_family", "require_sdmlx_runtime_pairing", "require_family_sampler",
            "SDMLX_InpaintDetailer",
        }, self.nodes.__dict__)
        self.nodes.restore_paired_mask_editor_source = Mock(side_effect=lambda img, *_, **__: (img, None))
        self.qwen = types.ModuleType(self.package.__name__ + ".qwen21_nodes")
        self.nodes.__package__ = self.qwen.__package__ = self.package.__name__
        self.qwen.__dict__.update(torch=torch, math=math, Path=Path, FAMILY="qwen21")
        extract(SUITE / "qwen21_nodes.py", {"require_component", "detail_inpaint",
                 "prepare_detailer_references", "SDMLXQwen21Inpaint"}, self.qwen.__dict__)
        self.modules = patch.dict(sys.modules, {
            self.package.__name__: self.package,
            self.nodes.__name__: self.nodes,
            self.qwen.__name__: self.qwen,
        })
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.clip = {"type": "qwen21", "component": "clip", "source": "/selected/encoder"}
        self.vae = {"type": "qwen21", "component": "vae", "source": "/selected/vae"}
        self.model = {"model_family": "qwen21", "source": "/selected/model"}
        self.positive = {"model_family": "qwen21", "deferred": True, "clip": self.clip, "prompt": "Edit the white region of <image2> in <image1>."}
        self.negative = {**self.positive, "prompt": ""}
        image = torch.linspace(0, 1, 75 * 101 * 3).reshape(1, 75, 101, 3)
        mask = torch.zeros((1, 75, 101)); mask[:, 22:35, 43:56] = 1.
        self.kw = dict(mlx_model=self.model, mlx_vae=self.vae, positive=self.positive,
            negative=self.negative, image=image, mask=mask, crop=2., guide_size=64.,
            guide_size_for=True, max_size=128., resize_method="bilinear",
            soft_mask=0, soft_mask_strength=1., crop_blend=0, denoise=1., seed=43,
            steps=25, cfg=1., sampler_name="euler", scheduler="simple", force_no_cfg=False,
            speed_patch="None", patch_strength=1., spectrum_acceleration="off",
            max_megapixels=1., preview=False)

        def condition(clip, prompt, negative, *, vae, resolution, images, skip_negative=False):
            h, w = images["image_1"].shape[1:3]
            pos = {"prompt": prompt, "family": "qwen21"}
            neg = {"prompt": negative, "family": "qwen21"}
            return pos, neg, {"samples": torch.zeros((1, 64, h // 16, w // 16)), "model_family": "qwen21"}

        def sample(model, vae, pos, neg, latent, *args, **kwargs):
            h, w = latent["samples"].shape[-2:]
            return torch.ones((1, h * 16, w * 16, 4)), {}

        self.qwen.condition = Mock(side_effect=condition)
        self.qwen.sample = Mock(side_effect=sample)

    def run_detail(self, **changes):
        return self.qwen.detail_inpaint(**{**self.kw, **changes})

    def test_crop_references_are_local_same_geometry_and_32_grid(self):
        output = self.run_detail()
        c = self.qwen.condition.call_args
        refs = c.kwargs["images"]
        self.assertEqual(c.kwargs["resolution"], 0)
        self.assertIs(c.kwargs["vae"], self.vae)
        self.assertEqual(list(refs), ["image_1", "image_2"])
        self.assertEqual(refs["image_1"].shape, refs["image_2"].shape)
        h, w = refs["image_1"].shape[1:3]
        self.assertEqual((h % 32, w % 32), (0, 0))
        self.assertGreater(h, 26)
        self.assertGreater(w, 26)
        self.assertLess(float(refs["image_2"].min()), 1.)
        self.assertEqual(output.shape, self.kw["image"].shape)
        self.assertNotIn("noise_mask", self.qwen.sample.call_args.args[4])
        expected = self.kw["image"].clone(); expected[self.kw["mask"].bool()] = 1.
        self.assertTrue(torch.equal(output, expected))

    def test_mask_at_original_edge_and_odd_image_size(self):
        mask = torch.zeros_like(self.kw["mask"]); mask[:, :7, -9:] = 1.
        output = self.run_detail(mask=mask)
        self.assertTrue(torch.equal(output[~mask.bool()], self.kw["image"][~mask.bool()]))
        self.assertTrue(torch.equal(output[mask.bool()], torch.ones_like(output[mask.bool()])))

    def test_identity_model_preserves_coordinates_through_crop_resize_and_stitch(self):
        def echo_reference(*_args, **_kwargs):
            rgb = self.qwen.condition.call_args.kwargs['images']['image_1']
            return torch.cat((rgb, torch.ones_like(rgb[..., :1])), dim=-1), {}
        self.qwen.sample.side_effect = echo_reference
        h, w = 111, 173
        yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing='ij')
        image = torch.stack((xx, yy, torch.full_like(xx, .25)), dim=-1)[None]
        for region in ((22, 40, 73, 90), (0, 13, 0, 17), (96, 111, 157, 173)):
            mask = torch.zeros((1, h, w)); y0, y1, x0, x1 = region
            mask[:, y0:y1, x0:x1] = 1.
            for method in ('bilinear', 'lanczos'):
                with self.subTest(region=region, method=method):
                    output = self.run_detail(image=image, mask=mask, resize_method=method)
                    delta = (output - image)[mask.bool()]
                    # R/G encode absolute x/y; an axis swap or multi-pixel
                    # translation cannot hide behind a constant-colour fixture.
                    self.assertLess(float(delta[:, 0].abs().max()) * (w - 1), 1.)
                    self.assertLess(float(delta[:, 1].abs().max()) * (h - 1), 1.)
                    self.assertTrue(torch.equal(output[~mask.bool()], image[~mask.bool()]))

    def test_logged_full_canvas_identity_case_has_no_stitch_offset(self):
        def echo_reference(*_args, **_kwargs):
            rgb = self.qwen.condition.call_args.kwargs['images']['image_1']
            return torch.cat((rgb, torch.ones_like(rgb[..., :1])), dim=-1), {}
        self.qwen.sample.side_effect = echo_reference
        image = torch.rand((1, 1248, 832, 3), generator=torch.Generator().manual_seed(9))
        mask = torch.zeros((1, 1248, 832)); mask[:, 400:800, 300:600] = 1.
        output = self.run_detail(image=image, mask=mask, crop=4., guide_size=512.,
                                 max_size=1024., max_megapixels=4.5, resize_method='lanczos')
        rgb = self.qwen.condition.call_args.kwargs['images']['image_1']
        self.assertEqual(tuple(rgb.shape), (1, 1248, 832, 3))
        self.assertTrue(torch.equal(output, image))

    def test_empty_mask_skips_conditioning_and_sampling(self):
        output = self.run_detail(mask=torch.zeros_like(self.kw["mask"]))
        self.assertTrue(torch.equal(output, self.kw["image"]))
        self.qwen.condition.assert_not_called(); self.qwen.sample.assert_not_called()

    def test_soft_input_mask_is_used_for_final_blend(self):
        mask = self.kw["mask"].clone(); mask[:, 23:25, 44:46] = .25
        output = self.run_detail(mask=mask)
        expected = self.kw["image"] * (1. - mask[..., None]) + mask[..., None]
        self.assertTrue(torch.equal(output, expected))

    def test_crop_blend_uses_shared_mask_feather_without_full_crop_paste(self):
        output = self.run_detail(crop_blend=1)
        self.assertTrue(torch.equal(output[:, 0], self.kw["image"][:, 0]))
        self.assertTrue(torch.equal(output[:, :, 0], self.kw["image"][:, :, 0]))
        self.assertFalse(torch.equal(output, self.kw["image"]))

    def test_changed_prompt_and_seed_rebuild_conditioning(self):
        self.run_detail()
        positive = {**self.positive, "prompt": "Different edit"}
        self.run_detail(positive=positive, seed=99)
        self.assertEqual(self.qwen.condition.call_count, 2)
        self.assertEqual(self.qwen.condition.call_args.args[1], "Different edit")
        self.assertEqual(self.qwen.sample.call_args.args[5], 99)

    def test_skip_negative_only_when_effective_cfg_is_one(self):
        self.run_detail(cfg=1.)
        self.assertTrue(self.qwen.condition.call_args.kwargs['skip_negative'])
        self.run_detail(cfg=2.)
        self.assertNotIn('skip_negative',self.qwen.condition.call_args.kwargs)
        self.run_detail(cfg=2.,force_no_cfg=True)
        self.assertTrue(self.qwen.condition.call_args.kwargs['skip_negative'])

    def test_sdxl_only_options_and_partial_denoise_fail_before_inference(self):
        for change in [dict(denoise=.5),
                       dict(soft_mask=1), dict(soft_mask_strength=.5),
                       dict(spectrum_acceleration="fast"), dict(spectrum_acceleration_advanced={})]:
            with self.subTest(change=change), self.assertRaises(ValueError): self.run_detail(**change)
        self.qwen.condition.assert_not_called(); self.qwen.sample.assert_not_called()

    def test_preencoded_references_and_mismatched_encoder_are_rejected(self):
        for change in [dict(positive={"prompt": "encoded", "reference_latents": []}),
                       dict(negative={**self.negative, "clip": {**self.clip, "source": "/other"}}),
                       dict(positive={**self.positive, "clip": {**self.clip, "type": "qwen"}})]:
            with self.subTest(change=change), self.assertRaises(ValueError): self.run_detail(**change)
        self.qwen.condition.assert_not_called()

    def test_preview_flag_reaches_existing_qwen_sampler(self):
        self.run_detail(preview=True)
        self.assertIs(self.qwen.sample.call_args.kwargs['preview'], True)

    def test_budget_batch_and_nonfinite_input_reject_before_inference(self):
        image = self.kw["image"].clone(); image[0, 0, 0, 0] = float("nan")
        for change in [dict(guide_size=4096., max_size=4096.),
                       dict(image=self.kw["image"].repeat(2, 1, 1, 1)),
                       dict(mask=self.kw["mask"].repeat(2, 1, 1)), dict(image=image)]:
            with self.subTest(change=list(change)), self.assertRaises(ValueError): self.run_detail(**change)
        self.qwen.condition.assert_not_called()

    def test_nonfinite_and_changed_generated_canvas_are_rejected(self):
        for value in [torch.full((1, 128, 128, 4), float("nan")), torch.zeros((1, 32, 32, 4))]:
            self.qwen.sample.side_effect = None; self.qwen.sample.return_value = (value, {})
            with self.subTest(shape=value.shape), self.assertRaises(ValueError): self.run_detail()

    def test_source_restore_and_connected_patch_override_are_preserved(self):
        original = torch.zeros_like(self.kw["image"])
        self.nodes.restore_paired_mask_editor_source.side_effect = lambda *_: (original, None)
        self.run_detail(unique_id="8", prompt={"graph": "fixture"}, speed_patch_input="connected-patch")
        self.assertEqual(self.nodes.restore_paired_mask_editor_source.call_args.args[1:], ({"graph": "fixture"}, "8"))
        self.assertEqual(self.qwen.sample.call_args.kwargs["speed_patch"], "connected-patch")

    def test_existing_detailer_dispatches_qwen_before_sdxl_configuration(self):
        self.qwen.detail_inpaint = Mock(return_value=torch.zeros((1, 1, 1, 3)))
        self.nodes.configure_mlx_memory_limits = Mock(side_effect=AssertionError("must not enter SDXL"))
        result = self.nodes.SDMLX_InpaintDetailer().detail(**self.kw)
        self.assertIs(result[0], self.qwen.detail_inpaint.return_value)
        self.assertIs(self.qwen.detail_inpaint.call_args.kwargs['qwen_realign'], True)
        setup = {'family': 'qwen21', 'realign': False, 'references': []}
        self.nodes.SDMLX_InpaintDetailer().detail(**self.kw, qwen_setup=setup)
        self.assertIs(self.qwen.detail_inpaint.call_args.kwargs['qwen_realign'], False)
        self.assertIs(self.qwen.detail_inpaint.call_args.kwargs['qwen_setup'], setup)
        self.nodes.configure_mlx_memory_limits.assert_not_called()
        with self.assertRaises(RuntimeError):
            self.nodes.SDMLX_InpaintDetailer().detail(**{**self.kw, "mlx_vae": {"type": "sdxl"}})

    def test_sdxl_dispatch_still_enters_existing_body(self):
        self.nodes.configure_mlx_memory_limits = Mock(side_effect=RuntimeError("existing SDXL entry"))
        kwargs = {**self.kw, "mlx_model": {"type": "sdxl"}, "mlx_vae": {"type": "sdxl"},
                  "positive": {"model_family": "sdxl"}, "negative": {"model_family": "sdxl"}}
        with self.assertRaisesRegex(RuntimeError, "existing SDXL entry"):
            self.nodes.SDMLX_InpaintDetailer().detail(**kwargs)
        with self.assertRaisesRegex(ValueError, 'only available for Qwen'):
            self.nodes.SDMLX_InpaintDetailer().detail(**kwargs, qwen_setup={'family': 'qwen21'})
        self.qwen.condition.assert_not_called()

    def test_setup_routes_two_independent_references_in_order(self):
        first = torch.full((1, 80, 60, 3), .2)
        second = torch.full((1, 1025, 256, 4), .7)
        setup_node = self.qwen.SDMLXQwen21Inpaint()
        image, mask, setup = setup_node.prepare(self.kw['image'], self.kw['mask'], True, first, second,
                                                unique_id='42', prompt={'graph': 'fixture'})
        self.nodes.restore_paired_mask_editor_source.assert_called_once_with(self.kw['image'], {'graph': 'fixture'}, '42')
        self.assertIs(image, self.kw['image']); self.assertIs(mask, self.kw['mask'])
        self.run_detail(image=image, mask=mask, qwen_setup=setup)
        refs = self.qwen.condition.call_args.kwargs['images']
        self.assertEqual(list(refs), ['image_1', 'image_2', 'image_3', 'image_4'])
        self.assertTrue(torch.equal(refs['image_3'], first))
        self.assertEqual(max(refs['image_4'].shape[1:3]), 1024)
        self.assertEqual(refs['image_4'].shape[-1], 4)
        self.assertEqual(refs['image_1'].shape, refs['image_2'].shape)

    def test_setup_second_reference_alone_becomes_image_three(self):
        ref = torch.ones((1, 48, 32, 3))
        _, _, setup = self.qwen.SDMLXQwen21Inpaint().prepare(self.kw['image'], self.kw['mask'],
                                                              reference_image_2=ref)
        self.run_detail(qwen_setup=setup)
        refs = self.qwen.condition.call_args.kwargs['images']
        self.assertEqual(list(refs), ['image_1', 'image_2', 'image_3'])
        self.assertTrue(torch.equal(refs['image_3'], ref))

    def test_setup_is_a_direct_mask_editor_recovery_consumer(self):
        extract(SUITE / 'nodes.py', {'_prompt_node', 'paired_mask_editor_image_selection'}, self.nodes.__dict__)
        prompt = {'6': {'class_type': 'LoadImage', 'inputs': {'image': 'clipspace-painted-masked-123.png [input]'}},
                  '8': {'class_type': 'SDMLXQwen21Inpaint', 'inputs': {'image': ['6', 0], 'mask': ['6', 1]}},
                  '9': {'class_type': 'SDMLX_InpaintDetailer', 'inputs': {'image': ['8', 0], 'mask': ['8', 1]}}}
        restored = torch.zeros_like(self.kw['image'])
        def restore(image, graph, node_id):
            self.assertEqual(self.nodes.paired_mask_editor_image_selection(graph, node_id),
                             'clipspace-painted-masked-123.png [input]')
            return restored, True
        self.nodes.restore_paired_mask_editor_source.side_effect = restore
        image, _, _ = self.qwen.SDMLXQwen21Inpaint().prepare(self.kw['image'], self.kw['mask'],
                                                               prompt=prompt, unique_id='8')
        self.assertIs(image, restored)

    def test_bad_reference_is_rejected_before_conditioning(self):
        for ref in (torch.zeros((2, 32, 32, 3)), torch.zeros((1, 32, 32, 1)),
                    torch.full((1, 32, 32, 3), float('nan'))):
            with self.subTest(shape=ref.shape), self.assertRaises(ValueError):
                self.run_detail(qwen_setup={'family': 'qwen21', 'realign': True, 'references': [ref]})
        self.qwen.condition.assert_not_called()

    def test_setup_to_detailer_end_to_end_and_realign_override(self):
        reference = torch.full((1, 64, 48, 3), .6)
        image, mask, setup = self.qwen.SDMLXQwen21Inpaint().prepare(
            self.kw['image'], self.kw['mask'], True, reference)
        fake = types.ModuleType(self.package.__name__ + '.qwen21_realign')
        fake.align_generated_crop = Mock(side_effect=lambda edit, src: (edit, 'fixture'))
        with patch.dict(sys.modules, {fake.__name__: fake}):
            result, = self.nodes.SDMLX_InpaintDetailer().detail(
                **{**self.kw, 'image': image, 'mask': mask}, qwen_setup=setup)
            fake.align_generated_crop.assert_called_once()
            self.assertTrue(torch.equal(result[mask == 0], image[mask == 0]))
            self.assertTrue(torch.equal(self.qwen.condition.call_args.kwargs['images']['image_3'], reference))
            setup['realign'] = False
            self.nodes.SDMLX_InpaintDetailer().detail(
                **{**self.kw, 'image': image, 'mask': mask}, qwen_setup=setup)
            fake.align_generated_crop.assert_called_once()

    def test_setup_public_socket_contract(self):
        cls = self.qwen.SDMLXQwen21Inpaint
        schema = cls.INPUT_TYPES()
        self.assertTrue(schema['required']['realign'][1]['default'])
        self.assertEqual(set(schema['optional']), {'reference_image_1', 'reference_image_2',
                                                   'reference_mask_1', 'reference_mask_2'})
        self.assertEqual(cls.RETURN_TYPES, ('IMAGE', 'MASK', 'sdmlx_qwen21_inpaint'))
        source = (SUITE / 'qwen21_nodes.py').read_text()
        self.assertIn('"SDMLXQwen21Inpaint": SDMLXQwen21Inpaint', source)

    def test_reference_masks_crop_each_object_and_neutralize_background(self):
        first = torch.zeros((1, 60, 80, 3)); first[..., 0] = 1.
        first[:, 20:40, 30:50, :] = torch.tensor([0., 0., 1.])
        first_mask = torch.zeros((1, 60, 80)); first_mask[:, 20:40, 30:50] = 1.
        second = torch.zeros((1, 70, 90, 4)); second[..., 1] = 1.; second[..., 3] = 1.
        second[:, 10:30, 40:60, :3] = torch.tensor([0., .5, 0.])
        second[:, 15, 45, 3] = 0.  # hidden RGB must not leak through transparency
        second_mask = torch.zeros((1, 70, 90)); second_mask[:, 10:30, 40:60] = 1.
        _, _, setup = self.qwen.SDMLXQwen21Inpaint().prepare(
            self.kw['image'], self.kw['mask'], reference_image_1=first, reference_image_2=second,
            reference_mask_1=first_mask, reference_mask_2=second_mask)
        self.run_detail(qwen_setup=setup)
        refs = self.qwen.condition.call_args.kwargs['images']
        self.assertEqual(list(refs), ['image_1', 'image_2', 'image_3', 'image_4'])
        self.assertEqual(tuple(refs['image_3'].shape), (1, 24, 24, 3))
        self.assertEqual(tuple(refs['image_4'].shape), (1, 24, 24, 3))
        self.assertTrue(torch.equal(refs['image_3'][0, 0, 0], torch.ones(3)))
        self.assertTrue(torch.equal(refs['image_3'][0, 3, 3], torch.tensor([0., 0., 1.])))
        self.assertTrue(torch.equal(refs['image_4'][0, 7, 7], torch.ones(3)))
        self.assertTrue(torch.equal(refs['image_4'][0, 3, 3], torch.tensor([0., .5, 0.])))

    def test_second_reference_and_mask_stay_paired_when_first_is_missing(self):
        ref = torch.zeros((1, 64, 80, 3)); ref[:, 20:40, 30:50] = .3
        ref_mask = torch.zeros((1, 64, 80)); ref_mask[:, 20:40, 30:50] = 1.
        _, _, setup = self.qwen.SDMLXQwen21Inpaint().prepare(
            self.kw['image'], self.kw['mask'], reference_image_2=ref, reference_mask_2=ref_mask)
        self.run_detail(qwen_setup=setup)
        refs = self.qwen.condition.call_args.kwargs['images']
        self.assertEqual(list(refs), ['image_1', 'image_2', 'image_3'])
        self.assertEqual(tuple(refs['image_3'].shape), (1, 24, 24, 3))
        self.assertTrue(torch.equal(refs['image_3'][0, 3, 3], torch.full((3,), .3)))

    def test_reference_mask_keeps_soft_edges_and_clips_crop_at_image_border(self):
        ref = torch.zeros((1, 40, 40, 3))
        mask = torch.zeros((40, 40)); mask[:10, :10] = 1.; mask[2, 2] = .25
        _, _, setup = self.qwen.SDMLXQwen21Inpaint().prepare(
            self.kw['image'], self.kw['mask'], reference_image_1=ref, reference_mask_1=mask)
        self.run_detail(qwen_setup=setup)
        image = self.qwen.condition.call_args.kwargs['images']['image_3']
        self.assertEqual(tuple(image.shape), (1, 11, 11, 3))
        self.assertTrue(torch.equal(image[0, 2, 2], torch.full((3,), .75)))
        self.assertTrue(torch.equal(image[0, 10, 10], torch.ones(3)))

    def test_conditioner_sends_same_neutral_reference_to_vision_and_vae(self):
        ref = torch.zeros((1, 64, 64, 3)); ref[..., 0] = 1.
        ref[:, 20:40, 20:40] = torch.tensor([0., 0., 1.])
        mask = torch.zeros((1, 64, 64)); mask[:, 20:40, 20:40] = 1.
        _, _, setup = self.qwen.SDMLXQwen21Inpaint().prepare(
            self.kw['image'], self.kw['mask'], reference_image_1=ref, reference_mask_1=mask)
        self.run_detail(qwen_setup=setup)
        images = self.qwen.condition.call_args.kwargs['images']
        namespace = {'torch': torch, 'math': math}
        extract(SUITE / 'qwen21_native/edit.py', {'prepare_images'}, namespace)
        comfy = types.ModuleType('comfy'); utils = types.ModuleType('comfy.utils')
        utils.common_upscale = lambda value, width, height, *_: torch.nn.functional.interpolate(
            value, size=(height, width), mode='bilinear', align_corners=False)
        comfy.utils = utils
        with patch.dict(sys.modules, {'comfy': comfy, 'comfy.utils': utils}):
            rgb, rgba, width, height = namespace['prepare_images'](images, 0)
        self.assertEqual((width, height), (images['image_1'].shape[2], images['image_1'].shape[1]))
        self.assertEqual(tuple(rgb[2].shape), (1, 32, 32, 3))
        self.assertTrue(torch.equal(rgb[2], rgba[2]))
        self.assertTrue(torch.equal(rgb[2][0, 0, 0], torch.ones(3)))
        self.assertTrue(torch.equal(rgb[2][0, 8, 8], torch.tensor([0., 0., 1.])))

    def test_unmasked_reference_is_unchanged_with_other_masked_reference(self):
        first = torch.rand((1, 64, 80, 4)); second = torch.ones((1, 32, 32, 3)) * .4
        second_mask = torch.ones((1, 32, 32))
        _, _, setup = self.qwen.SDMLXQwen21Inpaint().prepare(
            self.kw['image'], self.kw['mask'], reference_image_1=first, reference_image_2=second,
            reference_mask_2=second_mask)
        self.run_detail(qwen_setup=setup)
        self.assertTrue(torch.equal(self.qwen.condition.call_args.kwargs['images']['image_3'], first))

    def test_reference_mask_validation(self):
        node = self.qwen.SDMLXQwen21Inpaint()
        ref = torch.ones((1, 32, 48, 3))
        with self.assertRaisesRegex(ValueError, 'requires reference_image_2'):
            node.prepare(self.kw['image'], self.kw['mask'], reference_mask_2=torch.ones((1, 32, 48)))
        for mask in (torch.ones((1, 31, 48)),
                     torch.ones((2, 32, 48)), torch.full((1, 32, 48), float('nan'))):
            with self.subTest(shape=mask.shape), self.assertRaises(ValueError):
                _, _, setup = node.prepare(self.kw['image'], self.kw['mask'], reference_image_1=ref,
                                           reference_mask_1=mask)
                self.run_detail(qwen_setup=setup)
        self.qwen.condition.assert_not_called()

    def test_empty_connected_reference_masks_keep_original_images(self):
        first = torch.rand((1, 75, 101, 3))
        second = torch.rand((1, 80, 70, 4))
        # Comfy's core LoadImage uses a 64x64 zero mask for images without alpha.
        _, _, setup = self.qwen.SDMLXQwen21Inpaint().prepare(
            self.kw['image'], self.kw['mask'], reference_image_1=first, reference_image_2=second,
            reference_mask_1=torch.zeros((1, 64, 64)), reference_mask_2=torch.zeros((80, 70)))
        self.run_detail(qwen_setup=setup)
        refs = self.qwen.condition.call_args.kwargs['images']
        self.assertTrue(torch.equal(refs['image_3'], first))
        self.assertTrue(torch.equal(refs['image_4'], second))

    def test_empty_reference_mask_does_not_disable_other_selection(self):
        first = torch.rand((1, 75, 101, 3))
        second = torch.zeros((1, 60, 80, 3)); second[:, 20:40, 30:50] = .5
        mask = torch.zeros((1, 60, 80)); mask[:, 20:40, 30:50] = 1.
        _, _, setup = self.qwen.SDMLXQwen21Inpaint().prepare(
            self.kw['image'], self.kw['mask'], reference_image_1=first, reference_image_2=second,
            reference_mask_1=torch.zeros((1, 64, 64)), reference_mask_2=mask)
        self.run_detail(qwen_setup=setup)
        refs = self.qwen.condition.call_args.kwargs['images']
        self.assertTrue(torch.equal(refs['image_3'], first))
        self.assertEqual(tuple(refs['image_4'].shape), (1, 24, 24, 3))
        self.assertTrue(torch.equal(refs['image_4'][0, 3, 3], torch.full((3,), .5)))

    def test_paired_reference_mask_editor_recovers_source_before_selection(self):
        extract(SUITE / 'nodes.py', {'_prompt_node', 'paired_mask_editor_image_selection'}, self.nodes.__dict__)
        graph = {'6': {'class_type': 'LoadImage', 'inputs': {'image': 'ref-painted.png [input]'}},
                 '8': {'class_type': 'SDMLXQwen21Inpaint', 'inputs': {
                     'reference_image_1': ['6', 0], 'reference_mask_1': ['6', 1]}}}
        original = torch.ones((1, 32, 32, 3)) * .25
        mask = torch.ones((1, 32, 32))
        def restore(image, prompt, node_id, **kwargs):
            if not kwargs: return image, False
            self.assertEqual(self.nodes.paired_mask_editor_image_selection(prompt, node_id, **kwargs),
                             'ref-painted.png [input]')
            return original, True
        self.nodes.restore_paired_mask_editor_source.side_effect = restore
        _, _, setup = self.qwen.SDMLXQwen21Inpaint().prepare(
            self.kw['image'], self.kw['mask'], reference_image_1=torch.zeros_like(original),
            reference_mask_1=mask, prompt=graph, unique_id='8')
        self.run_detail(qwen_setup=setup)
        self.assertTrue(torch.equal(self.qwen.condition.call_args.kwargs['images']['image_3'], original))

    def test_real_mask_editor_companion_is_used_for_reference_rgb(self):
        self.nodes.__dict__['Path'] = Path
        extract(SUITE / 'nodes.py', {'_prompt_node', 'paired_mask_editor_image_selection',
                'resolve_comfy_mask_editor_sources', 'load_comfy_image_rgb_and_mask',
                'restore_paired_mask_editor_source'}, self.nodes.__dict__)
        with tempfile.TemporaryDirectory() as temp:
            masked = Path(temp) / 'clipspace-painted-masked-123.png'
            companion = Path(temp) / 'clipspace-painted-123.png'
            Image.new('RGB', (64, 64), (0, 0, 255)).save(companion)
            Image.new('RGBA', (64, 64), (255, 0, 0, 0)).save(masked)
            mask = torch.zeros((1, 64, 64)); mask[:, 20:40, 20:40] = 1.
            graph = {'6': {'class_type': 'LoadImage', 'inputs': {'image': masked.name}},
                     '8': {'class_type': 'SDMLXQwen21Inpaint', 'inputs': {
                         'reference_image_1': ['6', 0], 'reference_mask_1': ['6', 1]}}}
            folder = types.ModuleType('folder_paths'); folder.get_annotated_filepath = lambda _: str(masked)
            helpers = types.ModuleType('node_helpers'); helpers.pillow = lambda fn, *a, **k: fn(*a, **k)
            with patch.dict(sys.modules, {'folder_paths': folder, 'node_helpers': helpers}):
                _, _, setup = self.qwen.SDMLXQwen21Inpaint().prepare(
                    self.kw['image'], self.kw['mask'], reference_image_1=torch.ones((1, 64, 64, 3)),
                    reference_mask_1=mask, prompt=graph, unique_id='8')
                self.run_detail(qwen_setup=setup)
            actual = self.qwen.condition.call_args.kwargs['images']['image_3']
            self.assertTrue(torch.equal(actual[0, 3, 3], torch.tensor([0., 0., 1.])))


if __name__ == "__main__":
    unittest.main()
