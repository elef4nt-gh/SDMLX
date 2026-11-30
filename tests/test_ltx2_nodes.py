from __future__ import annotations

import tempfile
import unittest
import json
import os
from pathlib import Path
from unittest import mock

import numpy as np
from huggingface_hub.errors import LocalEntryNotFoundError

from .release_scope import RELEASE_030
from .. import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from .. import ltx2_nodes, ltx2_runtime, ltx2_runtime_bootstrap
from ..ltx2_conversion import dmd as ltx2_dmd


class LTX2NodeContractTests(unittest.TestCase):
    def test_registry_exposes_dedicated_video_nodes(self):
        self.assertIn("SDMLXLTX2Sampler", NODE_CLASS_MAPPINGS)
        self.assertIn("SDMLXLTX2KeyframeConditioning", NODE_CLASS_MAPPINGS)
        self.assertIn("SDMLXRIFEFrameInterpolate", NODE_CLASS_MAPPINGS)
        self.assertEqual(
            NODE_DISPLAY_NAME_MAPPINGS["SDMLXLTX2Sampler"],
            "🍏 SDMLX KSampler (LTX-2)",
        )
        self.assertEqual(ltx2_nodes.SDMLXLTX2Sampler.CATEGORY, "SDMLX/Sampling")
        self.assertEqual(
            ltx2_nodes.SDMLXLTX2KeyframeConditioning.CATEGORY,
            "SDMLX/Conditioning",
        )
        self.assertEqual(ltx2_nodes.SDMLXRIFEFrameInterpolate.CATEGORY, "SDMLX/Video")

    def test_unified_surface_exposes_explicit_standard_and_dev_custom_modes(self):
        inputs = ltx2_nodes.SDMLXLTX2Sampler.INPUT_TYPES()["required"]
        self.assertEqual(inputs["sampling_mode"][0][:4], ["distilled", "dev", "custom distilled", "custom dev"])
        self.assertEqual(inputs["sampling_mode"][1]["default"], "distilled")
        self.assertTrue(set(["model standard", "dev custom", "distilled custom", "distilled comfy", "standard"]).issubset(inputs["sampling_mode"][0]))
        self.assertEqual(inputs["steps"][1]["default"], 30)
        self.assertEqual(inputs["cfg_scale"][1]["default"], 3.0)
        self.assertEqual(inputs["stg_scale"][1]["default"], 1.0)
        self.assertTrue(inputs["seed"][1]["control_after_generate"])
        self.assertNotIn("sampler_name", inputs)
        self.assertEqual(
            ltx2_nodes.SDMLXLTX2Sampler.RETURN_TYPES,
            ("IMAGE", "AUDIO", "mlx_latent"),
        )

    def test_stage_controls_use_native_advanced_metadata_without_new_inputs(self):
        import inspect
        schema = ltx2_nodes.SDMLXLTX2Sampler.INPUT_TYPES()
        advanced = ['stage1_steps', 'stage2_steps', 'stage1_sampler', 'stage2_sampler',
                    'sigma_schedule', 'stage1_distill_strength', 'stage2_distill_strength']
        self.assertEqual(list(schema['optional']), advanced+['resolution_mode','sigmas','refine_sigmas'])
        self.assertTrue(all(schema['optional'][name][1]['advanced'] is True for name in advanced))
        self.assertEqual(schema['optional']['resolution_mode'][1]['default'],'Half → Full')
        self.assertTrue(schema['optional']['resolution_mode'][1]['advanced'])
        self.assertTrue(all(schema['required'][name][1]['advanced'] for name in ('steps','cfg_scale','stg_scale')))
        defaults = [8, 3, 'euler', 'euler', 'distilled curve', -1., -1.]
        signature = inspect.signature(ltx2_nodes.SDMLXLTX2Sampler.sample)
        for name, default in zip(advanced,defaults):
            self.assertEqual(schema['optional'][name][1]['default'], default)
            self.assertEqual(signature.parameters[name].default, default)
        self.assertNotIn('advanced', signature.parameters)

    def test_keyframe_surface_has_two_endpoints_and_six_optional_middle_slots(self):
        inputs = ltx2_nodes.SDMLXLTX2KeyframeConditioning.INPUT_TYPES()
        self.assertIn("start_image", inputs["required"])
        self.assertIn("end_image", inputs["required"])
        self.assertIn("negative", inputs["optional"])
        self.assertEqual(
            [name for name in inputs["optional"] if name.startswith("image_")],
            [f"image_{index}" for index in range(1, 7)],
        )
        self.assertEqual(
            ltx2_nodes.SDMLXLTX2KeyframeConditioning.RETURN_TYPES,
            ("mlx_conditioning", "mlx_conditioning", "mlx_latent"),
        )

    @unittest.skipIf(RELEASE_030, "Development workflow collection; release examples covered in test_release_workflows")
    def test_keyframe_example_workflow_uses_only_the_compact_suite_route(self):
        workflow_path = (
            Path(os.environ.get("SDMLX_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
            / "ltx2_lab"
            / "workflows"
            / "sdmlx_ltx2_keyframe_interpolation.json"
        )
        workflow = json.loads(workflow_path.read_text(encoding="utf-8"))
        nodes = {node["id"]: node for node in workflow["nodes"]}
        node_types = [node["type"] for node in workflow["nodes"]]

        self.assertEqual(node_types.count("SDMLXLTX2KeyframeConditioning"), 1)
        self.assertEqual(node_types.count("SDMLXLTX2Sampler"), 1)
        self.assertEqual(node_types.count("SDMLX_LoraLoader"), 1)
        self.assertEqual(node_types.count("LoadImage"), 2)
        self.assertFalse(any("Lab" in node_type for node_type in node_types))

        lora = next(node for node in nodes.values() if node["type"] == "SDMLX_LoraLoader")
        conditioning = next(
            node for node in nodes.values() if node["type"] == "SDMLXLTX2KeyframeConditioning"
        )
        sampler = next(node for node in nodes.values() if node["type"] == "SDMLXLTX2Sampler")
        self.assertEqual(lora["widgets_values"][1:], [0.5, True])
        middle_indices = conditioning["widgets_values"][6::2]
        self.assertEqual(len(middle_indices), len(set(middle_indices)))
        self.assertEqual(sampler["widgets_values"][2], "model standard")
        self.assertNotIn("/Users/", workflow_path.read_text(encoding="utf-8"))

        links = {link[0]: link for link in workflow["links"]}
        self.assertEqual(workflow["last_node_id"], max(nodes))
        self.assertEqual(workflow["last_link_id"], max(links))
        for link_id, source_id, source_slot, target_id, target_slot, link_type in workflow["links"]:
            source = nodes[source_id]
            target = nodes[target_id]
            self.assertIn(link_id, source["outputs"][source_slot].get("links") or [])
            self.assertEqual(target["inputs"][target_slot].get("link"), link_id)
            self.assertEqual(source["outputs"][source_slot]["type"], link_type)
            self.assertEqual(target["inputs"][target_slot]["type"], link_type)

    @staticmethod
    def _handles(pipeline_contract, execution_contract=None):
        model = {"model_family": "ltx2", "pipeline_contract": pipeline_contract}
        if execution_contract is not None:
            model["execution_pipeline_contract"] = execution_contract
        positive = {"model_family": "ltx2"}
        negative = {"model_family": "ltx2"}
        latent = {"model_family": "ltx2"}
        vae = {"model_family": "ltx2"}
        return model, positive, negative, latent, vae

    def test_distilled_standard_delegates_to_the_fixed_runtime(self):
        model, positive, negative, latent, vae = self._handles("native_distilled")
        expected = (object(), object(), object())
        with mock.patch.object(ltx2_nodes, "run_distilled_pipeline", return_value=expected) as run:
            result = ltx2_nodes.SDMLXLTX2Sampler().sample(
                model, positive, negative, latent, vae, 42,
                "model standard", 17, 8.0, 4.0,
            )
        self.assertIs(result, expected)
        run.assert_called_once_with(model, positive, latent, vae, 42)

    def test_transient_dmd_uses_the_distilled_route(self):
        model, positive, negative, latent, vae = self._handles(
            "dev_cfg", "transient_merged_distilled"
        )
        model["runtime_dmd"] = {"kind": "distillation"}
        with mock.patch.object(ltx2_nodes, "run_distilled_pipeline", return_value=(1, 2, 3)) as run:
            result = ltx2_nodes.SDMLXLTX2Sampler().sample(
                model, positive, negative, latent, vae, 42,
                "model standard", 30, 3.0, 1.0,
            )
        self.assertEqual(result, (1, 2, 3))
        run.assert_called_once_with(model, positive, latent, vae, 42)

    def test_keyframe_latent_routes_to_keyframe_runtime_before_normal_resolution(self):
        model, positive, negative, latent, vae = self._handles(
            "dev_cfg", "transient_merged_distilled"
        )
        model["runtime_dmd"] = {"kind": "distillation"}
        latent["pipeline_contract"] = "keyframe_interpolation"
        expected = (object(), object(), object())
        with (
            mock.patch.object(ltx2_nodes, "run_keyframe_pipeline", return_value=expected) as keyframe,
            mock.patch.object(ltx2_nodes, "run_distilled_pipeline") as distilled,
            mock.patch.object(ltx2_nodes, "run_dev_pipeline") as dev,
        ):
            result = ltx2_nodes.SDMLXLTX2Sampler().sample(
                model, positive, negative, latent, vae, 42,
                "model standard", 30, 3.0, 1.0,
            )
        self.assertIs(result, expected)
        keyframe.assert_called_once_with(model, positive, negative, latent, vae, 42)
        distilled.assert_not_called()
        dev.assert_not_called()

    def test_keyframe_route_rejects_dev_custom_before_runtime(self):
        model, positive, negative, latent, vae = self._handles(
            "dev_cfg", "transient_merged_distilled"
        )
        model["runtime_dmd"] = {"kind": "distillation"}
        latent["pipeline_contract"] = "keyframe_interpolation"
        with (
            mock.patch.object(ltx2_nodes, "run_keyframe_pipeline") as keyframe,
            self.assertRaisesRegex(ValueError, "Keyframe Interpolation.*model standard"),
        ):
            ltx2_nodes.SDMLXLTX2Sampler().sample(
                model, positive, negative, latent, vae, 42,
                "dev custom", 24, 2.5, 0.75,
            )
        keyframe.assert_not_called()

    def test_keyframe_runtime_requires_transient_dev_plus_dmd(self):
        model, positive, negative, latent, vae = self._handles("dev_cfg")
        latent["pipeline_contract"] = "keyframe_interpolation"
        with (
            mock.patch.object(ltx2_nodes, "run_keyframe_pipeline") as keyframe,
            self.assertRaisesRegex(ValueError, "transient DMD"),
        ):
            ltx2_nodes.SDMLXLTX2Sampler().sample(
                model, positive, negative, latent, vae, 42,
                "model standard", 30, 3.0, 1.0,
            )
        keyframe.assert_not_called()

    def test_keyframe_run_contract_keeps_negative_text_and_fixed_stage_defaults(self):
        model = {
            "model_family": "ltx2",
            "pipeline_contract": "dev_cfg",
            "execution_pipeline_contract": "transient_merged_distilled",
            "runtime_dmd": {"kind": "distillation"},
            "model_dir": "/model",
            "transformer": "/model/transformer-dev.safetensors",
        }
        positive = {"model_family": "ltx2", "text": "Move between anchors"}
        negative = {"model_family": "ltx2", "text": "blur, distortion"}
        latent = {
            "model_family": "ltx2",
            "pipeline_contract": "keyframe_interpolation",
            "width": 704,
            "height": 448,
            "frames": 49,
            "frame_rate": 24.0,
            "keyframes": [
                {"source_slot": "start", "frame_index": 0, "strength": 1.0, "image": object()},
                {"source_slot": "end", "frame_index": 48, "strength": 0.8, "image": object()},
            ],
        }
        vae = {"model_family": "ltx2", "model_dir": "/model"}
        with mock.patch.object(
            ltx2_runtime,
            "runtime_dmd_path",
            return_value=("/adapters/dmd.safetensors", 0.5),
        ):
            contract = ltx2_runtime.build_keyframe_run_contract(
                model,
                positive,
                negative,
                latent,
                vae,
                seed=42,
            )
        self.assertEqual(contract["negative_prompt"], "blur, distortion")
        self.assertEqual((contract["stage1_steps"], contract["stage2_steps"]), (20, 3))
        self.assertEqual(contract["dmd_strength"], 0.5)
        self.assertEqual(contract["stg_blocks"], [28])

    def test_keyframe_upscaler_loader_uses_explicit_donor_and_restores_model_dir(self):
        with tempfile.TemporaryDirectory() as temp:
            donor = Path(temp)
            (donor / "spatial_upscaler_x2_v1_1.safetensors").touch()
            (donor / "spatial_upscaler_x2_v1_1_config.json").write_text(
                json.dumps({"in_channels": 128, "mid_channels": 1024}),
                encoding="utf-8",
            )

            class FakePipeline:
                def __init__(self):
                    self.model_dir = Path("/base")
                    self.loaded_from = None

                def _load_upsampler(self):
                    self.loaded_from = self.model_dir

            pipeline = FakePipeline()
            model = {
                "runtime_dmd": {"upscaler_model_dir": str(donor)},
            }
            ltx2_runtime._install_transient_dmd_upscaler_loader(pipeline, model)
            pipeline._load_upsampler()

        self.assertEqual(pipeline.loaded_from, donor.resolve())
        self.assertEqual(pipeline.model_dir, Path("/base"))

    def test_keyframe_image_preparation_resolves_comfy_safe_ffmpeg_first(self):
        events = []
        keyframes = [
            {"source_slot": "start", "image": "start"},
            {"source_slot": "image_3", "image": "middle"},
            {"source_slot": "end", "image": "end"},
        ]

        def configure():
            events.append("ffmpeg")
            return "/bundled/ffmpeg"

        def convert(image, label):
            events.append((image, label))
            return f"pil:{image}"

        with (
            mock.patch.object(ltx2_runtime, "configure_ltx_image_ffmpeg", side_effect=configure),
            mock.patch.object(ltx2_runtime, "_comfy_image_to_pil", side_effect=convert),
        ):
            result = ltx2_runtime._prepare_keyframe_images(keyframes)

        self.assertEqual(result, ["pil:start", "pil:middle", "pil:end"])
        self.assertEqual(
            events,
            [
                "ffmpeg",
                ("start", "keyframe start"),
                ("middle", "keyframe image_3"),
                ("end", "keyframe end"),
            ],
        )

    def test_runtime_connector_plan_uses_the_loader_resolved_donor(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "base.sdmlx"
            donor = root / "donor.sdmlx"
            base.mkdir()
            donor.mkdir()
            (base / "connector.safetensors").touch()
            (donor / "connector.safetensors").touch()
            expected = {
                "base_connector": str(base / "connector.safetensors"),
                "donor_connector": str(donor / "connector.safetensors"),
                "supplement_keys": ("connector.text_embedding_projection.video_aggregate_embed.weight",),
            }
            model = {
                "model_dir": str(base),
                "connector_runtime_contract": {
                    "mode": "base_plus_ltx23_aggregates",
                    "donor_connector": str(donor / "connector.safetensors"),
                    "supplement_keys": expected["supplement_keys"],
                },
            }
            with (
                mock.patch.object(
                    ltx2_dmd,
                    "distilled_connector_plan",
                    return_value=expected,
                ) as plan,
            ):
                result = ltx2_runtime._runtime_connector_supplement(model)

        self.assertEqual(result, expected)
        plan.assert_called_once_with(
            base.resolve() / "connector.safetensors",
            donor.resolve() / "connector.safetensors",
        )

    def test_runtime_connector_supplement_is_installed_without_lora_or_dmd(self):
        pipeline = mock.Mock()
        pipeline.prompt_encoder._feature_extractor = None
        pipeline.low_ram_streaming = False
        model = {
            "model_family": "ltx2",
            "connector_runtime_contract": {"mode": "base_plus_ltx23_aggregates"},
        }
        supplement = {"supplement_keys": ("connector.aggregate.weight",)}

        with (
            mock.patch.object(ltx2_runtime, "runtime_lora_paths", return_value=[]),
            mock.patch.object(
                ltx2_runtime,
                "_runtime_connector_supplement",
                return_value=supplement,
            ),
            mock.patch.object(ltx2_runtime, "_install_connector_lora_loader") as install,
        ):
            result = ltx2_runtime.configure_ltx2_runtime_loras(pipeline, model)

        self.assertEqual(result, [])
        install.assert_called_once_with(
            pipeline,
            [],
            connector_supplement=supplement,
        )

    def test_connector_supplement_merge_adds_only_declared_missing_keys(self):
        base = {"common.weight": "community", "common.bias": "community-bias"}
        donor = {
            "common.weight": "official-must-not-replace-community",
            "text_embedding_projection.video_aggregate_embed.weight": "aggregate",
        }
        result = ltx2_runtime._merge_connector_supplement(
            base,
            donor,
            ("connector.text_embedding_projection.video_aggregate_embed.weight",),
        )

        self.assertEqual(result["common.weight"], "community")
        self.assertEqual(result["common.bias"], "community-bias")
        self.assertEqual(
            result["text_embedding_projection.video_aggregate_embed.weight"],
            "aggregate",
        )

    def test_connector_supplement_loader_selects_only_declared_donor_tensors(self):
        import mlx.core as mx

        wanted = "connector.text_embedding_projection.video_aggregate_embed.weight"
        with mock.patch.object(
            mx,
            "load",
            return_value={
                wanted: "aggregate",
                "connector.common.weight": "official-must-not-be-retained",
            },
        ):
            result = ltx2_runtime._load_connector_supplement_weights(
                "/donor/connector.safetensors",
                (wanted,),
            )

        self.assertEqual(
            result,
            {"text_embedding_projection.video_aggregate_embed.weight": "aggregate"},
        )

    def test_keyframe_node_preserves_sparse_middle_slot_identity(self):
        node = ltx2_nodes.SDMLXLTX2KeyframeConditioning()
        positive = {"model_family": "ltx2", "type": "ltx2", "text": "Prompt"}
        with mock.patch.object(
            ltx2_nodes,
            "build_ltx2_keyframe_conditioning",
            return_value=(1, 2, 3),
        ) as build:
            result = node.configure(
                positive,
                object(),
                object(),
                704,
                448,
                49,
                24.0,
                1.0,
                0.9,
                8,
                0.8,
                16,
                0.7,
                24,
                0.6,
                32,
                0.5,
                40,
                0.4,
                41,
                0.3,
                image_3="middle",
            )
        self.assertEqual(result, (1, 2, 3))
        self.assertEqual(
            build.call_args.kwargs["keyframe_slots"],
            [{"slot": 3, "image": "middle", "frame_index": 24, "strength": 0.6}],
        )

    def test_dev_standard_forces_the_validated_defaults(self):
        model, positive, negative, latent, vae = self._handles("dev_cfg")
        with mock.patch.object(ltx2_nodes, "run_dev_pipeline", return_value=(1, 2, 3)) as run:
            result = ltx2_nodes.SDMLXLTX2Sampler().sample(
                model, positive, negative, latent, vae, 42,
                "model standard", 7, 9.0, 5.0,
            )
        self.assertEqual(result, (1, 2, 3))
        run.assert_called_once_with(
            model, positive, negative, latent, vae, 42, 30, 3.0, 1.0
        )

    def test_dev_custom_forwards_real_controls(self):
        model, positive, negative, latent, vae = self._handles("dev_cfg")
        with mock.patch.object(ltx2_nodes, "run_dev_pipeline", return_value=(1, 2, 3)) as run:
            result = ltx2_nodes.SDMLXLTX2Sampler().sample(
                model, positive, negative, latent, vae, 42,
                "dev custom", 24, 2.5, 0.75,
            )
        self.assertEqual(result, (1, 2, 3))
        run.assert_called_once_with(
            model, positive, negative, latent, vae, 42, 24, 2.5, 0.75
        )

    def test_distilled_rejects_dev_custom_before_runtime(self):
        model, positive, negative, latent, vae = self._handles("merged_distilled")
        with (
            mock.patch.object(ltx2_nodes, "run_distilled_pipeline") as distilled,
            mock.patch.object(ltx2_nodes, "run_dev_pipeline") as dev,
            self.assertRaisesRegex(ValueError, "Distilled.*model standard"),
        ):
            ltx2_nodes.SDMLXLTX2Sampler().sample(
                model, positive, negative, latent, vae, 42,
                "dev custom", 20, 3.0, 1.0,
            )
        distilled.assert_not_called()
        dev.assert_not_called()

    def test_distilled_rejects_a_contradictory_execution_contract(self):
        model, positive, negative, latent, vae = self._handles(
            "native_distilled", "dev_cfg"
        )
        with (
            mock.patch.object(ltx2_nodes, "run_distilled_pipeline") as distilled,
            mock.patch.object(ltx2_nodes, "run_dev_pipeline") as dev,
            self.assertRaisesRegex(ValueError, "contradictory pipeline contract"),
        ):
            ltx2_nodes.SDMLXLTX2Sampler().sample(
                model, positive, negative, latent, vae, 42,
                "model standard", 30, 3.0, 1.0,
            )
        distilled.assert_not_called()
        dev.assert_not_called()

    def test_rife_sequence_preserves_geometry_and_original_frames(self):
        frames = np.stack(
            [
                np.zeros((6, 10, 3), dtype=np.float32),
                np.full((6, 10, 3), 0.5, dtype=np.float32),
                np.ones((6, 10, 3), dtype=np.float32),
            ]
        )
        calls = []

        def fake_interpolate(frame0, frame1, timestep, scale):
            calls.append((timestep, scale))
            return np.rint((frame0.astype(np.float32) + frame1) * 0.5).astype(np.uint8)

        output = ltx2_runtime.interpolate_rife_frame_array(
            frames, 2, 1.0, fake_interpolate
        )
        self.assertEqual(output.shape, (5, 6, 10, 3))
        np.testing.assert_array_equal(output[::2], frames)
        self.assertEqual(calls, [(0.5, 1.0), (0.5, 1.0)])

    def test_rife_weights_use_the_complete_pinned_local_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ltx2_runtime.RIFE_REQUIRED_FILES:
                (root / name).touch()
            calls = []

            def fake_snapshot_download(**kwargs):
                calls.append(kwargs)
                return str(root)

            resolved = ltx2_runtime.resolve_rife_weights_dir(fake_snapshot_download)

        self.assertEqual(resolved, str(root))
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["local_files_only"])
        self.assertEqual(calls[0]["revision"], ltx2_runtime.RIFE_MODEL_REVISION)

    def test_rife_weights_download_only_after_a_cache_miss(self):
        calls = []

        def fake_snapshot_download(**kwargs):
            calls.append(kwargs)
            if kwargs.get("local_files_only"):
                raise LocalEntryNotFoundError("not cached")
            return "/downloaded/rife"

        resolved = ltx2_runtime.resolve_rife_weights_dir(fake_snapshot_download)

        self.assertEqual(resolved, "/downloaded/rife")
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0]["local_files_only"])
        self.assertNotIn("local_files_only", calls[1])

    def test_vendored_ltx_runtime_is_complete_and_explicitly_pinned(self):
        root = Path(ltx2_runtime_bootstrap.activate_vendored_ltx2_runtime())
        self.assertTrue((root / "ltx_core_mlx" / "__init__.py").is_file())
        self.assertTrue((root / "ltx_pipelines_mlx" / "__init__.py").is_file())
        self.assertEqual(ltx2_runtime_bootstrap.RUNTIME_VERSION, "0.14.19")

    def test_product_runtime_always_prefers_the_vendored_pin(self):
        root = Path(ltx2_runtime_bootstrap._vendored_runtime_root()).resolve()
        with mock.patch.object(
            ltx2_runtime_bootstrap,
            "activate_vendored_ltx2_runtime",
            wraps=ltx2_runtime_bootstrap.activate_vendored_ltx2_runtime,
        ) as activate:
            origin = ltx2_runtime_bootstrap.validate_ltx2_runtime()

        self.assertEqual(origin, "vendored")
        activate.assert_called_once_with()
        self.assertEqual(Path(__import__("sys").path[0]).resolve(), root)

    def test_runtime_version_guard_rejects_drift(self):
        ltx2_runtime.validate_runtime_versions(lambda _name: "0.14.19")
        with self.assertRaisesRegex(RuntimeError, "requires ltx-core-mlx 0.14.19"):
            ltx2_runtime.validate_runtime_versions(lambda _name: "0.15.0")

    def test_dev_contract_uses_requested_geometry_and_manifest_transformer(self):
        model = {
            "model_family": "ltx2",
            "pipeline_contract": "dev_cfg",
            "model_dir": "/models/dev",
            "transformer": "/models/dev/transformer-dev.safetensors",
            "gemma_model_id": "/models/gemma",
        }
        positive = {"model_family": "ltx2", "text": "A sailboat."}
        negative = {"model_family": "ltx2", "text": ""}
        latent = {
            "model_family": "ltx2",
            "width": 640,
            "height": 448,
            "requested_width": 700,
            "requested_height": 470,
            "frames": 49,
            "frame_rate": 24.0,
            "image_strength": 1.0,
            "image": None,
        }
        vae = {"model_family": "ltx2", "model_dir": "/models/dev"}

        contract = ltx2_runtime.build_dev_run_contract(
            model,
            positive,
            negative,
            latent,
            vae,
            seed=42,
            steps=30,
            cfg_scale=3.0,
            stg_scale=1.0,
        )

        self.assertEqual((contract["width"], contract["height"]), (672, 448))
        self.assertEqual(contract["transformer_name"], "transformer-dev.safetensors")
        self.assertEqual(contract["audio_cfg_scale"], 7.0)


if __name__ == "__main__":
    unittest.main()
