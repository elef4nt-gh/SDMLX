"""Small local-package admission oracles. No real model allocation/network."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from safetensors.numpy import save_file

from .release_scope import RELEASE_030
from .. import nodes, qwen21_prompt as pe, qwen35_local as local


def make_model(root):
    root.mkdir(parents=True, exist_ok=True)
    config = {"model_type": "qwen3_5", "image_token_id": 248056,
              "vision_start_token_id": 248053, "vision_end_token_id": 248054,
              "text_config": {**local.TEXT_GEOMETRY, "rope_parameters": {
                  "mrope_section": [11, 11, 10], "mrope_interleaved": True,
                  "rope_theta": 10000000, "partial_rotary_factor": .25}},
              "vision_config": dict(local.VISION_GEOMETRY)}
    for name, value in {"config.json": config, "tokenizer_config.json": {},
                        "processor_config.json": {}, "tokenizer.json": {
                            "model": {"vocab": local.TOKEN_IDS}}}.items():
        (root / name).write_text(json.dumps(value))
    save_file({"fixture": np.zeros((2, 2), np.float32)}, str(root / "model.safetensors"))
    return config


class LocalEnhancerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.library = Path(self.tmp.name).resolve() / "text_encoders"
        self.model = self.library / "enhancers/community-9b"
        self.config = make_model(self.model)
        self.roots = mock.patch.object(local, "roots", return_value=[self.library])
        self.roots.start()
        self.addCleanup(self.roots.stop)
        # Real tiny Safetensors files exercise payload/index checks; 9B shape
        # contract is tested separately, not allocated as 18GB test tensors.
        self.shapes = mock.patch.object(local, "required_shapes", return_value={"fixture": [2, 2]})
        self.shapes.start()
        self.addCleanup(self.shapes.stop)

    def write_config(self):
        (self.model / "config.json").write_text(json.dumps(self.config))

    def test_orca_package_keeps_dense_embeddings_and_affine_output_head(self):
        self.config["quantization"] = {"bits": 4, "mode": "affine", "group_size": 64}
        self.config["text_config"].update(hidden_size=5120, intermediate_size=17408,
                                        num_hidden_layers=64, num_attention_heads=24,
                                        linear_num_value_heads=48)
        self.config["vision_config"]["out_hidden_size"] = 5120
        self.write_config()
        package = self.library / "OrcaRouter.sdmlx"
        self.model.rename(package)
        anchors = {"model.language_model.embed_tokens.weight": [4, 64], "lm_head.weight": [4, 64]}
        weights = {"language_model.model.embed_tokens.weight": np.zeros((4, 64), np.float16),
                   "language_model.lm_head.weight": np.zeros((4, 8), np.uint32),
                   "language_model.lm_head.scales": np.ones((4, 1), np.float16),
                   "language_model.lm_head.biases": np.zeros((4, 1), np.float16)}
        with mock.patch.object(local, "required_shapes", return_value=anchors):
            save_file(weights, str(package / "model.safetensors"))
            selection = "Qwen3.8-27B / OrcaRouter.sdmlx"
            clip = nodes.SDMLX_CLIPLoader().load_clip(selection, "qwen21_pe_i2i")[0]
            self.assertEqual(clip["local_model"]["format"], local.ORCA_FORMAT)
            self.assertEqual(pe.ensure_pe_model(clip), package)
            weights.pop("language_model.lm_head.scales")
            save_file(weights, str(package / "model.safetensors"))
            with self.assertRaisesRegex(ValueError, "companion"):
                local.inspect_model(package)

    def test_nested_symlink_and_cycle_discovery(self):
        (self.library / "linked").symlink_to(self.model, target_is_directory=True)
        (self.library / "cycle").symlink_to(self.library, target_is_directory=True)
        values = local.local_options()
        self.assertEqual(len(values), 1)
        self.assertEqual(list(values.values()), [str(self.model)])
        self.assertTrue(next(iter(values)).startswith(local.MENU_PREFIX))

    def test_duplicate_names_in_distinct_libraries_stay_selectable(self):
        second = Path(self.tmp.name).resolve() / "second"
        make_model(second / "enhancers/community-9b")
        with mock.patch.object(local, "roots", return_value=[self.library, second]):
            self.assertEqual(len(local.local_options()), 2)

    def test_local_both_roles_without_download_or_runtime_install(self):
        selection = next(iter(local.local_options()))
        with mock.patch.object(pe, "_download") as download, mock.patch.object(pe, "ensure_python") as runtime:
            for role in ("qwen21_pe_t2i", "qwen21_pe_i2i"):
                clip = nodes.SDMLX_CLIPLoader().load_clip(selection, role)[0]
                self.assertEqual(pe.ensure_pe_model(clip), self.model)
                self.assertEqual(clip["pe_type"], role)
            download.assert_not_called()
            runtime.assert_not_called()

    def test_wrong_architecture_and_quantization_rejected(self):
        self.config["text_config"]["hidden_size"] = 2560
        self.write_config()
        with self.assertRaisesRegex(ValueError, "9B"):
            local.inspect_model(self.model)
        self.config["text_config"]["hidden_size"] = 4096
        self.config["quantization"] = {"bits": 4}
        self.write_config()
        with self.assertRaisesRegex(ValueError, "quantized"):
            local.inspect_model(self.model)

    def test_generation_forwards_selected_local_folder_to_existing_worker(self):
        selection = next(iter(local.local_options()))
        clip = pe.pe_clip(selection, "qwen21_pe_t2i")
        requests = []
        def worker(command, log):
            root = Path(command[-1])
            requests.append(json.loads((root / "request.json").read_text()))
            (root / "result.json").write_text('{"text":"<think>reason</think> rewritten bowl"}')
        with mock.patch.object(pe, "ensure_python", return_value="/isolated/python"), \
             mock.patch.object(pe, "run_process", side_effect=worker), \
             mock.patch.object(pe.folder_paths, "get_user_directory", return_value=self.tmp.name), \
             mock.patch.object(pe.comfy.model_management, "unload_all_models"), \
             mock.patch.object(pe, "_download") as download:
            result = pe.SDMLXTextGenerateQwen21.execute(clip, "bowl", 512,
                {"sampling_mode": "off"}, thinking=True, system_prompt="Rewrite plainly", keep_model_loaded=False)
        self.assertEqual(requests[0]["model_path"], str(self.model))
        self.assertIn("Rewrite plainly", requests[0]["prompt"])
        self.assertIsNone(requests[0]["image_data"])
        self.assertEqual(result.result, ("rewritten bowl", "reason"))
        download.assert_not_called()

    def test_required_assets_and_tokenizer(self):
        (self.model / "processor_config.json").unlink()
        with self.assertRaisesRegex(ValueError, "preprocessor_config"):
            local.inspect_model(self.model)
        (self.model / "preprocessor_config.json").write_text("{}")
        local.inspect_model(self.model)
        (self.model / "tokenizer.json").write_text('{"model":{"vocab":{}}}')
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            local.inspect_model(self.model)

    def test_sharded_index_and_nonlocal_path_rejected(self):
        (self.model / "model.safetensors").rename(self.model / "model-00001.safetensors")
        index = self.model / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": {"fixture": "model-00001.safetensors"}}))
        local.inspect_model(self.model)
        index.write_text(json.dumps({"weight_map": {"fixture": "../outside.safetensors"}}))
        with self.assertRaisesRegex(ValueError, "local Safetensors"):
            local.inspect_model(self.model)

    def test_extra_missing_and_truncated_shards(self):
        extra = self.model / "extra.safetensors"
        extra.write_bytes(b"extra")
        with self.assertRaisesRegex(ValueError, "extra shards"):
            local.inspect_model(self.model)
        extra.unlink()
        (self.model / "model.safetensors").write_bytes(b"short")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            local.inspect_model(self.model)

    def test_quantized_payload_and_wrong_shape_rejected(self):
        file = str(self.model / "model.safetensors")
        save_file({"fixture": np.zeros((2, 2), np.uint32)}, file)
        with self.assertRaisesRegex(ValueError, "BF16/F16/F32"):
            local.inspect_model(self.model)
        save_file({"fixture": np.zeros((4,), np.float32)}, file)
        with self.assertRaisesRegex(ValueError, "tensor fixture"):
            local.inspect_model(self.model)

    def test_model_change_invalidates_cache_and_stale_descriptor(self):
        selection = next(iter(local.local_options()))
        clip = pe.pe_clip(selection, "qwen21_pe_t2i")
        before = nodes.SDMLX_CLIPLoader.IS_CHANGED(selection, "qwen21_pe_t2i")
        (self.model / "tokenizer_config.json").write_text('{"changed": true}')
        after = nodes.SDMLX_CLIPLoader.IS_CHANGED(selection, "qwen21_pe_t2i")
        self.assertNotEqual(before, after)
        with self.assertRaisesRegex(ValueError, "files changed"):
            pe.ensure_pe_model(clip)
        self.assertEqual(pe.ensure_pe_model(pe.pe_clip(selection, "qwen21_pe_t2i")), self.model)
        self.assertIsNone(nodes.SDMLX_CLIPLoader.IS_CHANGED("old.safetensors", "qwen_image"))
        for name, (_, _, role) in pe.PE_MODELS.items():
            self.assertIsNone(nodes.SDMLX_CLIPLoader.IS_CHANGED(name, role))

    def test_menu_exposes_folder_hides_shards_and_preserves_official_entries(self):
        import folder_paths
        with mock.patch.object(folder_paths, "get_folder_paths", return_value=[str(self.library)]), \
             mock.patch.object(folder_paths, "get_filename_list", return_value=["enhancers/community-9b/model.safetensors"]), \
             mock.patch.object(folder_paths, "get_full_path", return_value=str(self.model / "model.safetensors")):
            choices, _ = nodes.sdmlx_text_encoder_display_options()
        if RELEASE_030:
            self.assertTrue(set(local.local_options()).isdisjoint(choices))
            self.assertTrue(set(pe.PE_MODELS).isdisjoint(choices))
        else:
            self.assertIn(next(iter(local.local_options())), choices)
            self.assertTrue(set(pe.PE_MODELS) <= set(choices))
        self.assertNotIn("enhancers/community-9b/model.safetensors", choices)

    def test_original_9b_header_anchors(self):
        self.shapes.stop()
        shapes = local.required_shapes()
        self.assertEqual(shapes["model.language_model.layers.31.self_attn.q_proj.weight"], [8192, 4096])
        self.assertEqual(shapes["model.language_model.layers.30.linear_attn.conv1d.weight"], [8192, 1, 4])
        self.assertEqual(shapes["model.visual.blocks.26.attn.qkv.weight"], [3456, 1152])

    def test_mxfp4_both_towers_load_as_one_4b_folder(self):
        self.config["text_config"].update(hidden_size=2560, intermediate_size=9216, tie_word_embeddings=True)
        self.config["vision_config"].update(depth=24, hidden_size=1024, intermediate_size=4096, out_hidden_size=2560)
        self.config["quantization"] = {"bits": 4, "group_size": 32, "mode": "mxfp4"}
        self.write_config()
        anchors = {"model.language_model.embed_tokens.weight": [8, 64],
                   "model.visual.blocks.0.attn.qkv.weight": [8, 64]}
        weights = {}
        for name in anchors:
            key = local.mlx_key(name)
            weights[key] = np.zeros((8, 8), np.uint32)
            weights[key.removesuffix("weight") + "scales"] = np.zeros((8, 2), np.uint8)
        path = str(self.model / "model.safetensors")
        with mock.patch.object(local, "required_shapes", return_value=anchors):
            save_file(weights, path)
            label = next(iter(local.local_options()))
            self.assertTrue(label.startswith("Qwen3.5-4B PE / "))
            clip = nodes.SDMLX_CLIPLoader().load_clip(label, "qwen21_pe_i2i")[0]
            self.assertEqual(pe.ensure_pe_model(clip), self.model)
            self.assertEqual(local.inspect_model(self.model)["format"], local.MXFP4_FORMAT)
            vision_key = "vision_tower.blocks.0.attn.qkv.scales"
            save_file({**weights, vision_key: np.zeros((8, 1), np.uint8)}, path)
            with self.assertRaisesRegex(ValueError, "group scales"):
                local.inspect_model(self.model)
            save_file({key: value for key, value in weights.items() if not key.startswith("vision_tower")}, path)
            with self.assertRaisesRegex(ValueError, "incompatible MXFP4 tensor: vision_tower"):
                local.inspect_model(self.model)
        self.config["quantization"]["mode"] = "affine"
        with self.assertRaisesRegex(ValueError, "MXFP4"):
            local.validate_config(self.config)


if __name__ == "__main__":
    unittest.main()
