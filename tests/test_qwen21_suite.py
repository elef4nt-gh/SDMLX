"""Small source/graph/installer oracles; no full model allocations/downloads."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from .release_scope import RELEASE_030
from .. import NODE_CLASS_MAPPINGS, nodes
from .. import qwen21_assets as assets, qwen21_nodes as qwen
from ..qwen21_native.contract import comfy_simple_sigmas


class Qwen21SuiteTests(unittest.TestCase):
    def test_public_condition_retains_both_outputs_and_internal_skip_marks_negative(self):
        from ..qwen21_native import edit
        clip,_=assets.component_handles('/explicit-source')
        def encoded(root,prompts,*args,**kwargs):
            return [{'family':'qwen21','prompt':p,'hidden':np.ones((1,1,1)),
                     'reference_latents':[],'image_slots':[],'vision_grids':[]} for p in prompts]
        with mock.patch.object(edit,'prepare_images',return_value=([],[],64,64)), \
             mock.patch.object(edit,'encode_conditioning',side_effect=encoded) as encode, \
             mock.patch.object(qwen.comfy.model_management,'unload_all_models'):
            positive,negative,_=qwen.condition(clip,'positive','negative')
            self.assertEqual(encode.call_args.args[1],['positive','negative'])
            self.assertIsNotNone(negative['hidden'])
            positive,negative,_=qwen.condition(clip,'positive','negative',skip_negative=True)
            self.assertEqual(encode.call_args.args[1],['positive'])
            self.assertIsNone(negative['hidden'])
            self.assertEqual(negative['prompt'],'negative')
            self.assertTrue(negative['_qwen21_negative_skipped_cfg1'])

    def test_deferred_sampler_uses_effective_cfg_and_rejects_skipped_negative_for_cfg(self):
        from ..qwen21_native import runtime
        clip,vae=assets.component_handles('/explicit-source')
        model={'model_family':'qwen21','source':'/model','transformer_checkpoint':{'path':'test'},'loras':[]}
        positive={'family':'qwen21','model_family':'qwen21','deferred':True,'clip':clip,'prompt':'positive'}
        negative={**positive,'prompt':'negative'}
        canvas={'samples':torch.zeros(1,64,4,4)}
        def prepare(clip,prompt,negative,**kwargs):
            return ({'family':'qwen21','prompt':prompt,'reference_latents':[]},
                    {'family':'qwen21','prompt':negative,'reference_latents':[]},canvas)
        with mock.patch.object(qwen,'condition',side_effect=prepare) as condition, \
             mock.patch.object(qwen.comfy.model_management,'unload_all_models'), \
             mock.patch.object(runtime,'generate',return_value=(np.zeros((1,64,64,4),np.float32),
                                                               np.zeros((1,64,4,4),np.float32))):
            qwen.sample(model,vae,positive,negative,canvas,43,6,1.,'euler','simple',1.)
            self.assertTrue(condition.call_args.kwargs['skip_negative'])
            qwen.sample(model,vae,positive,negative,canvas,43,6,2.,'euler','simple',1.)
            self.assertNotIn('skip_negative',condition.call_args.kwargs)
            qwen.sample(model,vae,positive,negative,canvas,43,6,2.,'euler','simple',1.,force_no_cfg=True)
            self.assertTrue(condition.call_args.kwargs['skip_negative'])
            bad={'family':'qwen21','prompt':'','_qwen21_negative_skipped_cfg1':True}
            with self.assertRaisesRegex(ValueError,'skipped'):
                qwen.sample(model,vae,{'family':'qwen21','prompt':'x'},bad,canvas,43,6,2.,'euler','simple',1.)
    def test_schedule_matches_comfy_exactly(self):
        from comfy.model_sampling import ModelSamplingFlux
        from comfy.samplers import simple_scheduler
        sampling = ModelSamplingFlux(SimpleNamespace(sampling_settings={"shift": .69}))
        for steps in (1, 2, 25, 40, 100):
            np.testing.assert_array_equal(comfy_simple_sigmas(steps), simple_scheduler(sampling, steps).numpy())

    def test_registry_and_schema(self):
        self.assertIn("SDMLXQwen21Conditioning", NODE_CLASS_MAPPINGS)
        schema = qwen.SDMLXQwen21Conditioning.define_schema()
        self.assertEqual(schema.node_id, "SDMLXQwen21Conditioning")
        self.assertEqual(nodes.sdmlx_runtime_family({"model_family": "qwen21"}), "qwen21")
        with self.assertRaisesRegex(RuntimeError, "contradictory"):
            nodes.sdmlx_runtime_family({"model_family": "qwen21", "type": "qwen-image"})

    def test_prompt_enhancer_template_and_lazy_clip(self):
        from .. import qwen21_prompt as prompt_module
        from ..qwen21_prompt import PE_MODELS, format_prompt, split_thinking, SDMLXTextGenerateQwen21
        for name, (_, _, kind) in PE_MODELS.items():
            with mock.patch.object(prompt_module, "ensure_pe_model") as download:
                clip = nodes.SDMLX_CLIPLoader().load_clip(name, kind)[0]
                self.assertEqual(clip["type"], "qwen21-pe")
                download.assert_not_called()
        self.assertEqual(format_prompt("bowl", "system", False, 0),
            "<|im_start|>system\nsystem<|im_end|>\n<|im_start|>user\nbowl<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n")
        raw = "<|im_start|>user\nraw"
        self.assertEqual(format_prompt(raw, "ignored", False, 0), raw)
        self.assertEqual(split_thinking("<think>reason</think> answer", "prompt"), ("answer", "reason"))
        self.assertEqual(split_thinking("answer", "prompt"), ("answer", ""))
        self.assertEqual(SDMLXTextGenerateQwen21.define_schema().node_id, "SDMLXTextGenerateQwen21")

    def test_managed_clip_does_not_misroute_old_qwen(self):
        with mock.patch.object(assets, "local_encoder", return_value=Path("/source")):
            clip = nodes.SDMLX_CLIPLoader().load_clip(assets.LEGACY_CLIP_NAME, "qwen21")[0]
        cond = nodes.SDMLX_CLIPTextEncode().encode(clip, "a ceramic bowl")[0]
        self.assertEqual(cond["model_family"], "qwen21")
        self.assertTrue(cond["deferred"])
        with self.assertRaisesRegex(ValueError, "select"):
            nodes.SDMLX_CLIPLoader().load_clip("old.safetensors", "qwen21")

    def test_shared_clip_selection_and_legacy_validation(self):
        with mock.patch.object(assets, "local_encoder", return_value=Path("/shared")), \
             mock.patch.object(assets, "download_encoder") as download:
            clip = nodes.SDMLX_CLIPLoader().load_clip(assets.CLIP_NAME, "qwen21")[0]
            self.assertEqual(clip["source"], "/shared")
            download.assert_not_called()
        self.assertTrue(nodes.SDMLX_CLIPLoader.VALIDATE_INPUTS(assets.LEGACY_CLIP_NAME))
        with mock.patch.object(assets, "local_encoder", return_value=None), \
             mock.patch.object(assets, "download_encoder") as download:
            with self.assertRaises(FileNotFoundError):
                nodes.SDMLX_CLIPLoader().load_clip(assets.CLIP_NAME, "qwen21")
            download.assert_not_called()

    def test_shared_encoder_adoption_preserves_original_and_rejects_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            for name in ("text_encoder/model.safetensors", "processor/tokenizer.json", "LICENSE"):
                path = source / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name)
            with mock.patch.object(assets, "validate_encoder_source", side_effect=lambda p: (Path(p).resolve(), 1)):
                result = assets.adopt_encoder(source, root / "SDMLX")
                self.assertEqual((result / "text_encoder/model.safetensors").read_text(), "text_encoder/model.safetensors")
                self.assertTrue((source / "text_encoder/model.safetensors").is_file())
                with self.assertRaises(FileExistsError):
                    assets.adopt_encoder(source, root / "SDMLX")

    def test_encoder_validation_without_vae_and_rejects_missing_shard(self):
        from safetensors.numpy import save_file
        from ..qwen21_native.contract import validate_encoder_source
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            encoder, processor = root / "text_encoder", root / "processor"
            encoder.mkdir(); processor.mkdir()
            (encoder / "config.json").write_text(json.dumps({"text_config": {
                "hidden_size": 4096, "num_hidden_layers": 36, "num_attention_heads": 32,
                "num_key_value_heads": 8, "intermediate_size": 12288}}))
            save_file({"fixture": np.array([1], dtype=np.float32)}, str(encoder / "one.safetensors"))
            (encoder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"fixture": "one.safetensors"}}))
            for name in ("tokenizer.json", "tokenizer_config.json"):
                (processor / name).write_text("{}")
            self.assertEqual(validate_encoder_source(root)[1], 1)
            (encoder / "one.safetensors").unlink()
            with self.assertRaises(OSError):
                validate_encoder_source(root)

    def test_download_only_publishes_valid_encoder_and_keeps_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def download(patterns, destination):
                self.assertEqual(patterns, ["text_encoder/*", "processor/*", "LICENSE"])
                Path(destination).mkdir(parents=True, exist_ok=True)
                (Path(destination) / "ok").touch()
            def validate(path):
                path = Path(path)
                if not (path / "ok").exists():
                    raise ValueError("incomplete")
                return path.resolve(), 1
            with mock.patch.object(assets, "validate_encoder_source", side_effect=validate), \
                 mock.patch.object(assets, "_download", side_effect=download) as fetch:
                result = assets.download_encoder(root)
                self.assertEqual(result, assets.shared_encoder_path(root).resolve())
                self.assertEqual(assets.download_encoder(root), result)
                fetch.assert_called_once()

    def test_pe_reference_preprocessing_matches_comfy_without_quantizing_pixels(self):
        from ..qwen21_prompt import prepare_reference_images
        from comfy.text_encoders.qwen_vl import process_qwen2vl_images
        image = torch.linspace(0, 1, 2 * 47 * 83 * 4).reshape(2, 47, 83, 4)
        pixels, grids = prepare_reference_images(image)
        expected = [process_qwen2vl_images(frame[None], patch_size=16,
                    image_mean=[.5] * 3, image_std=[.5] * 3) for frame in image]
        np.testing.assert_array_equal(pixels, torch.cat([p for p, _ in expected]).numpy())
        np.testing.assert_array_equal(grids, torch.cat([g for _, g in expected]).numpy())
        with self.assertRaisesRegex(ValueError, "empty"):
            prepare_reference_images(image[:0])

    def test_pe_ordered_image_token_expansion(self):
        from ..qwen21_prompt_worker import expand_image_tokens
        self.assertEqual(expand_image_tokens([10, 99, 20, 99, 30], [[1, 2, 4], [1, 4, 4]], 99),
                         [10, 99, 99, 20, 99, 99, 99, 99, 30])
        with self.assertRaisesRegex(ValueError, "placeholders"):
            expand_image_tokens([10], [[1, 2, 4]], 99)
        with self.assertRaisesRegex(ValueError, "grid"):
            expand_image_tokens([99], [[1, 3, 4]], 99)

    def test_pe_penalty_options_preserve_full_history_and_greedy_semantics(self):
        from ..qwen21_prompt_worker import penalty_options
        off = penalty_options({"sampling_mode": "off", "repetition_penalty": 1.5})
        self.assertIsNone(off["repetition_penalty"])
        self.assertIsNone(off["presence_penalty"])
        on = penalty_options({"sampling_mode": "on", "repetition_penalty": 1.05, "presence_penalty": 1.5})
        self.assertEqual(on, {"repetition_penalty": 1.05, "presence_penalty": 1.5,
                              "repetition_context_size": 0, "presence_context_size": 0})

    def test_pe_reuses_secondary_library_without_download(self):
        from .. import qwen21_prompt as pe
        name, spec = next(iter(pe.PE_MODELS.items()))
        clip = pe.pe_clip(name, spec[2])
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            model_name = spec[0].split("/")[-1] + "-" + spec[1][:12]
            source = base / "internal" / model_name
            source.mkdir(parents=True)
            (source / "config.json").write_text("{}")
            (source / "sdmlx-pe-source.json").write_text(json.dumps({
                "repo": spec[0], "revision": spec[1], "files": {"config.json": 2}}))
            (base / "text_encoders").mkdir()
            (base / "text_encoders" / model_name).symlink_to(source, target_is_directory=True)
            with mock.patch.object(pe, "roots", return_value=[base / "clip", base / "text_encoders"]), \
                    mock.patch.object(pe, "_download") as download:
                self.assertEqual(pe.ensure_pe_model(clip).resolve(), source.resolve())
                download.assert_not_called()

    def test_bad_checkpoint_fails_before_network(self):
        with mock.patch.object(assets, "inspect_checkpoint", side_effect=ValueError("bad tensor")), \
                mock.patch.object(assets, "ensure_companions") as provision:
            with self.assertRaisesRegex(ValueError, "bad tensor"):
                assets.prepare_checkpoint("bad.safetensors", "/unused")
            provision.assert_not_called()

    def test_nested_portable_package_reuse_without_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            descriptor = {"path": "/models/community.safetensors", "header_sha256": "abc"}
            package = root / "sorted" / "community.sdmlx"
            package.mkdir(parents=True)
            (package / "manifest.json").write_text(json.dumps({
                "package_format": assets.FORMAT,
                "provenance": {"transformer_checkpoint": descriptor}}))
            with mock.patch.object(assets, "inspect_checkpoint", return_value=descriptor), \
                    mock.patch.object(assets, "roots", return_value=[root]), \
                    mock.patch.object(assets, "package_handles", return_value=("model", "clip", "vae")) as handles, \
                    mock.patch.object(assets, "ensure_companions") as provision:
                self.assertEqual(assets.prepare_checkpoint(descriptor["path"], root), ("model", "clip", "vae"))
                self.assertEqual(handles.call_args.args[0], package)
                provision.assert_not_called()

    def test_existing_assets_skip_downloads(self):
        with mock.patch.object(assets, "roots", return_value=[]), \
                mock.patch.object(assets, "_valid_source", return_value=Path("/source")), \
                mock.patch.object(assets, "_download") as download:
            self.assertEqual(assets.ensure_companions("/models"), Path("/source"))
            download.assert_not_called()

    def test_new_assets_use_registered_libraries(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            def download(patterns, destination):
                destination = Path(destination)
                destination.mkdir(parents=True, exist_ok=True)
                for p in patterns:
                    if p.endswith("/*"):
                        (destination / p[:-2]).mkdir(exist_ok=True)
            with mock.patch.object(assets, "roots", side_effect=lambda key:
                    [] if key == "SDMLX" else [base / key]), \
                    mock.patch.object(assets, "_valid_source", return_value=None), \
                    mock.patch.object(assets, "_download", side_effect=download) as downloads, \
                    mock.patch.object(assets, "validate_source", side_effect=lambda p, **kw: (p, {})):
                if RELEASE_030:
                    with self.assertRaises(FileNotFoundError) as missing:
                        assets.ensure_companions(base / "SDMLX")
                    self.assertIn(str(base / "SDMLX/sources/Qwen-Image-2.1"), str(missing.exception))
                    self.assertIn(assets.REVISION, str(missing.exception))
                    downloads.assert_not_called()
                    return
                source = assets.ensure_companions(base / "SDMLX")
                self.assertTrue((source / "text_encoder").is_symlink())
                self.assertTrue(str((source / "text_encoder").resolve()).startswith(str(base / "text_encoders")))
                self.assertTrue(str((source / "vae").resolve()).startswith(str(base / "vae")))
                self.assertFalse(any("transformer" in str(c) for c in downloads.call_args_list))

    def test_disk_preflight_prevents_download(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("huggingface_hub.HfApi") as api, \
                mock.patch("huggingface_hub.snapshot_download") as download, \
                mock.patch.object(assets.shutil, "disk_usage", return_value=SimpleNamespace(free=0)):
            api.return_value.model_info.return_value.siblings = [SimpleNamespace(rfilename="text_encoder/model.safetensors", size=1024)]
            with self.assertRaisesRegex(RuntimeError, "insufficient"):
                assets._download(["text_encoder/*"], tmp)
            download.assert_not_called()

    def test_sampler_forwards_selected_components_and_generated_latent(self):
        from ..qwen21_native import runtime
        clip, vae = assets.component_handles("/explicit-source")
        model = {"model_family": "qwen21", "source": "/model-source",
                 "transformer_checkpoint": {"path": "community"}, "loras": [{"name": "style"}]}
        pos = {"model_family": "qwen21", "family": "qwen21", "prompt": "a bowl"}
        neg = {**pos, "prompt": ""}
        canvas = {"samples": torch.zeros((1, 4, 8, 12))}
        with mock.patch.object(runtime, "generate", return_value=(np.zeros((1, 64, 96, 4), np.float32),
                np.ones((1, 64, 4, 6), np.float32))) as generate, \
                mock.patch.object(qwen.comfy.model_management, "unload_all_models"):
            image, latent = nodes.SDMLX_KSampler().sample(model, vae, pos, neg, canvas,
                42, 25, 1., "euler", "simple", False, 1., nodes.SPEED_PATCH_NONE, 1., "off", False)
        self.assertEqual(image.shape[-1], 4)
        self.assertTrue(torch.all(latent["samples"] == 1))
        self.assertEqual(generate.call_args.args[4:6], (96, 64))
        self.assertEqual(generate.call_args.kwargs["decode_root"], "/explicit-source")
        self.assertEqual(generate.call_args.kwargs["normal_loras"], model["loras"])

    def test_sampler_rejects_unsupported_semantics_before_loading(self):
        _, vae = assets.component_handles("/source")
        with self.assertRaisesRegex(ValueError, "denoise=1.0"):
            qwen.sample({}, vae, {}, {}, {}, 42, 25, 1., "euler", "beta", .5)

    def test_workflow_link_integrity_and_safe_defaults(self):
        root = Path(__file__).resolve().parents[1] / "resources/workflows"
        for path in root.glob("sdmlx_qwen21_*.json"):
            graph = json.loads(path.read_text())
            by_id = {n["id"]: n for n in graph["nodes"]}
            self.assertEqual(len(by_id), len(graph["nodes"]))
            for lid, origin, slot, target, target_slot, kind in graph["links"]:
                self.assertEqual(by_id[target]["inputs"][target_slot]["link"], lid)
                self.assertIn(lid, by_id[origin]["outputs"][slot]["links"])
                self.assertEqual(by_id[origin]["outputs"][slot]["type"], kind)
            for node in graph["nodes"]:
                if node["type"].startswith("SDMLX"):
                    self.assertIn(node["type"], NODE_CLASS_MAPPINGS)
                if node["type"] == "ComfySwitchNode":
                    self.assertEqual(node["widgets_values"], [False])
                if node["type"] == "SDMLX_KSampler":
                    self.assertEqual(node["widgets_values"][2:6], [25, 1., "euler", "simple"])


if __name__ == "__main__":
    unittest.main()
