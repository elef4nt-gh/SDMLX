from __future__ import annotations

import json
import tempfile
import unittest
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

from .. import ltx25_lab as lab, ltx2_nodes, ltx2_text_encoder, nodes
from ..ltx2_contract import build_ltx2_video_conditioning, append_ltx2_lora
from ..ltx25_worker import reference_tokenize, PromptCache


class LTX25LabTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "ltx25.sdmlx"
        self.root.mkdir()
        payload = {
            "embedded_config.json": {"model_version": "2.5.0", "transformer": {"ff_bias": False, "num_layers": 48}},
            "split_model.json": {"recipe": "ltx-2.5", "source": "Lightricks/LTX-2.5"},
            "text_encoder_config.json": {"gemma_version": "gemma4-12b-ltx-v1", "text_config": {"num_hidden_layers": 48}},
            "quantize_config.json": {"quantization": {"bits": 8, "group_size": 64}},
            "transformer-distilled.safetensors": {},
        }
        sizes = {}
        for name, value in payload.items():
            path = self.root / name
            path.write_text(json.dumps(value))
            sizes[name] = path.stat().st_size
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(lab, "SOURCE_FILES", sizes).start()
        self.manifest = {
            "package_format": lab.PACKAGE_FORMAT,
            "source": {"repo_id": lab.SOURCE_REPO, "revision": lab.SOURCE_REVISION},
            "runtime_commit": lab.RUNTIME_COMMIT, "variant": "distilled", "video_decoder": "conv",
        }
        self.write_manifest()

    def write_manifest(self):
        (self.root / "manifest.json").write_text(json.dumps(self.manifest))

    def inputs(self):
        model, placeholder, vae = lab.package_handles(self.root)
        clip = ltx2_text_encoder.ltx2_clip_from_text_encoder(self.root)
        positive = ltx2_text_encoder.ltx2_conditioning_from_text("A red boat on calm water.", clip)
        positive, negative, latent = build_ltx2_video_conditioning(positive, None, 704, 480, 49, 24, 1)
        return model, positive, negative, latent, vae

    def test_explicit_loader_route_preserves_placeholder_and_codec(self):
        model, clip, vae = nodes.load_sdmlx_package(str(self.root))
        self.assertEqual(model["model_version"], "2.5")
        self.assertTrue(clip["external_text_encoder_required"])
        self.assertNotIn("gemma_model_id", clip)
        self.assertEqual(vae["codec_contract"], "ltx25_conv_audio_video")

    def test_wrong_revision_rejected(self):
        self.manifest["source"]["revision"] = "main"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "pinned"):
            lab.inspect_package(self.root)

    def test_incomplete_payload_rejected(self):
        (self.root / "transformer-distilled.safetensors").unlink()
        with self.assertRaisesRegex(ValueError, "non-pinned"):
            lab.inspect_package(self.root)

    def test_non_distilled_and_diffvae_rejected(self):
        for key, value in (("variant", "dev"), ("video_decoder", "diffusion")):
            with self.subTest(key=key):
                with mock.patch.dict(self.manifest, {key: value}):
                    self.write_manifest()
                    with self.assertRaisesRegex(ValueError, "only native"):
                        lab.inspect_package(self.root)

    def test_preload_not_silently_ignored(self):
        with self.assertRaisesRegex(ValueError, "disable preload"):
            lab.package_handles(self.root, preload=True)

    def test_encoder_menu_has_explicit_gemma4_label(self):
        options = ltx2_text_encoder.ltx2_text_encoder_display_options(self.root.parent)
        self.assertIn(ltx2_text_encoder.LTX2_GEMMA_DISPLAY_NAME, options)
        labels = [k for k in options if "Gemma4" in k]
        self.assertEqual(len(labels), 1)
        self.assertEqual(options[labels[0]], str(self.root.resolve()))

    def test_request_uses_existing_geometry_contract(self):
        request = lab.build_request(*self.inputs(), 42, "model standard")
        self.assertEqual((request["width"], request["height"], request["frames"]), (704, 448, 49))
        self.assertEqual(request["runtime_commit"], lab.RUNTIME_COMMIT)
        self.assertEqual(request["source_revision"], lab.SOURCE_REVISION)

    def test_native_installer_can_load_standalone_bridge(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("ltx25_contract", lab.__file__)
        standalone = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(standalone)
        with mock.patch.object(standalone, "SOURCE_FILES", lab.SOURCE_FILES):
            self.assertEqual(standalone.inspect_package(self.root), self.root.resolve())

    def test_gemma3_or_placeholder_rejected(self):
        args = list(self.inputs())
        args[1]["clip"] = {"model_version": "2.3", "gemma_model_id": str(self.root)}
        with self.assertRaisesRegex(ValueError, "Gemma4"):
            lab.build_request(*args, 42, "model standard")

    def test_nonempty_negative_rejected(self):
        args = list(self.inputs())
        args[2]["text"] = "blurry"
        with self.assertRaisesRegex(ValueError, "no CFG"):
            lab.build_request(*args, 42, "model standard")

    def test_custom_mode_lora_and_keyframes_rejected_before_worker(self):
        for slot, key, value in ((0, "loras", ["adapter"]), (0, "runtime_dmd", {"path": "adapter"}), (3, "pipeline_contract", "keyframe_interpolation"), (4, "model_version", "2.3")):
            with self.subTest(key=key):
                args = list(self.inputs())
                args[slot][key] = value
                with self.assertRaises(ValueError):
                    lab.build_request(*args, 42, "model standard")
        with self.assertRaisesRegex(ValueError, "model standard"):
            lab.build_request(*self.inputs(), 42, "dev custom")

    def test_existing_lora_route_dispatches_lab_and_rejects_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            append_ltx2_lora(self.inputs()[0], "/not-loaded.safetensors", 1)

    def test_invalid_fps_rejected(self):
        args = list(self.inputs())
        args[3]["frame_rate"] = float("nan")
        with self.assertRaisesRegex(ValueError, "frame rate"):
            lab.build_request(*args, 42, "model standard")

    def test_existing_sampler_dispatches_without_entering_23_resolver(self):
        with mock.patch.object(lab, "run_pipeline", return_value=(1, 2, 3)) as run:
            result = ltx2_nodes.SDMLXLTX2Sampler().sample(*self.inputs(), 42, "model standard", 30, 3, 1)
            self.assertEqual(result, (1, 2, 3))
            run.assert_called_once()

    def test_official_bos_and_right_truncation_adapter(self):
        class Tokenizer:
            bos_token_id, pad_token_id, eos_token_id = 2, 0, 1

            def __call__(self, text, **kwargs):
                return {"input_ids": [int(x) for x in text.split()][:kwargs["max_length"]]}

        for text, expected in (("", [0, 0, 0, 2]), ("7 8", [0, 2, 7, 8]), ("2 7", [0, 0, 2, 7]), ("7 8 9 10 11", [2, 7, 8, 9])):
            ids, mask = reference_tokenize(Tokenizer(), text, max_length=4)
            self.assertEqual(ids, expected)
            self.assertEqual(mask, [int(x != 0) for x in expected])

    def test_browser_workflow_links_are_consistent(self):
        path = Path(__file__).resolve().parents[2] / "ltx2_lab/workflows/sdmlx_ltx25_distilled_t2v_lab.json"
        if not path.exists():
            self.skipTest("Workspace workflow fixture not installed beside Suite")
        workflow = json.loads(path.read_text())
        indexed = {n["id"]: n for n in workflow["nodes"]}
        for link, source, output, target, input_slot, kind in workflow["links"]:
            self.assertIn(link, indexed[source]["outputs"][output]["links"])
            self.assertEqual(indexed[target]["inputs"][input_slot]["link"], link)
            self.assertEqual(indexed[target]["inputs"][input_slot]["type"], kind)

    def test_worker_cancellation_terminates_only_owned_process(self):
        import comfy.model_management as mm
        output = Path(self.temp.name) / "ipc"
        output.mkdir()
        process = mock.Mock()
        process.poll.return_value = None
        worker = lab.ResidentWorker()
        self.addCleanup(worker.stop)
        with mock.patch.dict("os.environ", {"SDMLX_LTX25_PYTHON": sys.executable}), \
             mock.patch.object(lab, "artifact_directory", return_value=nullcontext(str(output))), \
             mock.patch.object(lab, "_WORKER", worker), \
             mock.patch.object(lab, "install_lifecycle_hooks"), \
             mock.patch.object(lab, "_ORIGINAL_UNLOAD", mock.Mock()), \
             mock.patch.object(lab.subprocess, "Popen", return_value=process), \
             mock.patch.object(mm, "unload_all_models"), mock.patch.object(mm, "soft_empty_cache"), \
             mock.patch.object(mm, "throw_exception_if_processing_interrupted", side_effect=[None, None, RuntimeError("cancelled")]):
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                lab.run_pipeline(*self.inputs(), 42, "model standard")
        process.terminate.assert_called_once()
        process.wait.assert_called_once_with(timeout=10)

    def test_worker_ipc_preserves_raw_frame_audio_and_latent_arrays(self):
        import numpy as np
        import comfy.model_management as mm
        output = Path(self.temp.name) / "ipc"
        output.mkdir()
        args = list(self.inputs())
        args[3].update(width=64, height=64, frames=9)
        worker = lab.ResidentWorker()
        self.addCleanup(worker.stop)
        def launch(command, **kwargs):
            self.assertEqual(command[1], "-I")
            self.assertNotIn("PYTHONPATH", kwargs["env"])
            self.assertEqual(kwargs["env"]["HF_HUB_OFFLINE"], "1")
            for name, shape in (("frames", (9,64,64,3)), ("audio", (1,2,18000)), ("video_latent", (1,128,2,2,2)), ("audio_latent", (1,128,9))):
                np.save(output / f"{name}.npy", np.zeros(shape, dtype=np.float32))
            (output / "worker-result.json").write_text('{"ok": true}')
            return mock.Mock(poll=mock.Mock(return_value=None))
        with mock.patch.dict("os.environ", {"SDMLX_LTX25_PYTHON": sys.executable, "PYTHONPATH": "must-not-inherit"}), \
             mock.patch.object(lab, "artifact_directory", return_value=nullcontext(str(output))), \
             mock.patch.object(lab, "_WORKER", worker), \
             mock.patch.object(lab, "install_lifecycle_hooks"), \
             mock.patch.object(lab, "_ORIGINAL_UNLOAD", mock.Mock()), \
             mock.patch.object(lab.subprocess, "Popen", side_effect=launch), \
             mock.patch.object(mm, "unload_all_models"), mock.patch.object(mm, "soft_empty_cache"), \
             mock.patch.object(mm, "throw_exception_if_processing_interrupted"):
            frames, audio, latent = lab.run_pipeline(*args, 42, "model standard")
        self.assertEqual(tuple(frames.shape), (9,64,64,3))
        self.assertEqual(audio["sample_rate"], 48000)
        self.assertEqual(tuple(audio["waveform"].shape), (1,2,18000))
        self.assertEqual(latent["video_latent"].shape, (1,128,2,2,2))

    def test_prompt_cache_hit_change_and_boundedness(self):
        encoder = mock.Mock()
        encoder.encode.side_effect = [("v1", "a1"), ("v2", "a2"), ("v3", "a3")]
        materialize = mock.Mock()
        cache = PromptCache(encoder, materialize)
        cache.load()
        encoder.load.assert_not_called()
        self.assertEqual(cache.encode("one"), ("v1", "a1"))
        cache.free()
        self.assertEqual(cache.encode("one"), ("v1", "a1"))
        self.assertTrue(cache.hit)
        self.assertEqual(encoder.load.call_count, 1)
        self.assertEqual(cache.encode("two"), ("v2", "a2"))
        self.assertFalse(cache.hit)
        self.assertEqual(cache.encode("one"), ("v3", "a3"))
        self.assertEqual(encoder.load.call_count, 3)
        self.assertEqual(materialize.call_count, 3)
        encoder.free.assert_called_once()

    def test_package_identity_tracks_same_size_replacement(self):
        before = lab.package_identity(self.root)
        path = self.root / "transformer-distilled.safetensors"
        replacement = self.root / "replacement"
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)
        self.assertNotEqual(before, lab.package_identity(self.root))

    def test_resident_transport_reuses_process_and_invalidates_package(self):
        worker = lab.ResidentWorker()
        self.addCleanup(worker.stop)
        processes = []
        def launch(*args, **kwargs):
            proc = mock.Mock()
            proc.poll.return_value = None
            def respond(line):
                root = Path(json.loads(line)).parent
                (root / "worker-result.json").write_text('{"ok": true}')
            proc.stdin.write.side_effect = respond
            processes.append(proc)
            return proc
        with mock.patch.object(lab.subprocess, "Popen", side_effect=launch):
            for index, identity in enumerate(([1], [1], [2])):
                root = Path(self.temp.name) / str(index)
                root.mkdir()
                path = root / "request.json"
                path.write_text(json.dumps({"model_dir": str(self.root), "package_identity": identity}))
                worker.run(Path(sys.executable), path, {}, lambda: None)
        self.assertEqual(len(processes), 2)
        self.assertEqual(processes[0].stdin.write.call_count, 2)
        processes[0].terminate.assert_called_once()
        processes[1].terminate.assert_not_called()

    def test_lifecycle_preserves_only_dedicated_graph_and_delegates(self):
        import asyncio
        from types import SimpleNamespace
        import comfy.model_management as mm
        execution = SimpleNamespace(PromptExecutor=SimpleNamespace(execute_async=None))
        worker = mock.Mock()
        graph = {"1": {"class_type": "SDMLXLTX2Sampler"}}
        self.assertTrue(lab.reusable_graph(graph))
        self.assertFalse(lab.reusable_graph({**graph, "2": {"class_type": "KSampler"}}))
        original = mock.AsyncMock(return_value="original")
        unload = mock.Mock(return_value="unloaded")
        with mock.patch.object(lab, "_ORIGINAL_UNLOAD", None), \
             mock.patch.object(lab, "_WORKER", worker), \
             mock.patch.dict(sys.modules, {"execution": execution}), \
             mock.patch.object(mm, "unload_all_models", unload), \
             mock.patch.object(execution.PromptExecutor, "execute_async", original):
            lab.install_lifecycle_hooks()
            lab.install_lifecycle_hooks()
            self.assertEqual(asyncio.run(execution.PromptExecutor.execute_async(None, graph, "id")), "original")
            worker.stop.assert_not_called()
            asyncio.run(execution.PromptExecutor.execute_async(None, {}, "other"))
            worker.stop.assert_called_once()
            self.assertEqual(mm.unload_all_models(), "unloaded")
            self.assertEqual(worker.stop.call_count, 2)
            self.assertEqual(original.await_count, 2)
            unload.assert_called_once()

    def test_failed_worker_is_not_reused(self):
        worker = lab.ResidentWorker()
        self.addCleanup(worker.stop)
        root = Path(self.temp.name) / "failure"
        root.mkdir()
        path = root / "request.json"
        path.write_text(json.dumps({"model_dir": str(self.root), "package_identity": []}))
        proc = mock.Mock()
        proc.poll.return_value = None
        def fail(line):
            (root / "worker-result.json").write_text('{"ok": false, "error": "test failure"}')
        proc.stdin.write.side_effect = fail
        with mock.patch.object(lab.subprocess, "Popen", return_value=proc):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                worker.run(Path(sys.executable), path, {}, lambda: None)
        proc.terminate.assert_called_once()
        self.assertIsNone(worker.process)

    def test_unresponsive_owned_worker_is_killed(self):
        worker = lab.ResidentWorker()
        proc = mock.Mock()
        proc.poll.return_value = None
        proc.wait.side_effect = [lab.subprocess.TimeoutExpired("owned", 10), None]
        worker.process = proc
        worker.stop()
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()
        self.assertIsNone(worker.process)


if __name__ == "__main__":
    unittest.main()
