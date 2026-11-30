import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch
from safetensors.torch import save_file

from .. import ltx25_lab, ltx25_lora, ltx2_contract, nodes


class LTX25LoRATests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.target = "transformer_blocks.0.attn1.to_q"
        self.connector = "video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q"
        save_file({"transformer." + self.target + ".weight": torch.ones(8, 64)},
                  str(self.root / "transformer-distilled.safetensors"))
        save_file({"connector." + self.connector + ".weight": torch.ones(8, 64)},
                  str(self.root / "connector.safetensors"))
        self.model = {"model_family": "ltx2", "model_version": "2.5", "model_dir": str(self.root),
                      "pipeline_contract": "ltx25_lab_native_distilled", "loras": []}
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(ltx25_lab, "inspect_package", return_value=self.root).start()

    def write(self, name="style", target=None, layout="ab", alpha=None, metadata=None):
        target = target or self.target
        a, b = ("lora_A", "lora_B") if layout == "ab" else ("lora_down", "lora_up")
        prefix = "diffusion_model." + target
        tensors = {prefix + "." + a + ".weight": torch.ones(2, 64),
                   prefix + "." + b + ".weight": torch.ones(8, 2)}
        if alpha is not None:
            tensors[prefix + ".alpha"] = torch.tensor(float(alpha))
        path = self.root / (name + ".safetensors")
        save_file(tensors, str(path), metadata=metadata)
        return path

    def test_standard_ab_and_23_metadata_are_admitted_by_actual_targets(self):
        path = self.write(metadata={"model_version": "2.3.0"})
        patched = ltx2_contract.append_ltx2_lora(self.model, path, 0.75)
        self.assertEqual(self.model["loras"], [])
        entry = patched["loras"][0]
        self.assertEqual(entry["mapped_target_count"], 1)
        self.assertEqual(entry["strength"], 0.75)
        self.assertEqual(entry["target_model_version"], "2.5")
        self.assertEqual(len(entry["sha256"]), 64)

    def test_down_up_alpha_and_connector(self):
        path = self.write(target=self.connector, layout="down_up", alpha=4)
        entry = ltx25_lora.inspect_lora(path, self.root)
        self.assertEqual(entry["alpha_scale_range"], [2, 2])
        self.assertEqual(entry["component_pair_counts"], {"connector": 1})

    def test_packed_q8_shape_is_validated(self):
        save_file({"transformer." + self.target + ".weight": torch.zeros(8, 16, dtype=torch.uint32)},
                  str(self.root / "transformer-distilled.safetensors"))
        self.assertEqual(ltx25_lora.inspect_lora(self.write(), self.root)["mapped_target_count"], 1)

    def test_missing_target_rejected(self):
        with self.assertRaisesRegex(ValueError, "not present"):
            ltx25_lora.inspect_lora(self.write(target="transformer_blocks.49.attn1.to_q"), self.root)

    def test_shape_mismatch_rejected(self):
        save_file({"transformer." + self.target + ".weight": torch.ones(7, 64)},
                  str(self.root / "transformer-distilled.safetensors"))
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            ltx25_lora.inspect_lora(self.write(), self.root)

    def test_specialized_and_foreign_metadata_rejected(self):
        for metadata in ({"adapter_type": "DMD"}, {"adapter_type": "ic_lora"},
                         {"modelspec.architecture": "flux"}, {"reference_downscale_factor": "1"}):
            with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                ltx25_lora.inspect_lora(self.write(metadata=metadata), self.root)
        with self.assertRaisesRegex(ValueError, "DMD"):
            ltx25_lora.inspect_lora(self.write(name="ltx25-distilled-lora"), self.root)

    def test_nonfinite_alpha_and_strength_rejected(self):
        with self.assertRaises(ValueError):
            ltx25_lora.inspect_lora(self.write(alpha=float("nan")), self.root)
        with self.assertRaisesRegex(ValueError, "finite"):
            ltx25_lora.append_lora(self.model, "unused", float("inf"))

    def test_trailing_payload_rejected(self):
        path = self.write()
        with path.open("ab") as handle:
            handle.write(b"extra")
        with self.assertRaisesRegex(ValueError, "trailing"):
            ltx25_lora.inspect_lora(path, self.root)

    def test_duplicate_and_zero(self):
        path = self.write()
        self.assertIs(ltx25_lora.append_lora(self.model, "/missing", 0), self.model)
        model = ltx25_lora.append_lora(self.model, path, 1)
        with self.assertRaisesRegex(ValueError, "already attached"):
            ltx25_lora.append_lora(model, path, 0.5)

    def test_replacement_is_detected_before_runtime(self):
        path = self.write()
        model = ltx25_lora.append_lora(self.model, path, 1)
        ltx25_lora.validate_entries(model["loras"], verify_hash=True)
        other = self.write("replacement")
        other.replace(path)
        with self.assertRaisesRegex(ValueError, "changed"):
            ltx25_lora.validate_entries(model["loras"])

    def test_single_and_multi_loader_share_contract_and_clip_passthrough(self):
        import folder_paths
        first, second = self.write(), self.write("second")
        paths = {first.name: str(first), second.name: str(second)}
        clip = {"test": "passthrough"}
        with mock.patch.object(folder_paths, "get_full_path_or_raise", side_effect=lambda kind, name: paths[name]), \
             mock.patch.object(nodes, "resolve_lora_path_or_raise", side_effect=paths.__getitem__):
            single, passed = nodes.SDMLX_LoraLoader().load_lora(self.model, first.name, 0.5, mlx_clip=clip)
            self.assertIs(passed, clip)
            multi, passed = nodes.SDMLX_MultiLoraLoader().load_loras(self.model, mlx_clip=clip,
                slot_count=2, lora_1=first.name, strength_1=0.5, lora_2=second.name, strength_2=-0.25)
            self.assertIs(passed, clip)
            self.assertEqual(multi["loras"][0], single["loras"][0])
            self.assertEqual([e["strength"] for e in multi["loras"]], [0.5, -0.25])
            self.assertEqual(self.model["loras"], [])

    def test_disabled_and_schedule_keep_existing_ux(self):
        loader = nodes.SDMLX_LoraLoader()
        self.assertIs(loader.load_lora(self.model, "missing", enabled=False)[0], self.model)
        with self.assertRaisesRegex(ValueError, "Scheduler"):
            loader.load_lora(self.model, "missing", lora_scheduler={"test": True})

    def test_lora_nodes_do_not_force_resident_reload(self):
        graph = {"1": {"class_type": "SDMLXLTX2Sampler"}, "2": {"class_type": "SDMLX_LoraLoader"}}
        self.assertTrue(ltx25_lab.reusable_graph(graph))

    def test_worker_key_changes_with_lora_strength(self):
        worker = ltx25_lab.ResidentWorker()
        self.addCleanup(worker.stop)
        import sys
        def launch(*args, **kwargs):
            proc = mock.Mock()
            proc.poll.return_value = None
            def done(line):
                (Path(json.loads(line)).parent / "worker-result.json").write_text('{"ok":true}')
            proc.stdin.write.side_effect = done
            return proc
        with mock.patch.object(ltx25_lab.subprocess, "Popen", side_effect=launch) as spawn:
            for index, stack in enumerate(([], [{"strength": 1}], [{"strength": 1}], [{"strength": 0.5}], [])):
                root = self.root / str(index)
                root.mkdir()
                request = root / "request.json"
                request.write_text(json.dumps({"model_dir": str(self.root), "package_identity": [], "loras": stack}))
                worker.run(Path(sys.executable), request, {}, lambda: None)
            self.assertEqual(spawn.call_count, 4)
