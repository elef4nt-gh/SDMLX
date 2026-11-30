"""Direct learned-parameter adapters; tiny tensors only, no model execution."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
from safetensors.torch import save_file

from .. import ltx2_contract as contract, ltx2_runtime as runtime

TABLES = {
    "audio_scale_shift_table": 2,
    "scale_shift_table": 2,
    **{"transformer_blocks.0." + name: rows for name, rows in (
        ("audio_scale_shift_table", 9), ("scale_shift_table", 9),
        ("audio_prompt_scale_shift_table", 2), ("prompt_scale_shift_table", 2),
        ("scale_shift_table_a2v_ca_audio", 5), ("scale_shift_table_a2v_ca_video", 5))},
}


class LTXDirectLoRATests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self, tables=None, ab=False, alpha=True, dtype=torch.float32):
        tables = TABLES if tables is None else tables
        data, base = {}, {}
        for target, rows in tables.items():
            prefix = "diffusion_model." + target
            data[prefix + (".lora_A.weight" if ab else ".lora_down.weight")] = torch.ones(2, 64) / 16
            data[prefix + (".lora_B.weight" if ab else ".lora_up.weight")] = torch.ones(rows, 2) / 8
            if alpha:
                data[prefix + ".alpha"] = torch.tensor(4.)
            base["transformer." + target] = torch.ones(rows, 64, dtype=dtype)
        adapter = self.root / "adapter.safetensors"
        model = self.root / "transformer.safetensors"
        save_file(data, str(adapter))
        save_file(base, str(model))
        return adapter, model

    def test_all_table_types_keep_exact_names_and_cover_floating_parameters(self):
        for ab in (False, True):
            adapter, model = self.fixture(ab=ab)
            plan = contract.ltx2_lora_tensor_plan(adapter)
            self.assertEqual(set(plan), set(TABLES))
            info = contract.inspect_ltx2_lora(adapter, transformer_path=model, quantization_bits=8)
            self.assertEqual(info["mapped_target_count"], 8)
            self.assertEqual(info["direct_parameter_count"], 8)
            self.assertEqual(info["alpha_scale_range"], [2., 2.])
            self.assertEqual(info["kind"], "standard_audio_video")

    def test_root_audio_table_is_audio_not_video_only(self):
        adapter, model = self.fixture({"audio_scale_shift_table": 2})
        self.assertTrue(contract.inspect_ltx2_lora(adapter, transformer_path=model)["has_audio_targets"])

    def test_missing_and_wrong_shape_tables_still_rejected(self):
        adapter, model = self.fixture({"audio_scale_shift_table": 2})
        save_file({"transformer.audio_scale_shift_table.weight": torch.zeros(2, 64)}, str(model))
        with self.assertRaisesRegex(ValueError, "not present"):
            contract.inspect_ltx2_lora(adapter, transformer_path=model)
        save_file({"transformer.audio_scale_shift_table": torch.zeros(3, 64)}, str(model))
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            contract.inspect_ltx2_lora(adapter, transformer_path=model)

    def test_unknown_direct_roots_and_integer_tables_rejected(self):
        adapter, model = self.fixture({"invented_table": 2})
        with self.assertRaisesRegex(ValueError, "target root"):
            contract.inspect_ltx2_lora(adapter, transformer_path=model)
        adapter, model = self.fixture({"audio_scale_shift_table": 2}, dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "direct table must be floating"):
            contract.inspect_ltx2_lora(adapter, transformer_path=model)

    def test_alpha_free_ab_tables_select_compatibility_but_plain_ab_does_not(self):
        adapter, model = self.fixture(ab=True, alpha=False)
        info = contract.inspect_ltx2_lora(adapter, transformer_path=model)
        pipeline = SimpleNamespace(low_ram_streaming=False)
        with mock.patch.object(runtime, "runtime_lora_paths", return_value=[(str(adapter), 1.)]), \
             mock.patch.object(runtime, "_runtime_connector_supplement", return_value=None):
            runtime.configure_ltx2_runtime_loras(pipeline, {"loras": [info]})
            self.assertTrue(callable(pipeline._fuse_pending_loras))
            plain = SimpleNamespace(low_ram_streaming=False)
            runtime.configure_ltx2_runtime_loras(plain, {"loras": [{"layout_counts": {"ab": 1}}]})
            self.assertFalse(hasattr(plain, "_fuse_pending_loras"))

    def test_dense_table_fusion_matches_torch_formula_and_preserves_dtype(self):
        import mlx.core as mx
        from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime
        activate_vendored_ltx2_runtime()
        for dtype in (mx.float32, mx.bfloat16):
            adapter, _ = self.fixture()
            weights = {k: mx.ones((rows, 64), dtype=dtype) for k, rows in TABLES.items()}
            weights["untouched"] = mx.ones((2, 64), dtype=dtype)
            # Negative/positive ordered strengths, alpha/rank=2, all types.
            actual = runtime.fuse_ltx2_component_loras(weights, [(str(adapter), .75), (str(adapter), -.25)], "transformer")
            mx.eval(actual)
            for target, rows in TABLES.items():
                a, b = torch.ones(2, 64)/16, torch.ones(rows, 2)/8
                expected = torch.ones(rows, 64) + (b * 2 * .75) @ a + (b * 2 * -.25) @ a
                if dtype == mx.bfloat16:
                    expected = expected.bfloat16().float()
                self.assertEqual(actual[target].dtype, dtype)
                np.testing.assert_array_equal(np.asarray(actual[target].astype(mx.float32)), expected.numpy())
            self.assertTrue(mx.array_equal(actual["untouched"], weights["untouched"]).item())

    def test_mixed_linear_q8_and_direct_table_fusion(self):
        import mlx.core as mx
        from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime
        activate_vendored_ltx2_runtime()
        adapter, _ = self.fixture({"scale_shift_table": 2})
        from safetensors.torch import load_file
        data = load_file(str(adapter))
        target = "transformer_blocks.0.attn1.to_q"
        data["diffusion_model." + target + ".lora_down.weight"] = torch.ones(2, 64)/16
        data["diffusion_model." + target + ".lora_up.weight"] = torch.ones(8, 2)/8
        data["diffusion_model." + target + ".alpha"] = torch.tensor(4.)
        save_file(data, str(adapter))
        q, s, b = mx.quantize(mx.sin(mx.arange(512).reshape(8, 64)), group_size=64, bits=8)
        weights = {target+".weight":q, target+".scales":s, target+".biases":b,
                   "scale_shift_table":mx.ones((2, 64))}
        actual = runtime.fuse_ltx2_component_loras(weights, [(str(adapter), .5)], "transformer")
        expected = mx.quantize(mx.dequantize(q, s, b, group_size=64, bits=8) + 1/64, group_size=64, bits=8)
        for suffix, value in zip(("weight", "scales", "biases"), expected):
            self.assertTrue(mx.array_equal(actual[target+"."+suffix], value).item())
        self.assertTrue(mx.array_equal(actual["scale_shift_table"], mx.full((2, 64), 1+1/64)).item())
