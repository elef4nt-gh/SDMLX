import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from safetensors.torch import save_file

from ..ltx25_source import CommunitySource, explicit_version


class LTX25CommunitySourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.prefix = "model.diffusion_model.transformer_blocks.0.attn1.to_q."

    def source(self, fmt="int8_tensorwise", overrides=None, omit=None):
        conf = {"format": fmt, "convrot_groupsize": 256}
        weight = torch.arange(-128, 128, dtype=torch.int8).repeat(4, 1)
        if fmt == "int8_tensorwise":
            conf["convrot"] = True
            data = {"weight": weight, "weight_scale": torch.full((4, 1), 0.03125)}
        else:
            conf["group_size"] = 16
            data = {"weight": weight[:, :128].contiguous(),
                    "weight_s_rel": torch.full((4, 16), 12.0).to(torch.float8_e4m3fn),
                    "weight_s_channel": torch.full((4,), 0.03125),
                    "weight_codebook": torch.arange(-8, 8, dtype=torch.float32) / 8}
        data["comfy_quant"] = torch.tensor(list(json.dumps(conf).encode()), dtype=torch.uint8)
        data.update(overrides or {})
        if omit:
            data.pop(omit)
        path = self.root / "community.safetensors"
        save_file({self.prefix + k: v for k, v in data.items()}, str(path),
                  metadata={"model_version": "2.5.0", "config": '{"transformer": {"ff_bias": false}}'})
        return CommunitySource(path), data

    def test_explicit_25_and_int8_shape(self):
        source, _ = self.source()
        self.assertEqual(explicit_version(source.path), "2.5.0")
        self.assertEqual(source.formats, {"int8_tensorwise": 1})
        self.assertEqual(next(iter(source.plan.values()))["shape"], (4, 256))

    def test_w4_logical_shape_not_packed_shape(self):
        source, _ = self.source("asym_w4a8_int8")
        self.assertEqual(next(iter(source.plan.values()))["shape"], (4, 256))

    def test_unknown_format_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported.*quantization"):
            self.source("private_int4")

    def test_missing_or_bad_sidecar_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing.*sidecar"):
            self.source(omit="weight_scale")
        with self.assertRaisesRegex(ValueError, "scale layout"):
            self.source(overrides={"weight_scale": torch.ones(7)})
        with self.assertRaisesRegex(ValueError, "scale layout"):
            self.source("asym_w4a8_int8", overrides={"weight_s_rel": torch.ones(4, 15)})

    def test_invalid_rotation_rejected(self):
        conf = torch.tensor(list(b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128}'), dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, "power of four"):
            self.source(overrides={"comfy_quant": conf})

    def test_integer_without_descriptor_rejected(self):
        with self.assertRaisesRegex(ValueError, "descriptor"):
            self.source(omit="comfy_quant")

    def test_missing_source_targets_not_borrowed_silently(self):
        source, _ = self.source()
        (self.root / "embedded_config.json").write_text('{"transformer":{"ff_bias":false}}')
        save_file({"transformer.transformer_blocks.0.attn1.to_q.weight": torch.ones(4, 256)}, str(self.root / "transformer-distilled.safetensors"))
        save_file({"connector.missing.weight": torch.ones(4, 256)}, str(self.root / "connector.safetensors"))
        with self.assertRaisesRegex(ValueError, "missing=.*connector"):
            source.validate_against(self.root)

    def test_config_mismatch_rejected(self):
        source, _ = self.source()
        (self.root / "embedded_config.json").write_text('{"transformer":{"ff_bias":true}}')
        with self.assertRaisesRegex(ValueError, "architecture differs"):
            source.validate_against(self.root)

    def test_dense_reconstruction_matches_comfy_eager(self):
        try:
            import mlx.core as mx
            from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
            from comfy_kitchen.backends.eager.w4a8_int8 import dequantize_w4a8_int8_weight
        except ImportError:
            self.skipTest("Requires M5 reference comfy-kitchen and MLX; no dependency changes.")
        from ..ltx25_quant import decode
        for fmt in ("int8_tensorwise", "asym_w4a8_int8"):
            with self.subTest(fmt=fmt):
                source, data = self.source(fmt)
                if fmt == "int8_tensorwise":
                    expected = dequantize_int8_convrot_weight(data["weight"], data["weight_scale"], 256).bfloat16()
                else:
                    expected = dequantize_w4a8_int8_weight(data["weight"], data["weight_s_rel"], data["weight_s_channel"], data["weight_codebook"], group_size=16, convrot_groupsize=256)
                actual = decode(next(iter(source.plan.values())))
                mx.eval(actual)
                np.testing.assert_array_equal(np.asarray(actual.astype(mx.float32)), expected.float().numpy())
