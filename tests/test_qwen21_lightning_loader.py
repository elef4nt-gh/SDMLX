"""LightX2V dotted LoRA names through the existing loader; synthetic CPU data only.

The official header at lightx2v/Qwen-Image-2.1-Lightning revision
6b0a1176327c01522a44276c5da67331a025b6fc
contains 32 blocks x four attention targets, F32 A[16,4096]/B[4096,16],
PEFT rank16/alpha16. The real-shape fixture is sparse and never loads tensors;
the separate loading/operation fixtures use tiny matrices and explicit CPU.
"""
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

import mlx.core as mx
from mlx import nn
import numpy as np
from safetensors.numpy import save_file

from ..qwen21_native import turbo
from ..qwen21_native.contract import read_header


ATTENTION_TARGETS = ("to_q", "to_k", "to_v", "to_out.0")
DOTTED_SUFFIXES = (".lora.down.weight", ".lora.up.weight")
LEGACY_SUFFIXES = ((".lora_A.default.weight", ".lora_B.default.weight"),
                   (".lora_A.weight", ".lora_B.weight"),
                   (".lora_down.weight", ".lora_up.weight"))


def metadata(alpha=16):
    return {"format": "pt", "lora_adapter_metadata": json.dumps({
        "transformer.peft_type": "LORA", "transformer.bias": "none",
        "transformer.r": 16, "transformer.lora_alpha": alpha,
        "transformer.use_rslora": False, "transformer.lora_dropout": 0.,
        "transformer.rank_pattern": {}, "transformer.alpha_pattern": {},
        "transformer.target_modules": [f"attn.{target}" for target in ATTENTION_TARGETS],
    })}


def target_names():
    return {f"transformer_blocks.{i}.attn.{target}"
            for i in range(32) for target in ATTENTION_TARGETS}


def tiny_tensors(targets=None, suffixes=DOTTED_SUFFIXES):
    values = {}
    for index, target in enumerate(sorted(target_names() if targets is None else targets)):
        values[f"transformer.{target}{suffixes[0]}"] = (
            np.arange(32, dtype=np.float32).reshape(16, 2) + index) / 32
        values[f"transformer.{target}{suffixes[1]}"] = (
            np.arange(48, dtype=np.float32).reshape(3, 16) - index) / 64
    return values


class Qwen21LightningLoaderTests(unittest.TestCase):
    def setUp(self):
        previous_device = mx.default_device()
        mx.set_default_device(mx.cpu)
        self.addCleanup(mx.set_default_device, previous_device)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "lightning.safetensors"

    def write(self, values, alpha=16):
        save_file(values, str(self.path), metadata=metadata(alpha))
        return turbo.inspect_adapter(self.path)

    def test_all_32_blocks_normalize_and_load_without_transposing_or_casting(self):
        values = tiny_tensors()
        descriptor = self.write(values)
        self.assertEqual(descriptor["target_count"], 128)
        self.assertEqual(descriptor["mapping"], {name: name for name in target_names()})
        self.assertEqual(set(descriptor["raw_keys"]), set(values))
        self.assertEqual((descriptor["rank"], descriptor["alpha"]), (16, 16.))
        self.assertEqual(set(descriptor["scales"].values()), {1.})
        self.assertIsNone(descriptor["profile"])
        weights = turbo.load_adapter_weights(descriptor)
        self.assertEqual(set(weights), {f"transformer.{target}.lora_{side}.weight"
                                       for target in target_names() for side in ("A", "B")})
        for target in target_names():
            self.assertEqual(descriptor["sources"][target], {
                "A": f"transformer.{target}{DOTTED_SUFFIXES[0]}",
                "B": f"transformer.{target}{DOTTED_SUFFIXES[1]}",
                "rows": None, "source": target, "dtype": "F32",
            })
            for side, suffix in zip(("A", "B"), DOTTED_SUFFIXES):
                weight = weights[f"transformer.{target}.lora_{side}.weight"]
                self.assertEqual(weight.dtype, mx.float32)
                np.testing.assert_array_equal(np.asarray(weight), values[f"transformer.{target}{suffix}"])

    def test_original_header_geometry_is_admitted_without_full_tensor_allocation(self):
        # 64MiB logical zero payload, sparse on disk; inspect streams its hash.
        # No real adapter weights or 4096-wide MLX model are created.
        header = {"__metadata__": metadata()}
        end = 0
        for target in sorted(target_names()):
            for suffix, shape in zip(DOTTED_SUFFIXES, ([16, 4096], [4096, 16])):
                size = math.prod(shape) * 4
                header[f"transformer.{target}{suffix}"] = {
                    "dtype": "F32", "shape": shape, "data_offsets": [end, end + size],
                }
                end += size
        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        with self.path.open("wb") as stream:
            stream.write(struct.pack("<Q", len(encoded)))
            stream.write(encoded)
            stream.truncate(8 + len(encoded) + end)
        actual = read_header(self.path)
        self.assertEqual(len(actual), 256)
        self.assertEqual(end, 64 * 1024 * 1024)
        self.assertEqual(actual, {k: v for k, v in header.items() if k != "__metadata__"})
        descriptor = turbo.inspect_adapter(self.path)
        self.assertEqual(descriptor["mapping"], {name: name for name in target_names()})
        self.assertEqual((descriptor["rank"], descriptor["alpha"]), (16, 16.))
        self.assertEqual(set(descriptor["scales"].values()), {1.})

    def test_metadata_alpha_and_user_strength_are_applied_once(self):
        target = "transformer_blocks.0.attn.to_q"
        values = tiny_tensors([target])
        descriptor = self.write(values, alpha=32)
        self.assertEqual(descriptor["scales"], {target: 2.})
        # Exercise the real branch with a tiny native Linear target.
        base = nn.Linear(2, 3, bias=False)
        base.weight = mx.array([[.25, -.5], [1., .25], [-.5, .5]])
        weights = turbo.load_adapter_weights(descriptor)
        layer = turbo.UnmergedLinear(base,
            weights[f"transformer.{target}.lora_A.weight"],
            weights[f"transformer.{target}.lora_B.weight"],
            descriptor["scales"][target] * .5)
        x = np.asarray([[.5, -.25]], dtype=np.float32)
        expected = x @ np.asarray(base.weight).T + (
            (x @ values[f"transformer.{target}{DOTTED_SUFFIXES[0]}"].T) @
            values[f"transformer.{target}{DOTTED_SUFFIXES[1]}"].T)
        np.testing.assert_array_equal(np.asarray(layer(mx.array(x))), expected)

    def test_existing_suffix_formats_retain_mapping_and_scaling(self):
        target = "transformer_blocks.31.attn.to_out.0"
        for suffixes in LEGACY_SUFFIXES:
            with self.subTest(suffixes=suffixes):
                descriptor = self.write(tiny_tensors([target], suffixes))
                self.assertEqual(descriptor["mapping"], {target: target})
                self.assertEqual(descriptor["scales"], {target: 1.})

    def test_mixed_legacy_and_dotted_duplicates_are_rejected_for_both_sides(self):
        target = "transformer_blocks.0.attn.to_k"
        for suffixes in LEGACY_SUFFIXES:
            for index, side in enumerate(("A", "B")):
                values = tiny_tensors([target])
                values[f"transformer.{target}{suffixes[index]}"] = values[
                    f"transformer.{target}{DOTTED_SUFFIXES[index]}"]
                with self.subTest(side=side, suffixes=suffixes), \
                        self.assertRaisesRegex(ValueError, f"duplicate {side} tensor"):
                    self.write(values)

    def test_missing_up_pair_remains_an_error(self):
        values = tiny_tensors(["transformer_blocks.0.attn.to_v"])
        del values[next(key for key in values if key.endswith(DOTTED_SUFFIXES[1]))]
        with self.assertRaisesRegex(ValueError, "incomplete A/B"):
            self.write(values)

    def test_truncated_payload_remains_an_error(self):
        self.write(tiny_tensors(["transformer_blocks.0.attn.to_q"]))
        with self.path.open("r+b") as stream:
            stream.truncate(self.path.stat().st_size - 4)
        with self.assertRaisesRegex(ValueError, "Incomplete/invalid Safetensors payload"):
            turbo.inspect_adapter(self.path)


if __name__ == "__main__":
    unittest.main()
