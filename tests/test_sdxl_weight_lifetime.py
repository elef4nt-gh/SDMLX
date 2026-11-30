import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from safetensors.numpy import save_file

from ..nodes import PackageUNetWeights, tokenizer_is_usable


class PackageWeightTests(unittest.TestCase):
    def test_each_build_reads_the_original_arrays(self):
        for suffix in (".safetensors", ".npz"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / ("unet" + suffix)
                arrays = {"linear.weight": np.ones((2, 4), dtype=np.float16)}
                if suffix == ".npz":
                    np.savez(path, **arrays)
                else:
                    save_file(arrays, str(path))
                weights = PackageUNetWeights(path, arrays)
                self.assertEqual(list(weights), list(arrays))
                first = dict(weights.items())
                second = dict(weights.items())
                self.assertIsNot(first["linear.weight"], second["linear.weight"])
                np.testing.assert_array_equal(second["linear.weight"], arrays["linear.weight"])
                replacement = path.with_suffix(".new")
                replacement.write_bytes(path.read_bytes())
                os.replace(replacement, path)
                with self.assertRaisesRegex(RuntimeError, "reload the checkpoint"):
                    weights.items()

    def test_unified_tokenizer_requires_a_working_vocabulary(self):
        tokenizer = SimpleNamespace(vocab_size=49408, init_kwargs={"tokenizer_file": "tokenizer.json"},
                                    all_special_ids=[0, 1], encode=Mock(side_effect=[[5], [7]]))
        self.assertTrue(tokenizer_is_usable(tokenizer))
        for rows in (([0], [1]), ([5], [5]), ([], [7])):
            tokenizer.encode = Mock(side_effect=rows)
            self.assertFalse(tokenizer_is_usable(tokenizer))
        tokenizer.vocab_size = 2
        self.assertFalse(tokenizer_is_usable(tokenizer))
