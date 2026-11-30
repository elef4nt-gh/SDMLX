"""Small real-array regression; no full checkpoint/model is loaded."""
import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten

# Avoid booting Comfy and importing the entire Suite for this mapping test.
ROOT = Path(os.environ.get("SDMLX_TEST_ROOT", Path(__file__).resolve().parents[1]))
PACKAGE = "_sdmlx_clip_mapping_test"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = package
spec = importlib.util.spec_from_file_location(PACKAGE + ".sdxl_adapter", ROOT / "sdxl_adapter.py")
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class WrappedEmbeddingTests(unittest.TestCase):
    def test_canonical_wins_independent_of_order_and_prefix(self):
        for mapper in (adapter.map_clip_l_weights, adapter.map_clip_g_weights):
            for prefix in ("", "text_model."):
                key = prefix + "embeddings.token_embedding.weight"
                extra = key.replace(".weight", ".wrapped.weight")
                normal = mx.ones((8, 4))
                wrapped = mx.zeros((8, 4))  # Must NOT substitute even if different.
                for pairs in ([(key, normal), (extra, wrapped)], [(extra, wrapped), (key, normal)]):
                    expected = mapper({key: normal})
                    actual = mapper(dict(pairs))
                    self.assertEqual([k for k, _ in actual], [k for k, _ in expected])
                    self.assertIs(actual[0][1], normal)
                    module = nn.Module()
                    # Real MLX module tree matching the mapper's destination.
                    dest = actual[0][0].split(".")
                    current = module
                    for part in dest[:-2]:
                        current[part] = nn.Module()
                        current = current[part]
                    current[dest[-2]] = nn.Embedding(8, 4)
                    module.update(tree_unflatten(actual))
                    mx.eval(module.parameters())

    def test_wrapper_only_is_explicit_error(self):
        with self.assertRaisesRegex(ValueError, "canonical.*missing"):
            adapter.map_clip_l_weights({"text_model.embeddings.token_embedding.wrapped.weight": mx.zeros((8, 4))})

    def test_unknown_paths_are_not_silently_filtered(self):
        result = adapter.map_clip_l_weights({"unrecognized.wrapped.weight": mx.ones((2, 2))})
        self.assertTrue(any("wrapped" in k for k, _ in result))

    def test_split_matches_reported_checkpoint_key_layout(self):
        normal = mx.ones((8, 4))
        source = {
            "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight": normal,
            "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.wrapped.weight": mx.zeros((8, 4)),
            "conditioner.embedders.1.model.token_embedding.weight": normal,
            "conditioner.embedders.1.model.transformer.text_model.embeddings.token_embedding.wrapped.weight": mx.zeros((8, 4)),
        }
        groups = adapter.split_sdxl_checkpoint(source)
        for name in ("clip_l", "clip_g"):
            mapped = adapter.map_clip_l_weights(groups[name])
            self.assertEqual(len(mapped), 1)
            self.assertTrue(bool(mx.all(mapped[0][1] == 1)))


if __name__ == "__main__":
    unittest.main()
