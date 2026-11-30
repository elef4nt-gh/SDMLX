"""Numerical/cache gates against the live native source; no checkpoint or workflow run.

Adapted from the isolated Qwen21-Fused-RoPE-2026-10-11 handoff tests.
May run directly without importing the Comfy custom-node registry.
"""
from pathlib import Path
import gc
import importlib
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
import mlx.core as mx

# Installation verifier explicitly binds this test to the active suite tree.
ROOT = Path(globals().get('_SUITE_ROOT', Path(__file__).resolve().parents[1]))


def load(kind):
    name = "rope_" + kind
    package = types.ModuleType(name)
    package.__path__ = [str(ROOT)]
    sys.modules.setdefault(name, package)
    return importlib.import_module(name + ".qwen21_native.native.model.qwen21_transformer.qwen21_attention")


candidate = load("candidate")
before = load("before")
# Independent test-only namespace: exercise the retained original implementation.
# Both transformers otherwise import the same current suite source.
before.Qwen21Attention._apply_rope = staticmethod(before.Qwen21Attention._apply_rope_reference)
fused = importlib.import_module("rope_candidate.qwen21_native.native.model.qwen21_transformer.qwen21_fused_rope")
ref = before.Qwen21Attention._apply_rope


def inputs(shape, seed=42, dtype=mx.bfloat16):
    x = (mx.random.normal(shape, key=mx.random.key(seed)) * 4).astype(dtype)
    a = mx.random.uniform(-100, 100, (shape[1], shape[3] // 2), key=mx.random.key(seed + 1))
    return x, mx.cos(a), mx.sin(a)


def bit_array(x):
    # Exact BF16->FP32 promotion retains finite values and the sign of zero.
    return np.array(x.astype(mx.float32)).view(np.uint32)


def nonfinite_inputs():
    values = np.array([0., -0., 1., -1., np.inf, -np.inf, np.nan, 1e-38], np.float32)
    x = mx.array(np.tile(values, 2).reshape(1, 2, 1, 8)).astype(mx.bfloat16)
    c = mx.array([[1., 0., -1., 1.], [-1., 1., 0., -1.]])
    s = mx.array([[0., 1., 0., -1.], [0., -1., 1., 0.]])
    return x, c, s


class ReferenceCases:
    def tearDown(self):
        gc.collect()
        mx.clear_cache()

    def same(self, actual, expected):
        self.assertEqual(actual.dtype, expected.dtype)
        np.testing.assert_array_equal(bit_array(actual), bit_array(expected))

    def test_reference_precision_fallback(self):
        for dtype in (mx.float16, mx.float32):
            data = inputs((1, 17, 3, 8), dtype=dtype)
            self.assertFalse(fused._eligible(*data))
            self.same(candidate.Qwen21Attention._apply_rope(*data), ref(*data))

    def test_tiny_native_transformer_t2i_and_multireference_cache(self):
        suffix = ".qwen21_native.native.model.qwen21_transformer.qwen21_transformer"
        old_cls = importlib.import_module("rope_before" + suffix).Qwen21Transformer
        new_cls = importlib.import_module("rope_candidate" + suffix).Qwen21Transformer
        config = types.SimpleNamespace(width=32, height=32, scheduler=types.SimpleNamespace(sigmas=[1., .8, .4]))
        kwargs = dict(in_channels=64, out_channels=64, num_layers=2, attention_head_dim=8,
                      num_attention_heads=2, context_in_dim=16, mlp_ratio=3, axes_dims_rope=(2, 2, 4))
        old, new = old_cls(**kwargs), new_cls(**kwargs)
        old.set_dtype(mx.bfloat16)
        new.set_dtype(mx.bfloat16)
        new.update(old.parameters())
        latent = mx.random.normal((1, 4, 64), key=mx.random.key(10)).astype(mx.bfloat16)
        text = mx.random.normal((1, 9, 16), key=mx.random.key(11)).astype(mx.bfloat16)
        references = [mx.random.normal((1, 64, 2, 3), key=mx.random.key(12)).astype(mx.bfloat16),
                      mx.random.normal((1, 64, 1, 2), key=mx.random.key(13)).astype(mx.bfloat16)]
        for t in range(3):
            self.same(new(t, config, latent, text), old(t, config, latent, text))
        for refs, slots in (([], []), (references, [3, 6])):
            cache_old, cache_new = {}, {}
            for t in range(3):
                self.same(new.edit(t, config, latent, text, refs, slots, cache_new),
                          old.edit(t, config, latent, text, refs, slots, cache_old))
                for a, b in zip(cache_new["layers"], cache_old["layers"]):
                    for ka, kb in zip(a["kv"], b["kv"]):
                        self.same(ka, kb)


class CPURoPETests(ReferenceCases, unittest.TestCase):
    def setUp(self):
        self.addCleanup(mx.set_default_device, mx.default_device())
        mx.set_default_device(mx.cpu)

    def test_dispatch_uses_reference_without_touching_metal(self):
        for data in (inputs((1, 7, 2, 8)), nonfinite_inputs()):
            self.assertFalse(fused._eligible(*data))
            with patch.object(fused, "check_exact") as validate, patch.object(fused, "fused_rope") as kernel:
                self.same(candidate.Qwen21Attention._apply_rope(*data), ref(*data))
            validate.assert_not_called()
            kernel.assert_not_called()


class MetalRoPETests(ReferenceCases, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if mx.default_device() != mx.gpu or not mx.metal.is_available():
            raise unittest.SkipTest("Requires the Metal GPU test run")

    def test_machine_self_check_and_enabled_dispatch(self):
        self.assertTrue(fused.check_exact(ref))
        data = inputs((1, 17, 3, 8))
        self.same(candidate.Qwen21Attention._apply_rope(*data), ref(*data))
        self.assertIs(fused.status()["validated"].get(str(mx.bfloat16)), True)

    def test_real_shapes_joint_target_and_multiple_reference_prefixes(self):
        for length in (1, 22, 598, 4096, 4503, 8244):
            with self.subTest(length=length):
                data = inputs((1, length, 32, 128), seed=length)
                self.same(fused.fused_rope(*data), ref(*data))
                self.same(fused.fused_rope(*data), mx.compile(ref)(*data))

    def test_batch_heads_tail_and_strided_inputs(self):
        for shape in ((2, 17, 3, 8), (3, 11, 2, 16), (1, 5, 1, 6)):
            data = inputs(shape)
            self.same(fused.fused_rope(*data), ref(*data))
        x, c, s = inputs((2, 38, 5, 16))
        data = x[:, ::2, ::2, ::2], c[::2, ::2], s[::2, ::2]
        self.same(fused.fused_rope(*data), ref(*data))

    def test_target_coordinate_slice(self):
        x, c, s = inputs((1, 105, 4, 16))
        data = x[:, 41:], c[41:], s[41:]
        self.same(fused.fused_rope(*data), ref(*data))

    def test_failed_arithmetic_check_keeps_reference(self):
        saved = dict(fused._validated)
        try:
            fused._validated.clear()
            data = inputs((1, 7, 2, 8))
            with patch.object(fused, "check_exact", return_value=False):
                self.same(candidate.Qwen21Attention._apply_rope(*data), ref(*data))
            self.assertEqual(fused.status()["validated"], {str(mx.bfloat16): False})
        finally:
            fused._validated.clear()
            fused._validated.update(saved)

    def test_compiled_dispatch_after_validation(self):
        data = inputs((1, 17, 3, 8))
        candidate.Qwen21Attention._apply_rope(*data)
        self.same(mx.compile(candidate.Qwen21Attention._apply_rope)(*data),
                  mx.compile(ref)(*data))

    def test_zero_and_nonfinite_arithmetic(self):
        x, c, s = nonfinite_inputs()
        self.same(fused.fused_rope(x, c, s), ref(x, c, s))

    def test_global_rng_unchanged_by_self_check(self):
        mx.random.seed(938)
        expected = mx.random.normal((31,))
        mx.eval(expected)
        mx.random.seed(938)
        fused.check_exact(ref)
        actual = mx.random.normal((31,))
        self.same(actual, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
