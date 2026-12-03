"""SDXL prompt conditioning regression tests against stock ComfyUI.

Each oracle is ComfyUI's own function, imported from the Comfy checkout these tests run
inside (the same way the other Comfy-parity tests here import `comfy.*`). CPU only; no
model weights. Covers the three review cases for the prompt-conditioning PR:

1. Emphasis blend: only weight != 1.0 positions change (bit-identical elsewhere).
2. Window packing: Comfy's word grouping at a 77-token window boundary, for CLIP-L and
   CLIP-G, including padding.
3. CFG with different positive/negative lengths: whole-sequence repeat to the lcm length
   (Comfy's CONDCrossAttn), or separate passes past Comfy's 4x limit -- in both
   sample_latents and Spectrum.
"""
from contextlib import ExitStack
import os
import sys
import unittest
from unittest import mock

import mlx.core as mx
import numpy as np
import torch

from .. import nodes, spectrum
from ..mlx_sd.prompt_weighting import tokenize_with_weights_chunks

mx.set_default_device(mx.cpu)

WINDOW = 77


def comfy_sd1_tokenizer():
    """The HF CLIP tokenizer built from the vocab bundled with Comfy (comfy/sd1_tokenizer),
    i.e. the exact vocab Comfy's SDXL tokenizers use."""
    import comfy.sd1_clip
    from transformers import CLIPTokenizer
    path = os.path.join(os.path.dirname(os.path.realpath(comfy.sd1_clip.__file__)), "sd1_tokenizer")
    return CLIPTokenizer.from_pretrained(path)


class EmphasisBlendTests(unittest.TestCase):
    """Case 1: _blend_toward_empty vs Comfy's ClipTokenWeightEncoder.encode_token_weights."""

    DIM = 16

    def fixtures(self):
        rng = np.random.default_rng(7)
        # Adversarial magnitudes: a large empty baseline and small hidden values, so the
        # naive full-row blend (h - e) * 1.0 + e does not round-trip to h in fp16.
        empty = (300.0 + rng.standard_normal((1, WINDOW, self.DIM)) * 50.0).astype(np.float16)
        pos = (rng.standard_normal((1, WINDOW, self.DIM)) * 1e-3).astype(np.float16)
        neg = (rng.standard_normal((1, WINDOW, self.DIM)) * 1e-3).astype(np.float16)
        pos_weights = [1.0] * WINDOW
        pos_weights[5] = 1.2  # a single weighted token in the positive prompt only
        neg_weights = [1.0] * WINDOW
        return empty, pos, neg, pos_weights, neg_weights

    @staticmethod
    def comfy_blend(hidden, empty, weights):
        """Run Comfy's encode_token_weights with a stub encoder returning fixed outputs."""
        import comfy.sd1_clip

        class StubEncoder(comfy.sd1_clip.ClipTokenWeightEncoder):
            special_tokens = {"start": 49406, "end": 49407, "pad": 49407}

            def encode(self, tokens):
                rows = [torch.from_numpy(hidden.astype(np.float32))[0]]
                if len(tokens) > 1:  # Comfy appends the empty-prompt row when weighted
                    rows.append(torch.from_numpy(empty.astype(np.float32))[0])
                return torch.stack(rows), None

        pairs = [[(49406 if j == 0 else 320, w) for j, w in enumerate(weights)]]
        out, _pooled = StubEncoder().encode_token_weights(pairs)
        return out.numpy()

    def test_fixture_is_adversarial(self):
        empty, pos, _neg, _pw, _nw = self.fixtures()
        naive = ((pos.astype(np.float32) - empty.astype(np.float32)) * np.float32(1.0)
                 + empty.astype(np.float32)).astype(np.float16)
        self.assertFalse(np.array_equal(naive.view(np.uint16), pos.view(np.uint16)),
                         "fixture must expose the full-row blend drift")

    def test_unweighted_positions_and_rows_bit_identical(self):
        empty, pos, neg, pos_weights, neg_weights = self.fixtures()
        hidden = mx.array(np.concatenate([pos, neg], axis=0))
        out = np.array(nodes._blend_toward_empty(hidden, [pos_weights, neg_weights], mx.array(empty)))
        self.assertEqual(out.dtype, np.float16)
        bits_out, bits_in = out.view(np.uint16), np.concatenate([pos, neg]).view(np.uint16)
        # The whole unweighted negative row is untouched.
        np.testing.assert_array_equal(bits_out[1], bits_in[1])
        # Every weight-1.0 positive position is untouched.
        unit = [j for j, w in enumerate(pos_weights) if w == 1.0]
        np.testing.assert_array_equal(bits_out[0, unit], bits_in[0, unit])

    def test_matches_comfy_encode_token_weights(self):
        empty, pos, neg, pos_weights, neg_weights = self.fixtures()
        hidden = mx.array(np.concatenate([pos, neg], axis=0))
        out = np.array(nodes._blend_toward_empty(hidden, [pos_weights, neg_weights], mx.array(empty)))
        # Comfy encodes positive and negative in separate CLIPTextEncode calls.
        comfy_pos = self.comfy_blend(pos, empty, pos_weights)
        comfy_neg = self.comfy_blend(neg, empty, neg_weights)
        # Comfy blends in fp32; SDMLX blends in fp32 and stores the fp16 CLIP dtype.
        np.testing.assert_array_equal(out[0:1].view(np.uint16), comfy_pos.astype(np.float16).view(np.uint16))
        np.testing.assert_array_equal(out[1:2].view(np.uint16), comfy_neg.astype(np.float16).view(np.uint16))
        # And the weighted position really moved.
        self.assertFalse(np.array_equal(out[0, 5], pos[0, 5]))


class WindowPackingTests(unittest.TestCase):
    """Case 2: tokenize_with_weights_chunks vs Comfy's SDXLTokenizer, both encoders."""

    CASES = {
        # The reviewer's fixture: the two-token weighted word must move whole to window 2.
        "boundary_small_group": "cat " * 74 + "(photorealistic:1.2)",
        # A group of >= 8 tokens straddling the boundary is split, not moved.
        "boundary_large_group": "cat " * 70 + "(a red cat with a blue hat and green shoes:1.1)",
        "nested_and_escaped": "a \\(literal\\) photo, ((detailed:1.3) skin), [plain] " + "dog " * 60,
        "comma_group": "(a:0.9, b:0.9)",
        "separate_groups": "(a:0.9), (b:0.9)",
        "short": "a photo of a cat",
        "empty": "",
        "three_windows": " ".join(f"word{i}" for i in range(120)) + " (tail words here:0.8)",
    }

    @classmethod
    def setUpClass(cls):
        from comfy.sdxl_clip import SDXLTokenizer
        cls.comfy = SDXLTokenizer()
        cls.tokenizer = comfy_sd1_tokenizer()

    def sdmlx_windows(self, text, is_g):
        return tokenize_with_weights_chunks(
            self.tokenizer, text, pad_token_id=nodes.sdxl_clip_pad_token_id(is_g))

    def test_windows_match_comfy_ids_and_weights(self):
        for name, text in self.CASES.items():
            expected = self.comfy.tokenize_with_weights(text)
            for key, is_g in (("l", False), ("g", True)):
                with self.subTest(case=name, encoder=key):
                    windows = self.sdmlx_windows(text, is_g)
                    comfy_windows = expected[key]
                    self.assertEqual(len(windows), len(comfy_windows))
                    for (ids, weights), comfy_window in zip(windows, comfy_windows):
                        self.assertEqual(ids, [token for token, _ in comfy_window])
                        self.assertEqual(weights, [w for _t, w in comfy_window])

    def test_reviewer_fixture_layout(self):
        text = self.CASES["boundary_small_group"]
        for is_g, pad in ((False, 49407), (True, 0)):
            (ids0, w0), (ids1, w1) = self.sdmlx_windows(text, is_g)
            # Window 1: bos + 74 cats + eos + 1 pad. Window 2 starts with the weighted word.
            self.assertEqual(ids0[75:], [49407, pad])
            self.assertEqual(w0, [1.0] * WINDOW)
            photorealistic = self.tokenizer.encode("photorealistic", add_special_tokens=False)
            self.assertGreater(len(photorealistic), 1)
            self.assertEqual(ids1[1:1 + len(photorealistic)], photorealistic)
            self.assertEqual(w1[1:1 + len(photorealistic)], [1.2] * len(photorealistic))

    def test_sdmlx_runtime_tokenizer_matches_comfy_vocab(self):
        try:
            runtime = nodes.get_clip_l_tokenizer()
        except Exception as exc:  # offline machine without the HF tokenizer cached
            raise unittest.SkipTest(f"SDMLX runtime tokenizer unavailable: {exc}")
        for text in self.CASES.values():
            self.assertEqual(
                tokenize_with_weights_chunks(runtime, text, pad_token_id=0),
                tokenize_with_weights_chunks(self.tokenizer, text, pad_token_id=0))


def window_cond(windows, offset):
    """(1, windows*77, 4) conditioning whose every window holds distinct values."""
    n = windows * WINDOW
    base = np.arange(n * 4, dtype=np.float32).reshape(1, n, 4) + offset
    return base


class CfgLengthMismatchTests(unittest.TestCase):
    """Case 3: positive/negative of different lengths, vs Comfy's CONDCrossAttn."""

    @staticmethod
    def comfy_batch(pos, neg):
        from comfy.conds import CONDCrossAttn
        a, b = CONDCrossAttn(torch.from_numpy(pos)), CONDCrossAttn(torch.from_numpy(neg))
        if not a.can_concat(b):
            return None
        return torch.cat([a.concat([b])[0:1], b.concat([a])[0:1]]).numpy()

    def test_helper_matches_comfy_concat(self):
        # (positive windows, negative windows): a two-window prompt with a longer one, the
        # reverse, single vs multi, and 4 vs 5 (lcm 20 = 5x the shorter: Comfy won't batch).
        for pos_w, neg_w in ((2, 3), (3, 2), (1, 3), (2, 4), (4, 5)):
            with self.subTest(pos=pos_w, neg=neg_w):
                pos, neg = window_cond(pos_w, 0.0), window_cond(neg_w, 1000.0)
                expected = self.comfy_batch(pos, neg)
                batched = nodes.batchable_cfg_conds(mx.array(pos), mx.array(neg))
                if expected is None:
                    self.assertIsNone(batched)
                    continue
                actual = np.concatenate([np.array(batched[0]), np.array(batched[1])])
                np.testing.assert_array_equal(actual, expected)

    def test_two_window_vs_three_window_repeats_whole_sequences(self):
        pos, neg = window_cond(2, 0.0), window_cond(3, 1000.0)
        p, n = (np.array(x) for x in nodes.batchable_cfg_conds(mx.array(pos), mx.array(neg)))
        self.assertEqual(p.shape[1], 6 * WINDOW)  # lcm(154, 231) = 462, not max = 231
        np.testing.assert_array_equal(p, np.concatenate([pos] * 3, axis=1))
        np.testing.assert_array_equal(n, np.concatenate([neg] * 2, axis=1))

    def run_sample_latents(self, pos_windows, neg_windows):
        """Drive the real SDXL loop with a stub UNet and record the contexts it receives."""
        contexts = []

        def unet(x, timestep, encoder_x, **_):
            contexts.append(np.array(encoder_x))
            return x * 0.1

        dim = 4
        positive = {"cond": mx.array(window_cond(pos_windows, 0.0)[..., :dim]),
                    "pooled": mx.zeros((1, 2)), "text": "positive"}
        negative = {"cond": mx.array(window_cond(neg_windows, 1000.0)[..., :dim]),
                    "pooled": mx.zeros((1, 2)), "text": "negative"}
        curve = np.array([5., 2., 0.], np.float32)
        times = np.array([900., 500., 0.], np.float32)
        replacements = {
            "configure_mlx_memory_limits": mock.Mock(),
            "release_mlx_cache_memory_after_sampling": mock.Mock(),
            "get_unet_model": mock.Mock(return_value=unet),
            "prepare_scheduled_loras_for_unet": mock.Mock(return_value={}),
            "get_step_denoiser": mock.Mock(return_value=None),
            "maybe_run_conditioning_guard": mock.Mock(return_value=None),
            "scheduler_sigmas_and_timesteps": mock.Mock(return_value=(curve, times)),
            "SDMLX_CONDITIONING_DIAGNOSTICS": False, "SDMLX_NAN_DIAGNOSTICS": False,
            "get_sdxl_system_previewer": mock.Mock(return_value=(None, None)),
            "make_comfy_progress_bar": mock.Mock(return_value=None),
        }
        source = np.zeros((1, 2, 3, 4), np.float32)
        with ExitStack() as stack:
            for attr, value in replacements.items():
                stack.enter_context(mock.patch.object(nodes, attr, value))
            nodes.sample_latents(
                {"cache_key": "synthetic", "weights": {}}, positive, negative, 24, 16,
                3, 2, 4.0, "simple", "euler", False, False, True, False,
                initial_latents=mx.array(source), terminal_progress=False)
        return contexts, positive, negative

    def test_sample_latents_batches_at_lcm_length(self):
        contexts, positive, negative = self.run_sample_latents(2, 3)
        self.assertTrue(contexts)
        for context in contexts:
            self.assertEqual(context.shape[:2], (2, 6 * WINDOW))
            expected = self.comfy_batch(np.array(positive["cond"]), np.array(negative["cond"]))
            np.testing.assert_array_equal(context.astype(np.float32), expected.astype(np.float16).astype(np.float32))

    def test_sample_latents_runs_separate_passes_past_comfy_limit(self):
        contexts, positive, negative = self.run_sample_latents(4, 5)
        self.assertEqual(sorted({c.shape[1] for c in contexts}), [4 * WINDOW, 5 * WINDOW])
        self.assertTrue(all(c.shape[0] == 1 for c in contexts))


class DecoratedCfgTests(unittest.TestCase):
    def run_sampler(self, mode, pos_windows, neg_windows):
        """Use constant conditioning per side so repeating a window cannot change the prediction."""
        shapes = []
        control_shapes = []
        model = {"cache_key": "test", "weights": {}}
        adapter = {
            "cond": mx.full((1, 1, 4), 0.75), "uncond": mx.full((1, 1, 4), -0.5),
            "ip_adapter": {f"1.to_{key}_ip.weight": mx.eye(4) for key in ("k", "v")},
        }
        if mode in ("ipadapter", "spectrum"):
            model["ip_adapters"] = [adapter]
        if mode in ("controlnet", "spectrum"):
            model["controlnets"] = [{"controlnet": {}, "control_type": 0, "image": np.ones((1, 16, 24, 3))}]

        def predict(x, context):
            shapes.append((len(x), context.shape[1]))
            value = context[:, 0, 0].reshape(-1, 1, 1, 1)
            if "ip_adapters" in model:
                active = nodes.SDMLX_IPADAPTER_CONTEXT["adapters"][0]
                tokens = nodes.ipadapter_tokens_for_batch(active, len(x), x.dtype)
                expected_tokens = np.where(np.array(value[:, 0, 0, 0]) > 0, 0.75, -0.5)
                np.testing.assert_array_equal(np.array(tokens[:, 0, 0]), expected_tokens)
                k, v = active["prepared_kv"]["1"]
                np.testing.assert_array_equal(np.array(k), np.array(tokens))
                np.testing.assert_array_equal(np.array(v), np.array(tokens))
                value = value + v[:, 0, 0].reshape(-1, 1, 1, 1)
            return x * 0.125 + value

        def control(x, *, encoder_x, control_image, **kwargs):
            self.assertEqual(len(x), len(control_image))
            control_shapes.append((len(x), encoder_x.shape[1]))
            return [mx.zeros_like(x)], mx.broadcast_to(encoder_x[:, 0, :1].reshape(-1, 1, 1, 1), x.shape)

        class TinyUNet:
            down_blocks = up_blocks = ()
            mid_blocks = (lambda x, t: x, lambda x, ctx, *_: predict(x, ctx), lambda x, t: x)
            conv_in = conv_norm_out = conv_out = time_embedding = add_time_proj = staticmethod(lambda x: x)
            timesteps = staticmethod(lambda t: t.reshape(-1, 1))
            add_embedding = staticmethod(lambda emb: emb[:, :1])

            def __call__(self, x, *, encoder_x, control_mid_residual, **kwargs):
                raw = predict(x, encoder_x)
                return raw if control_mid_residual is None else raw + control_mid_residual

        def cond(windows, value):
            return {"cond": mx.full((1, WINDOW * windows, 4), value), "pooled": mx.zeros((1, 2)),
                    "text": str(value)}

        with ExitStack() as stack:
            for name in ("configure_mlx_memory_limits", "release_mlx_cache_memory_after_sampling",
                         "maybe_run_conditioning_guard", "ensure_unet_ipadapter_wrapped"):
                stack.enter_context(mock.patch.object(nodes, name, return_value=None))
            stack.enter_context(mock.patch.object(nodes, "prepare_scheduled_loras_for_unet", return_value={}))
            stack.enter_context(mock.patch.object(nodes, "get_controlnet_union_model", return_value=control))
            stack.enter_context(mock.patch.object(nodes, "get_unet_model", return_value=TinyUNet()))
            profile = stack.enter_context(mock.patch.object(nodes, "profiled_unet_forward",
                                                          wraps=nodes.profiled_unet_forward))
            args = (model, cond(pos_windows, 0.5), cond(neg_windows, -0.25), 24, 16, 3, 2, 4.0,
                    "simple", "euler", False)
            if mode == "spectrum":
                out = spectrum.sample_latents_spectrum(*args, spectrum_verbose=False, spectrum_progress=False,
                                                       compute_dtype="float32")
            else:
                out = nodes.sample_latents(*args, False, True, False, profile_unet=(mode == "profiling"),
                                           terminal_progress=False)
        if "controlnets" in model:
            self.assertEqual(control_shapes, shapes)
        if mode == "profiling":
            self.assertEqual(profile.call_count, len(shapes))
        return np.array(out), shapes

    def test_long_cfg_matches_batched_prediction_without_expanding_either_side(self):
        for mode in ("ipadapter", "controlnet", "profiling", "spectrum"):
            with self.subTest(mode=mode):
                reference, batched = self.run_sampler(mode, 2, 3)
                actual, separate = self.run_sampler(mode, 4, 5)
                self.assertEqual(batched, [(2, 6 * WINDOW)] * 2)
                self.assertEqual(separate, [(1, 4 * WINDOW), (1, 5 * WINDOW)] * 2)
                np.testing.assert_allclose(actual, reference, rtol=2e-5, atol=2e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
