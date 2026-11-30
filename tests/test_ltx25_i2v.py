import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np

from ..ltx25_i2v import prepare_images, masked_prediction, CONTRACT


class RedgraftI2VTests(unittest.TestCase):
    def test_pixels_match_reference_nodes_including_odd_resize(self):
        import torch
        import os
        import sys
        from unittest.mock import patch
        # Suite's standalone test bootstrap can prepend its own nodes.py;
        # Comfy extras must resolve the real top-level Comfy nodes module.
        with patch.object(sys, 'path', [os.environ['COMFYUI_ROOT'], *sys.path]):
            from comfy_extras.nodes_post_processing import scale_dimensions
            from comfy_extras.nodes_dataset import ResizeImagesByLongerEdgeNode
            from comfy_extras.nodes_lt import LTXVImgToVideoInplace, preprocess
        image = np.random.default_rng(42).random((1, 31, 47, 3), dtype=np.float32)
        target = scale_dimensions(torch.from_numpy(image), 704, 448, "lanczos", "center")
        resized = ResizeImagesByLongerEdgeNode._process(target, longer_edge=1536)
        self.assertEqual(tuple(resized.shape[1:3]), (977, 1536))
        compressed = torch.stack([preprocess(resized[0], crf=18)])
        class Encoder:
            downscale_index_formula = (8, 32, 32)
            def encode(self, pixels):
                self.pixels = pixels
                return torch.zeros((1, 128, 1, pixels.shape[1]//32, pixels.shape[2]//32))
        with tempfile.TemporaryDirectory() as directory:
            result = prepare_images(image, 704, 448, directory)
            self.assertEqual(result["contract"], CONTRACT)
            self.assertEqual(result["stage2_crf"], 18)
            for stage, pixels, w, h, strength in ((1, compressed, 352, 224, .7), (2, compressed, 704, 448, 1.)):
                encoder = Encoder()
                latent = {"samples": torch.zeros((1, 128, 2, h//32, w//32))}
                LTXVImgToVideoInplace.execute(encoder, pixels, latent, strength)
                np.testing.assert_array_equal(np.load(result[f"stage{stage}"]), encoder.pixels.numpy())

    def test_fractional_mask_matches_comfy_input_global_sigma_output_contract(self):
        import mlx.core as mx
        captured = {}
        def velocity(**kwargs):
            captured.update(kwargs)
            return mx.full(kwargs["video_latent"].shape, 2.), mx.full(kwargs["audio_latent"].shape, -1.)
        video = mx.array([[[4.], [4.], [4.]]])
        audio = mx.array([[[3.]]])
        vm = mx.array([[[0.], [.3], [1.]]])
        vs = SimpleNamespace(denoise_mask=vm, clean_latent=mx.ones_like(video))
        aus = SimpleNamespace(denoise_mask=mx.ones_like(audio), clean_latent=mx.zeros_like(audio))
        v, a = masked_prediction(SimpleNamespace(model=velocity), video, audio, vs, aus, .5)
        np.testing.assert_allclose(np.array(v).ravel(), [1., .97, 3.], atol=1e-6)
        np.testing.assert_allclose(np.array(a).ravel(), [3.5], atol=1e-6)
        expected = (video * vm + vs.clean_latent * (1-vm)).astype(mx.bfloat16).astype(mx.float32)
        np.testing.assert_array_equal(np.array(captured['video_latent'].astype(mx.float32)), np.array(expected))
        np.testing.assert_allclose(np.array(captured['video_timesteps']).ravel(), [0, .15, .5], atol=1e-7)

    def test_all_ones_mask_reduces_to_unconditioned_velocity_conversion(self):
        import mlx.core as mx
        def velocity(**kwargs):
            return mx.ones_like(kwargs['video_latent']), mx.ones_like(kwargs['audio_latent'])
        x = mx.full((1, 2, 3), 2.)
        state = SimpleNamespace(denoise_mask=mx.ones((1, 2, 1)), clean_latent=mx.zeros_like(x))
        v, a = masked_prediction(SimpleNamespace(model=velocity), x, x, state, state, .5)
        np.testing.assert_array_equal(np.array(v), np.full((1, 2, 3), 1.5))
        np.testing.assert_array_equal(np.array(a), np.array(v))
