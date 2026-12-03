import unittest

import mlx.core as mx
import numpy as np
import torch
from comfy.utils import tiled_scale

from sdmlx_qwen_native.models.flux2.model.flux2_vae.tiled_decode import decode_tiled


class Flux2VAETilingTests(unittest.TestCase):
    def test_three_pass_blend_matches_comfy_on_partial_tiles_and_batches(self):
        # A local mean makes tile boundaries visible, as they are in a real VAE.
        # Distinct batch items also catch accidentally blending across images.
        rng = np.random.default_rng(206)
        with mx.stream(mx.cpu):
            for height, width, overlap in ((70, 83, 8), (17, 91, 8), (16, 23, 0)):
                with self.subTest(height=height, width=width, overlap=overlap):
                    samples = rng.uniform(-1, 1, (2, 3, height, width)).astype(np.float32)

                    def expand(tile):
                        pixels = tile + tile.mean(axis=(2, 3), keepdims=True)
                        return np.repeat(np.repeat(pixels, 8, axis=2), 8, axis=3)

                    def mlx_decode(tile):
                        return mx.array(expand(np.asarray(tile)))

                    def torch_decode(tile):
                        return torch.from_numpy(expand(tile.numpy()))

                    reference = sum(
                        tiled_scale(torch.from_numpy(samples), torch_decode, w, h, overlap,
                                    upscale_amount=8, output_device="cpu")
                        for w, h in ((32, 128), (128, 32), (64, 64))
                    ) / 3
                    actual = decode_tiled(mx.array(samples), mlx_decode, overlap)
                    np.testing.assert_allclose(np.asarray(actual), reference.numpy(), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
