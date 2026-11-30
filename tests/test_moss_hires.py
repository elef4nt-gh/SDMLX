"""Full-frame MOSS Hires routing and spatial VAE tiling."""
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import torch

from .. import moss_assets, moss_nodes, nodes
from ..moss_native.vae import decode_packed_tiled


class MossHiresTests(unittest.TestCase):
    def options(self):
        return dict(mlx_model={'model_family':'moss-image', 'loras':[{'region':{'number':2}}]},
                    mlx_vae={'type':'moss-image'}, positive={'model_family':'moss-image'},
                    negative={'model_family':'moss-image'}, image=torch.zeros((2, 48, 80, 3)),
                    scale_factor=1.5, custom_size=False, custom_width=256, custom_height=256,
                    resize_method='lanczos', denoise=.35, seed=42, steps=7, cfg=2.5,
                    sampler_name='er_sde', scheduler='simple', force_no_cfg=False, speed_patch='None',
                    patch_strength=.75, spectrum_acceleration='auto', decode_mode='tiled',
                    decode_tile_size=512, decode_overlap=64, preview=True)

    def test_full_canvas_controls_and_latent_port(self):
        options = self.options()
        source, sampled, image = object(), object(), object()
        with patch.object(moss_assets, 'resolve_vae'), patch.object(moss_nodes, 'vae_execute',
                side_effect=[source, image]) as vae, patch.object(moss_nodes, 'sample',
                return_value=(None, sampled)) as sample:
            self.assertEqual(nodes.SDMLX_HiresFix().upscale(**options, speed_patch_input='external'), (image, sampled))
        self.assertEqual(tuple(vae.call_args_list[0].args[1].shape), (2,80,128,3))
        sample.assert_called_once_with(options['mlx_model'], options['mlx_vae'], options['positive'],
            options['negative'], source, 42, 7, 2.5, 'er_sde', 'simple', .35, False,
            decode=False, speed_patch='external', patch_strength=.75, preview=True)
        vae.assert_called_with(options['mlx_vae'], sampled, tile_size=512, overlap=64)

    def test_invalid_pair_or_explicit_spectrum_rejected_before_encode(self):
        for change, error in (({'positive':{'model_family':'sdxl'}}, RuntimeError),
                              ({'spectrum_acceleration_advanced':{}}, ValueError)):
            with self.subTest(change=change), patch.object(moss_assets,'resolve_vae'), patch.object(moss_nodes,'vae_execute') as vae:
                with self.assertRaises(error):
                    nodes.SDMLX_HiresFix().upscale(**(self.options() | change))
                vae.assert_not_called()

    def test_packed_tiles_and_batch_preserve_spatial_coordinates(self):
        class Decoder:
            def decode_packed(self, tile):
                return mx.repeat(mx.repeat(tile[:,:3],16,axis=2),16,axis=3)
        with mx.stream(mx.cpu):
            packed = mx.arange(2*128*7*9).reshape(2,128,7,9).astype(mx.float32)/1000
            expected = np.asarray(Decoder().decode_packed(packed))
            for size,overlap in ((512,128),(64,16),(64,64),(64,0)):
                with self.subTest(tile=size,overlap=overlap):
                    actual = np.asarray(decode_packed_tiled(Decoder(),packed,size,overlap))
                    np.testing.assert_allclose(actual, expected, atol=5e-6)
