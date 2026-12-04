"""Compare the complete native forward to Comfy, including both kinds of padding."""
import importlib.util
import unittest

HAS_RUNTIME = all(importlib.util.find_spec(module) is not None for module in ('mlx', 'comfy', 'torch'))


@unittest.skipUnless(HAS_RUNTIME, 'requires MLX and Comfy')
class ZImageParity(unittest.TestCase):
    def test_comfy_velocity(self):
        import torch
        import numpy as np
        import mlx.core as mx
        from comfy.ldm.lumina.model import NextDiT
        import comfy.ops
        from ..zimage_transformer import Transformer

        torch.manual_seed(42)
        config = dict(dim=256, cap_feat_dim=32, in_channels=16, n_heads=2, n_kv_heads=2,
                      axes_dims=[32, 48, 48], n_layers=2, n_refiner_layers=1,
                      multiple_of=32, ffn_dim_multiplier=2., qk_norm=True, rope_theta=256.,
                      z_image_modulation=True, time_scale=1000., pad_tokens_multiple=32,
                      operations=comfy.ops.disable_weight_init, dtype=torch.float32, device='cpu')
        ref = NextDiT(**config)
        with torch.no_grad():
            for name, p in ref.named_parameters():
                p.normal_(std=.065)
                if 'norm' in name or name == 'cap_embedder.0.weight':
                    p.add_(1)
            weights = {k: mx.array(v.numpy()) for k, v in ref.state_dict().items()}
            native = Transformer(weights, heads=2, layers=2, refiners=1)
            for caption_length, height, width, sigma in [(9, 6, 10, .75), (32, 8, 16, .19)]:
                with self.subTest(caption_length=caption_length):
                    x = torch.randn((1, 16, height, width))
                    context = torch.randn((1, caption_length, 32))
                    expected = ref(x, torch.tensor([sigma]), context, caption_length)
                    actual = native.velocity(mx.array(x.numpy()), sigma, mx.array(context.numpy()))
                    np.testing.assert_allclose(np.array(actual), expected.numpy(), atol=1e-4, rtol=2e-5)

    def test_native_lora_targets_and_validation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import mlx.core as mx
        import numpy as np
        from ..zimage_nodes import append_lora, identity, load_weights

        with TemporaryDirectory() as directory:
            root = Path(directory)
            base = str(root / 'base.safetensors')
            adapter = str(root / 'adapter.safetensors')
            key = 'layers.0.attention.out.weight'
            mx.save_safetensors(base, {key: mx.zeros((4, 4))})
            original = {'path': base, 'identity': identity(base), 'loras': ()}
            name = 'transformer.layers.0.attention.to_out.0'
            state = {name + '.lora_A.weight': mx.ones((2, 4)), name + '.lora_B.weight': mx.ones((4, 2)),
                     name + '.alpha': mx.array(1.)}
            mx.save_safetensors(adapter, state)
            patched = append_lora(original, adapter, 0.5)
            np.testing.assert_array_equal(np.array(load_weights(patched)[key]), np.full((4, 4), .5))
            np.testing.assert_array_equal(np.array(load_weights(original)[key]), np.zeros((4, 4)))
            for extra in [{'unrelated.weight': mx.ones(1)}, {name + '.lora_A.weight': mx.ones((2, 5))}]:
                mx.save_safetensors(adapter, {**state, **extra})
                with self.assertRaises(ValueError):
                    load_weights(append_lora(original, adapter, 1.))
