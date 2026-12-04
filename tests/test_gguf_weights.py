"""Small diffusion GGUFs, including mixed quantization and fused Klein QKV."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gguf
import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .. import flux2_nodes as klein, nodes
from ..flux_native import gguf_weights as weights


def finish(writer):
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


class DiffusionGGUFTests(unittest.TestCase):
    def test_packed_codes_against_reference_decoder(self):
        random = np.random.default_rng(108)
        for kind, bits in weights.AFFINE_BITS.items():
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                qtype = gguf.GGMLQuantizationType[kind]
                size, stride = gguf.GGML_QUANT_SIZES[qtype]
                blocks = random.integers(0, 256, (8 * 512 // size, stride), dtype=np.uint8)
                # Independent finite, nonuniform multipliers/minima across blocks.
                for offset in ([0, 2] if kind in {"Q4_K", "Q5_K", "Q4_1"} else [0]):
                    blocks[:, offset:offset+2] = random.uniform(-1, 1, (len(blocks), 1)).astype('<f2').view('u1')
                raw = blocks.reshape(8, -1)
                path = Path(directory) / 'weights.gguf'
                writer = gguf.GGUFWriter(path, 'flux')
                writer.add_tensor('matrix', raw, raw_dtype=qtype)
                finish(writer)
                reader = weights.open_reader(path)
                tensor = reader.tensors[0]
                shape = weights.logical_shape(reader, tensor)
                self.assertEqual(shape, (8, 512))
                packed, scales, offsets = weights.affine_weight(tensor, shape, mx.float32, slice(1, 7))
                reconstructed = mx.dequantize(packed, scales, offsets, group_size=32, bits=bits)
                reference = gguf.quants.dequantize(raw[1:7], qtype)
                np.testing.assert_array_equal(np.array(reconstructed), reference)
                self.assertLess(packed.nbytes + scales.nbytes + offsets.nbytes, reference.size * 2)

    def test_flux_guidance_survives_packing_and_transposition(self):
        from ..flux_native.native_flux_core import FluxNativeTransformer

        value = mx.ones((4, 256))
        layers = {"time_in.in_layer.weight": mx.zeros_like(value), "time_in.out_layer.weight": mx.eye(4),
                  "guidance_in.in_layer.weight": value, "guidance_in.out_layer.weight": mx.eye(4)}
        zero = mx.zeros((1, 4))
        def embed(model):
            return np.array(model.time_text_embed(mx.ones((1,)), zero, mx.array([3.5]), pooled_embed=zero))
        reference = embed(FluxNativeTransformer(dict(layers), precision=mx.float32))
        self.assertGreater(np.abs(reference).max(), 0)
        model = FluxNativeTransformer(dict(layers), precision=mx.float32)
        name = "guidance_in.in_layer.weight"
        original = model.w.pop(name)
        model.wt[name] = original.T
        np.testing.assert_array_equal(embed(model), reference)
        del model.wt[name]
        model.gguf_q8[name] = (*mx.quantize(original, group_size=32, bits=8), original.shape)
        np.testing.assert_allclose(embed(model), reference, atol=1e-4, rtol=1e-5)

    def test_universal_lists_and_resolves_custom_roots(self):
        import folder_paths

        with tempfile.TemporaryDirectory() as directory:
            roots = {kind: Path(directory) / kind for kind in ('diffusion_models', 'checkpoints')}
            for root in roots.values():
                (root / 'nested').mkdir(parents=True)
                (root / 'nested' / 'chosen.GGUF').touch()
            with (patch.object(folder_paths, 'get_folder_paths', side_effect=lambda key: [str(roots[key])]),
                  patch.object(folder_paths, 'get_filename_list', return_value=[]),
                  patch.object(folder_paths, 'get_full_path', return_value=None),
                  patch.object(nodes, 'sdmlx_package_options', return_value=[])):
                options, mapping = nodes.sdmlx_checkpoint_display_options()
                for kind, prefix in [('checkpoints', ''), ('diffusion_models', 'diffusion_models/')]:
                    name = prefix + 'nested/chosen.GGUF'
                    self.assertIn(name, options)
                    self.assertEqual(Path(nodes.sdmlx_resolve_checkpoint_path(mapping[name])),
                                     (roots[kind] / 'nested/chosen.GGUF').resolve())

    def test_klein_loads_mixed_weights_through_runtime_entry_point(self):
        from sdmlx_qwen_native.models.flux2.model.flux2_transformer.transformer import Flux2Transformer

        random = np.random.default_rng(23)
        model = Flux2Transformer(num_layers=1, num_single_layers=1, num_attention_heads=1, joint_attention_dim=256)
        config = SimpleNamespace(transformer_overrides=dict(num_layers=1, num_single_layers=1,
                                                            num_attention_heads=1, joint_attention_dim=256))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.gguf'
            writer = gguf.GGUFWriter(path, 'flux2')
            sources = {}
            params = klein._flux2_packed_params(config)
            for p in params:
                if p.source in sources:
                    continue
                shape = (3*p.expected_shape[0], p.expected_shape[1]) if p.source_slice else p.expected_shape
                value = random.uniform(-0.02, 0.02, shape).astype(np.float32)
                if len(shape) == 2:
                    kind = gguf.GGMLQuantizationType.Q4_0
                    raw = gguf.quants.quantize(value, kind)
                    writer.add_tensor(p.source, raw, raw_dtype=kind)
                    value = gguf.quants.dequantize(raw, kind)
                else:
                    writer.add_tensor(p.source, value)
                sources[p.source] = value
            finish(writer)
            self.assertTrue(klein._load_flux2_packed_transformer_into_model(path, config, model))
            reference_model = Flux2Transformer(num_layers=1, num_single_layers=1, num_attention_heads=1, joint_attention_dim=256)
            flat = []
            for p in params:
                module = klein._flux2_resolve_module(model, p.target.removesuffix('.weight'))
                expected = sources[p.source]
                if p.source_slice:
                    start, length = p.source_slice
                    expected = expected[start:start+length]
                if p.target == 'norm_out.linear.weight':
                    expected = np.concatenate(np.split(expected, 2)[::-1])
                dtype = mx.float32 if len(expected.shape) == 2 else mx.bfloat16
                flat.append((p.target, mx.array(expected, dtype=dtype)))
                if len(expected.shape) == 2:
                    self.assertIsInstance(module, nn.QuantizedLinear)
                    x = mx.array(random.normal(size=(1, expected.shape[1])).astype(np.float32))
                    np.testing.assert_allclose(np.array(module(x)), np.array(x) @ expected.T, atol=1e-5)
                else:
                    np.testing.assert_array_equal(np.array(module.weight.astype(mx.float32)),
                                                  np.array(mx.array(expected, dtype=mx.bfloat16).astype(mx.float32)))

            reference_model.load_weights(flat, strict=True)
            image = mx.array(random.normal(size=(1, 4, 128)).astype(np.float32))
            text = mx.array(random.normal(size=(1, 3, 256)).astype(np.float32))
            args = (image, text, 0.5, mx.zeros((4, 4)), mx.zeros((3, 4)))
            with klein._flux2_sampling_acceleration_env({}, profile="edit"):
                full = reference_model(*args).astype(mx.float32)
                packed = model(*args).astype(mx.float32)
                np.testing.assert_allclose(np.array(packed), np.array(full), rtol=0.005, atol=0.0005)
