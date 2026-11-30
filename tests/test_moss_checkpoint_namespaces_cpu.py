"""MOSS checkpoint namespace contracts without Suite/MLX or model allocation.

Run directly with the embedded Python. Production geometry is checked using
header dictionaries; physical Safetensors fixtures use an explicit tiny config.
"""
import ast
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np


SUITE = Path(os.environ.get('SDMLX_TEST_SUITE', Path(__file__).resolve().parents[1]))
PACKAGE = '_moss_checkpoint_namespaces_cpu'
PREFIXES = ('', 'diffusion_model.', 'model.diffusion_model.')


def source_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {name: module}):
        spec.loader.exec_module(module)
    return module


contract = source_module(PACKAGE + '.moss_native.contract', SUITE / 'moss_native/contract.py')
package_files = source_module(PACKAGE + '.package_files', SUITE / 'package_files.py')
package = types.ModuleType(PACKAGE)
package.__path__ = [str(SUITE)]
native = types.ModuleType(PACKAGE + '.moss_native')
native.__path__ = [str(SUITE / 'moss_native')]
with mock.patch.dict(sys.modules, {
    PACKAGE: package, PACKAGE + '.moss_native': native,
    PACKAGE + '.moss_native.contract': contract,
    PACKAGE + '.package_files': package_files,
}):
    assets = source_module(PACKAGE + '.moss_assets', SUITE / 'moss_assets.py')

# Execute the unchanged key mapping with CPU arrays, not the MLX model module.
model_path = SUITE / 'moss_native/model.py'
tree = ast.parse(model_path.read_text())
tree.body = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name == 'normalize_weights']
namespace = {'mx': types.SimpleNamespace(split=np.split)}
exec(compile(tree, str(model_path), 'exec'), namespace)
normalize_weights = namespace['normalize_weights']

TINY = contract.Config(dim=16, ffn_dim=24, num_heads=1, num_layers=1,
                       text_dim=8, freq_dim=8, latent_channels=4)


def tensors(prefix='', fused=True, rope=False, dtype='BF16', config=None):
    shapes = contract.shapes(config or contract.Config(), fused)
    return {prefix + key: {'shape': shape, 'dtype': dtype}
            for key, shape in shapes.items() if rope or key != 'rope.bands'}


def safetensors_fixture(path, values):
    """Write a genuinely valid, small file; never create a large sparse payload."""
    widths = {'BF16': 2, 'F32': 4, 'F16': 2, 'F8_E4M3': 1, 'U8': 1}
    offset = 0
    header = {}
    for key, value in values.items():
        size = math.prod(value['shape']) * widths[value['dtype']]
        header[key] = {**value, 'data_offsets': [offset, offset + size]}
        offset += size
    if offset > 1024 * 1024:
        raise AssertionError('Fixture must stay below 1 MiB')
    encoded = json.dumps(header, separators=(',', ':')).encode()
    encoded += b' ' * (-len(encoded) % 8)
    path.write_bytes(struct.pack('<Q', len(encoded)) + encoded + bytes(offset))


def tiny_handle(path):
    # The product function still reads and validates the real file, describes its
    # identity and forwards admission. Only the test's declared geometry differs.
    with mock.patch.object(assets, 'admit_transformer',
                           side_effect=lambda h: contract.admit_transformer(h, TINY)):
        return assets.model_handle(path)


class TransformerNamespaces(unittest.TestCase):
    def test_production_geometry_all_namespaces_layouts_precisions_and_rope(self):
        for prefix, fused, rope, dtype in itertools.product(
                PREFIXES, (False, True), (False, True), ('F16', 'BF16', 'F32')):
            with self.subTest(prefix=prefix, fused=fused, rope=rope, dtype=dtype):
                values = tensors(prefix, fused, rope, dtype)
                report = contract.admit_transformer(values)
                self.assertEqual(report, {'prefix': prefix, 'fused_qkv': fused,
                                          'tensors': len(values)})

    def test_file_detection_and_model_handle_use_same_namespace(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint.safetensors'
            for prefix, fused, rope, dtype in itertools.product(
                    PREFIXES, (False, True), (False, True), ('F16', 'BF16', 'F32')):
                with self.subTest(prefix=prefix, fused=fused, rope=rope, dtype=dtype):
                    values = tensors(prefix, fused, rope, dtype, TINY)
                    safetensors_fixture(path, values)
                    self.assertTrue(assets.looks_like_checkpoint(path))
                    handle = tiny_handle(path)
                    self.assertEqual(handle['admission']['prefix'], prefix)
                    self.assertEqual(handle['admission']['fused_qkv'], fused)
                    self.assertEqual(handle['admission']['tensors'], len(values))
                    self.assertEqual(handle['path'], str(path.resolve()))
                    self.assertEqual(handle['identity'], assets.component_identity(path))
                    self.assertEqual(handle['model_family'], contract.FAMILY)

    def test_model_handle_prefix_normalizes_existing_weight_mapping(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint.safetensors'
            for prefix, fused in itertools.product(PREFIXES, (False, True)):
                with self.subTest(prefix=prefix, fused=fused):
                    values = tensors(prefix, fused, True, 'F32', TINY)
                    safetensors_fixture(path, values)
                    report = tiny_handle(path)['admission']
                    weights = {key: np.arange(math.prod(v['shape']), dtype=np.float32)
                               .reshape(v['shape']) + index
                               for index, (key, v) in enumerate(values.items())}
                    actual = normalize_weights(weights, report)
                    expected_keys = contract.shapes(TINY, False).keys() - {'rope.bands'}
                    self.assertEqual(actual.keys(), expected_keys)
                    for key, value in weights.items():
                        bare = key[len(prefix):]
                        if bare == 'rope.bands':
                            self.assertNotIn(bare, actual)
                        elif bare.endswith('.proj.qkv.weight'):
                            rows = value.shape[0] // 3
                            for index, part in enumerate(('q', 'k', 'v')):
                                np.testing.assert_array_equal(
                                    actual[bare.replace('qkv.weight', part + '.weight')],
                                    value[index * rows:(index + 1) * rows])
                        else:
                            np.testing.assert_array_equal(actual[bare], value)

    def test_missing_extra_and_wrong_shape_still_fail_exact_admission(self):
        for prefix in PREFIXES:
            for mutation in ('missing', 'extra', 'shape'):
                with self.subTest(prefix=prefix, mutation=mutation):
                    values = tensors(prefix)
                    key = prefix + 'layers.0.norm1.weight'
                    if mutation == 'missing':
                        del values[key]
                    elif mutation == 'extra':
                        values[prefix + 'unexpected.weight'] = {'shape': [1], 'dtype': 'BF16'}
                    else:
                        values[key] = {**values[key], 'shape': [1]}
                    with self.assertRaises(ValueError):
                        contract.admit_transformer(values)

    def test_mixed_prefix_and_duplicate_semantic_key_are_rejected(self):
        for prefix, other in itertools.permutations(PREFIXES, 2):
            for duplicate in (False, True):
                with self.subTest(prefix=prefix, other=other, duplicate=duplicate):
                    values = tensors(prefix)
                    key = 'layers.0.norm1.weight'
                    values[other + key] = values[prefix + key]
                    if not duplicate:
                        del values[prefix + key]
                    with self.assertRaisesRegex(ValueError, 'MOSS tensor coverage'):
                        contract.admit_transformer(values)

    def test_packed_dtypes_require_a_supported_import(self):
        for prefix, dtype in itertools.product(PREFIXES, ('U8', 'F8_E4M3')):
            with self.subTest(prefix=prefix, dtype=dtype):
                with self.assertRaisesRegex(ValueError, 'Unsupported MOSS tensor'):
                    contract.admit_transformer(tensors(prefix, dtype=dtype))

    def test_unknown_prefix_is_not_inferred(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint.safetensors'
            for prefix in ('model.', 'transformer.', 'model.model.diffusion_model.'):
                with self.subTest(prefix=prefix):
                    values = tensors(prefix, config=TINY)
                    safetensors_fixture(path, values)
                    self.assertFalse(assets.looks_like_checkpoint(path))
                    with self.assertRaises(ValueError):
                        contract.admit_transformer(values, TINY)

    def test_mixed_marker_namespaces_keep_moss_route_but_fail_admission(self):
        values = {
            'video_embedder.weight': {'shape': [1], 'dtype': 'BF16'},
            'diffusion_model.shared_block_modulation.weight': {'shape': [1], 'dtype': 'BF16'},
            'model.diffusion_model.text_embedder.proj.weight': {'shape': [1], 'dtype': 'BF16'},
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'mixed.safetensors'
            safetensors_fixture(path, values)
            self.assertTrue(assets.looks_like_checkpoint(path))
            with self.assertRaisesRegex(ValueError, 'MOSS tensor coverage'):
                tiny_handle(path)

    def test_damaged_or_unsupported_moss_stays_on_family_specific_admission(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint.safetensors'
            for prefix, damage in itertools.product(PREFIXES, ('missing', 'shape', 'extra', 'U8', 'F8_E4M3')):
                with self.subTest(prefix=prefix, damage=damage):
                    values = tensors(prefix, config=TINY)
                    key = prefix + 'layers.0.norm1.weight'
                    if damage == 'missing':
                        del values[key]
                    elif damage == 'shape':
                        values[key] = {**values[key], 'shape': [1]}
                    elif damage == 'extra':
                        values[prefix + 'unexpected.weight'] = {'shape': [1], 'dtype': 'BF16'}
                    else:
                        values[key] = {**values[key], 'dtype': damage}
                    safetensors_fixture(path, values)
                    self.assertTrue(assets.looks_like_checkpoint(path))
                    with self.assertRaisesRegex(ValueError, 'MOSS'):
                        tiny_handle(path)

    def test_non_moss_and_broken_safetensors_are_not_claimed(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'other.safetensors'
            safetensors_fixture(path, {'other.weight': {'shape': [1], 'dtype': 'BF16'}})
            self.assertFalse(assets.looks_like_checkpoint(path))
            for invalid in (b'', b'not safetensors', struct.pack('<Q', 100) + b'{}'):
                path.write_bytes(invalid)
                self.assertFalse(assets.looks_like_checkpoint(path))
            self.assertFalse(assets.looks_like_checkpoint(Path(temp) / 'missing'))


if __name__ == '__main__':
    unittest.main()
