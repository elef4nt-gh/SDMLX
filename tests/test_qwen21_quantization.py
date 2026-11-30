"""Tiny CPU-reference format/Linear/loader gates; no full model allocations."""
import copy
import json
import sys
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten
import numpy as np
import torch
from safetensors.torch import save_file

from ..qwen21_native import checkpoints as cp, runtime
from ..qwen21_native.quantized_linear import SourceQuantizedLinear, fp8_lut
from ..qwen21_native.turbo import UnmergedLinear
from ..qwen21_native.native.model.qwen21_transformer.qwen21_transformer import Qwen21Transformer
from ..qwen21_native.native.weights.qwen21_weight_mapping import Qwen21WeightMapping


def regular_h(size):
    h4 = torch.tensor([[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]], dtype=torch.float32)
    h = h4
    while len(h) < size:
        h = torch.kron(h, h4)
    return h / size**.5


def reference(q, scale, fmt, group=16, rotate=False):
    if fmt != "int8_tensorwise":
        dtype = torch.float8_e4m3fn if fmt == "float8_e4m3fn" else torch.float8_e5m2
        return q.view(dtype).bfloat16() * scale.bfloat16()
    value = q.float() * scale
    if rotate:
        value = (value.reshape(q.shape[0], -1, group) @ regular_h(group).T).reshape(q.shape)
    return value.bfloat16()


def as_float(x):
    return np.array(x.astype(mx.float32)) if isinstance(x, mx.array) else x.float().numpy()


class QuantizedTests(unittest.TestCase):
    def tearDown(self):
        runtime.release_memory()

    def test_fp8_all_byte_patterns(self):
        for fmt, dtype in (("float8_e4m3fn", torch.float8_e4m3fn), ("float8_e5m2", torch.float8_e5m2)):
            reference_values = torch.arange(256, dtype=torch.uint8).view(dtype).float().numpy()
            np.testing.assert_array_equal(as_float(fp8_lut(fmt)), reference_values)

    def assert_convrot_weights(self, actual, expected, q, scale):
        # The validated Apple CPU kernels match bit for bit, including zero-sum rows.
        if sys.platform == "darwin":
            np.testing.assert_array_equal(actual, expected)
            return

        width = q.shape[1]
        basis = regular_h(width).numpy().astype(np.float64)
        exact = (q.numpy().astype(np.float64) @ basis.T) * scale.numpy()
        cancelled = exact == 0
        np.testing.assert_array_equal(actual[~cancelled], expected[~cancelled])

        # Only for exact cancellation, bound each backend against mathematical zero.
        # One FP32 row-scale multiply and a width-term FP32 reduction. The basis
        # multiply is exact (signed powers of two). Include the final BF16 rounding.
        u = np.finfo(np.float32).eps / 2
        gamma = (width + 1) * u / (1 - (width + 1) * u)
        row_norm = np.abs(q.numpy().astype(np.float64)).sum(axis=1, keepdims=True)
        row_bound = gamma * row_norm * np.abs(scale.numpy()) / width**0.5 * (1 + 2**-8)
        bound = np.broadcast_to(row_bound, exact.shape)[cancelled]
        for values in (actual, expected):
            np.testing.assert_array_less(np.abs(values[cancelled]), bound)

    def test_reference_weights_outputs_and_unmerged_lora(self):
        generator = torch.Generator().manual_seed(72)
        for fmt, rotate in (("float8_e4m3fn", False), ("float8_e5m2", False),
                            ("int8_tensorwise", False), ("int8_tensorwise", True)):
            q = torch.randint(-127,128,(7,256), generator=generator, dtype=torch.int8)
            if fmt != "int8_tensorwise":
                q = (q.float()/8).to(torch.float8_e4m3fn if fmt == "float8_e4m3fn" else torch.float8_e5m2).view(torch.uint8)
            scale = torch.rand((7,1), generator=generator)/32 + .0007
            plan = {"format":fmt, "convrot":rotate, "convrot_groupsize":256}
            layer = SourceQuantizedLinear(mx.array(q.numpy()), mx.array(scale.numpy()), plan)
            weight = reference(q, scale, fmt, 256, rotate)
            actual = as_float(layer.compute_weight())
            if rotate:
                self.assert_convrot_weights(actual, as_float(weight), q, scale)
            else:
                np.testing.assert_array_equal(actual, as_float(weight))
            x = mx.array(torch.randn((1,3,256), generator=generator).numpy()).astype(mx.bfloat16)
            dense = nn.Linear(256,7,bias=False)
            dense.weight = mx.array(weight.view(torch.uint16).numpy()).view(mx.bfloat16)
            np.testing.assert_array_equal(as_float(layer(x)), as_float(dense(x)))
            a = mx.ones((2,256),dtype=mx.bfloat16)/32
            b = mx.ones((7,2),dtype=mx.bfloat16)/32
            wrapper = UnmergedLinear(layer,a,b,.75)
            np.testing.assert_array_equal(as_float(wrapper(x)), as_float(UnmergedLinear(dense,a,b,.75)(x)))
            wrapper.enabled = False
            np.testing.assert_array_equal(as_float(wrapper(x)), as_float(dense(x)))
            self.assertEqual(layer.weight.nbytes, 7*256)
            self.assertEqual(set(layer.parameters()), {"weight","weight_scale"})

    def fixture(self, root, fmt="int8_tensorwise", fused=True, prefix="", mutate=None):
        model = Qwen21Transformer(in_channels=4,out_channels=4,num_layers=1,
            num_attention_heads=2,attention_head_dim=8,context_in_dim=16,axes_dims_rope=(2,2,4))
        params = dict(tree_flatten(model.parameters()))
        mapping = [m for m in Qwen21WeightMapping.get_transformer_mapping() if m.to_pattern in params]
        shapes = {m.from_pattern[0]: tuple(params[m.to_pattern].shape) for m in mapping}
        weights = {k: torch.ones(shape,dtype=torch.bfloat16)/32 for k,shape in shapes.items()}
        if fused:
            key = "transformer_blocks.0.img_mlp.gate_layer.weight"
            weights[key.replace("gate_layer","gate_up")] = torch.cat((weights.pop(key),weights.pop(key.replace("gate_layer","proj"))))
        reference_weights = {}
        for key, value in list(weights.items()):
            if value.ndim != 2:
                reference_weights[key] = value
                continue
            stem = key.removesuffix(".weight")
            q = (torch.arange(value.numel()).reshape(value.shape)%101-50).to(torch.int8)
            if fmt != "int8_tensorwise":
                q = (q.float()/16).to(torch.float8_e4m3fn if fmt == "float8_e4m3fn" else torch.float8_e5m2)
            scale = (torch.arange(value.shape[0],dtype=torch.float32)+1).reshape(-1,1)/1024
            config = {"format":fmt}
            if fmt == "int8_tensorwise":
                config.update(convrot=True,convrot_groupsize=4)
            weights[key] = q
            weights[stem+".weight_scale"] = scale
            weights[stem+".comfy_quant"] = torch.tensor(list(json.dumps(config).encode()),dtype=torch.uint8)
            reference_weights[key] = reference(q,scale,fmt,4,fmt=="int8_tensorwise")
        weights = {prefix+k:v for k,v in weights.items()}
        if mutate:
            mutate(weights)
        path = Path(root)/"arbitrary-name.safetensors"
        save_file(weights,str(path))
        return model, shapes, mapping, path, reference_weights

    def test_loader_fused_rows_scale_split_all_prefixes_and_precisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            for fmt in ("int8_tensorwise","float8_e4m3fn","float8_e5m2"):
                for prefix in cp.PREFIXES:
                    model,shapes,mapping,path,expected = self.fixture(tmp,fmt,prefix=prefix)
                    with mock.patch.object(cp,"transformer_shapes",return_value=shapes), \
                            mock.patch.object(Qwen21WeightMapping,"get_transformer_mapping",return_value=mapping):
                        descriptor = cp.inspect_checkpoint(path)
                        runtime.load_component(tmp,"transformer",model,transformer_checkpoint=descriptor)
                    actual = dict(model.named_modules())
                    for m in mapping:
                        key = m.from_pattern[0]
                        want = expected.get(key)
                        if want is None:
                            fused = expected[key.replace("gate_layer","gate_up").replace(".proj.",".gate_up.")]
                            want = fused[:len(fused)//2] if "gate_layer" in key else fused[len(fused)//2:]
                        module = actual[m.to_pattern.removesuffix(".weight")]
                        got = module.compute_weight() if isinstance(module,SourceQuantizedLinear) else module.weight
                        np.testing.assert_array_equal(as_float(got),as_float(want))
                    saved = copy.deepcopy(descriptor)
                    saved["quantization"][next(iter(saved["quantization"]))]["format"] = "changed"
                    with self.assertRaisesRegex(ValueError,"changed"):
                        with mock.patch.object(cp,"transformer_shapes",return_value=shapes):
                            cp.verify_checkpoint(saved)

    def test_reject_malformed_or_unsupported_sidecars_before_load(self):
        stem = "img_in"
        def descriptor(value):
            return torch.tensor(list(json.dumps(value).encode()),dtype=torch.uint8)
        mutations = [
            lambda w: w.pop(stem+".weight_scale"),
            lambda w: w.pop(stem+".comfy_quant"),
            lambda w: w.update({stem+".weight_scale":torch.tensor(float("nan"))}),
            lambda w: w.update({stem+".weight_scale":torch.zeros(())}),
            lambda w: w.update({stem+".weight_scale":torch.ones(3)}),
            lambda w: w.update({stem+".comfy_quant":descriptor({"format":"nvfp4"})}),
            lambda w: w.update({stem+".comfy_quant":descriptor({"format":"int8_tensorwise","convrot":True,"convrot_groupsize":8})}),
            lambda w: w.update({stem+".comfy_quant":descriptor({"format":"int8_tensorwise","params":{"unknown":1}})}),
            lambda w: w.update({stem+".pre_quant_scale":torch.ones(4)}),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for mutation in mutations:
                _,shapes,_,path,_ = self.fixture(tmp,mutate=mutation)
                with mock.patch.object(cp,"transformer_shapes",return_value=shapes), self.assertRaises(ValueError):
                    cp.inspect_checkpoint(path)

    def test_dense_descriptor_and_loader_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            model,shapes,mapping,path,dense = self.fixture(tmp, fused=False)
            save_file(dense,str(path))
            with mock.patch.object(cp,"transformer_shapes",return_value=shapes), \
                    mock.patch.object(Qwen21WeightMapping,"get_transformer_mapping",return_value=mapping):
                descriptor = cp.inspect_checkpoint(path)
                self.assertEqual(set(descriptor), {"path","file_identity","header_sha256",
                                                   "tensor_count","native_targets","dtypes"})
                runtime.load_component(tmp,"transformer",model,transformer_checkpoint=descriptor)
            params = dict(tree_flatten(model.parameters()))
            for m in mapping:
                np.testing.assert_array_equal(as_float(params[m.to_pattern]),as_float(dense[m.from_pattern[0]]))

    def test_plain_fp8_mixed_and_all_tensors_with_fused_mlp(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                for all_fp8 in (False, True):
                    for prefix in cp.PREFIXES:
                        model, shapes, mapping, path, dense = self.fixture(tmp, fused=False)
                        source = {k: (v.to(dtype) if all_fp8 or v.ndim == 2 else v)
                                  for k, v in dense.items()}
                        expected = {k:v.bfloat16() for k,v in source.items()}
                        gate = "transformer_blocks.0.img_mlp.gate_layer.weight"
                        up = gate.replace("gate_layer", "proj")
                        source[gate.replace("gate_layer", "gate_up")] = torch.cat((source.pop(gate), source.pop(up)))
                        save_file({prefix+k:v for k,v in source.items()},str(path))
                        with mock.patch.object(cp,"transformer_shapes",return_value=shapes), \
                                mock.patch.object(Qwen21WeightMapping,"get_transformer_mapping",return_value=mapping):
                            descriptor = cp.inspect_checkpoint(path)
                            self.assertTrue(all(p.get("plain_fp8") for p in descriptor["quantization"].values()))
                            runtime.load_component(tmp,"transformer",model,transformer_checkpoint=descriptor)
                        modules = dict(model.named_modules())
                        for m in mapping:
                            layer = modules[m.to_pattern.removesuffix(".weight")]
                            got = layer.compute_weight() if isinstance(layer,SourceQuantizedLinear) else layer.weight
                            self.assertEqual(got.dtype,mx.bfloat16)
                            np.testing.assert_array_equal(as_float(got),as_float(expected[m.from_pattern[0]]))
                            if isinstance(layer,SourceQuantizedLinear):
                                self.assertEqual(layer.weight.nbytes,layer.weight.size)
                        # Actual native forward compared with the same cast weights.
                        baseline = Qwen21Transformer(in_channels=4,out_channels=4,num_layers=1,
                            num_attention_heads=2,attention_head_dim=8,context_in_dim=16,axes_dims_rope=(2,2,4))
                        save_file(expected,str(path))
                        with mock.patch.object(cp,"transformer_shapes",return_value=shapes), \
                                mock.patch.object(Qwen21WeightMapping,"get_transformer_mapping",return_value=mapping):
                            runtime.load_component(tmp,"transformer",baseline,transformer_checkpoint=cp.inspect_checkpoint(path))
                        x=mx.ones((1,4,4),dtype=mx.bfloat16)*.1
                        text=mx.ones((1,3,16),dtype=mx.bfloat16)*.2
                        config=SimpleNamespace(width=32,height=32,scheduler=SimpleNamespace(sigmas=[.5]))
                        np.testing.assert_array_equal(as_float(model(0,config,x,text)),as_float(baseline(0,config,x,text)))

    def test_plain_fp8_does_not_hide_missing_scaled_descriptor(self):
        with tempfile.TemporaryDirectory() as tmp:
            for suffix in (".weight_scale", ".input_scale", ".scale_weight", ".scale_input"):
                _, shapes, _, path, dense = self.fixture(tmp,fused=False)
                weights={k:v.to(torch.float8_e4m3fn) for k,v in dense.items()}
                weights["img_in"+suffix]=torch.ones(())
                save_file(weights,str(path))
                with mock.patch.object(cp,"transformer_shapes",return_value=shapes), self.assertRaisesRegex(ValueError,"Unannotated scaled"):
                    cp.inspect_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
