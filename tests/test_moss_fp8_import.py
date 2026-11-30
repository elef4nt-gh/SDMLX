"""CPU parity for dense and quantized MOSS package imports."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import mlx.core as mx
import numpy as np
import torch
from comfy_kitchen.backends.eager.quantization import dequantize_per_tensor_fp8
from safetensors.torch import load_file, save_file

from .. import moss_assets as assets, shared_component_reference as refs
from ..moss_native import fp8_import, lora
from ..moss_native.contract import Config, admit_transformer, identity, shapes
from ..moss_native.model import load_transformer

CONFIG = Config(dim=16, ffn_dim=32, num_heads=2, num_layers=42, text_dim=8,
                freq_dim=8, latent_channels=4)
PREFIX = "model.diffusion_model."
QKV = PREFIX + "layers.0.proj.qkv"
SCALE = 0.1234567


def descriptor(**fields):
    return torch.tensor(list(json.dumps(fields).encode()), dtype=torch.uint8)


def fixture():
    data = {}
    dense = {}
    geometry = shapes(CONFIG, fused=True)
    del geometry["rope.bands"]  # Comfy derives this buffer.
    for name, shape in geometry.items():
        key = PREFIX + name
        if name.startswith("layers.") and ".proj." in name:
            indices = torch.arange(np.prod(shape), dtype=torch.int64).reshape(shape) % 256
            indices[indices % 128 == 127] = 0
            weight = indices.to(torch.uint8).view(torch.float8_e4m3fn)
            scale = torch.tensor(SCALE, dtype=torch.float32)
            data[key] = weight
            data[key.removesuffix(".weight") + ".comfy_quant"] = descriptor(format="float8_e4m3fn")
            data[key + "_scale"] = scale
            dense[key] = dequantize_per_tensor_fp8(weight, scale, torch.bfloat16)
        else:
            data[key] = dense[key] = torch.arange(np.prod(shape)).reshape(shape).to(torch.bfloat16)
    for layer in range(CONFIG.num_layers):
        data[PREFIX + f"layers.{layer}.comfy_attention.config"] = descriptor(attention="comfy_kitchen_int8")
    return data, dense


class TestMossFp8Package(TestCase):
    def setUp(self):
        mx.set_default_device(mx.cpu)
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / "community.safetensors"
        self.config = CONFIG
        self.data, self.dense = fixture()
        save_file(self.data, self.source)
        clip = self.root / "encoder"
        vae = self.root / "vae"
        clip.touch()
        vae.touch()
        for patch in (
            mock.patch.object(assets, "clip_handle", return_value={"path": clip, "tokenizer": assets.TOKENIZER}),
            mock.patch.object(assets, "vae_handle", return_value={"path": vae}),
            mock.patch.object(refs, "roots", return_value=[self.root]),
            mock.patch.object(assets, "admit_transformer", side_effect=lambda h: admit_transformer(h, self.config)),
        ):
            self.enterContext(patch)
        convert = fp8_import.convert
        self.convert = self.enterContext(mock.patch.object(fp8_import, "convert",
                                            side_effect=lambda p, t: convert(p, t, self.config)))

    def load_twice_and_reopen(self, *, converted=True):
        from .. import nodes
        with mock.patch.object(nodes, "sdmlx_resolve_checkpoint_path", return_value=str(self.source)), \
             mock.patch.object(nodes, "cache_dir", return_value=self.root), \
             mock.patch.object(nodes, "set_memory_assist", return_value="auto"), \
             mock.patch.object(nodes, "mark_macos_package"):
            loader = nodes.SDMLX_LoaderUniversal()
            model = loader.load_ckpt("diffusion_models/community.safetensors")[0]
            self.assertEqual(loader.load_ckpt("diffusion_models/community.safetensors")[0], model)
        self.assertEqual(self.convert.call_count, int(converted))
        package = Path(model["model_path"])
        self.source.unlink()
        self.assertEqual(nodes.load_sdmlx_package(str(package))[0], model)
        return model, package

    def test_primelust_fp16_source_package_and_inference_precision(self):
        from mlx.utils import tree_flatten
        from ..moss_native import comfy_inputs, contract
        data = {}
        for name, shape in shapes(CONFIG, fused=True).items():
            values = torch.arange(np.prod(shape)).reshape(shape).float() / 37 - 1
            data[name] = values if name == "rope.bands" else values.half()
        save_file(data, self.source)
        original = self.source.read_bytes()
        model, _ = self.load_twice_and_reopen(converted=False)
        path = Path(model["path"])
        self.assertEqual(path.read_bytes(), original)

        expected = dict(data)
        del expected["rope.bands"]
        for name in data:
            if name.endswith(".proj.qkv.weight"):
                for part, tensor in zip(("q", "k", "v"), expected.pop(name).chunk(3)):
                    expected[name.replace("qkv.weight", part + ".weight")] = tensor
        for precision, dtype in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
            with self.subTest(precision=precision), \
                 mock.patch.object(contract, "admit_transformer", side_effect=lambda h: admit_transformer(h, CONFIG)), \
                 mock.patch("comfy.supported_models.MOSSImage", SimpleNamespace(
                     supported_inference_dtypes=[torch.bfloat16, torch.float32]), create=True), \
                 mock.patch("comfy.ldm.modules.attention.optimized_attention", SimpleNamespace(__name__="attention_sub_quad")), \
                 mock.patch("comfy.model_management.get_torch_device", return_value=torch.device("mps")), \
                 mock.patch("comfy.model_management.unet_dtype", return_value=dtype) as select:
                selected = comfy_inputs.model_precision(path)
                self.assertEqual(selected, precision)
                self.assertEqual(select.call_args.kwargs["weight_dtype"], torch.float16)
                actual = dict(tree_flatten(load_transformer(path, CONFIG, selected).parameters()))
                self.assertEqual(actual.keys(), expected.keys())
                for name, tensor in actual.items():
                    self.assertEqual(tensor.dtype, mx.bfloat16 if precision == "bf16" else mx.float32)
                    np.testing.assert_array_equal(np.asarray(tensor.astype(mx.float32)),
                                                  expected[name].to(dtype).float().numpy(), err_msg=name)

    def test_normal_loader_package_reuse_and_weight_math(self):
        model, package = self.load_twice_and_reopen()
        info = json.loads((package / "manifest.json").read_text())["source_conversion"]
        self.assertEqual(info["converted_matrices"], 168)
        self.assertEqual(info["comfy_kitchen_int8_attention_preferences"], 42)
        actual = load_file(model["path"])
        self.assertEqual(actual.keys(), self.dense.keys())
        for key in actual:
            self.assertTrue(torch.equal(actual[key].view(torch.int16), self.dense[key].view(torch.int16)), key)
        # This scale distinguishes native round-before-multiply from FP32-first.
        wrong = (self.data[QKV + ".weight"].float() * SCALE).bfloat16()
        self.assertFalse(torch.equal(wrong, self.dense[QKV + ".weight"]))
        transformer = load_transformer(model["path"], CONFIG)
        adapter = self.root / "adapter.safetensors"
        name = "diffusion_model.layers.0.proj.q"
        save_file({name + ".lora_down.weight": torch.ones((1, CONFIG.dim)),
                   name + ".lora_up.weight": torch.ones((CONFIG.dim, 1))}, adapter)
        lora.merge_comfy_adapters(transformer, [{"path": str(adapter), "identity": identity(adapter),
                                  "strength_model": .5}], temporary_dtype="float32")
        first = self.dense[QKV + ".weight"][:CONFIG.dim]
        np.testing.assert_array_equal(np.asarray(transformer.layers[0].proj["q"].weight.astype(mx.float32)),
                                      (first.float() + .5).bfloat16().float().numpy())

    def test_moody_central_table_and_bf16_scales(self):
        layers = {}
        for key in list(self.data):
            if key.endswith(".comfy_quant"):
                layers[key.removesuffix(".comfy_quant")] = {"format": "float8_e4m3fn"}
                del self.data[key]
            elif key.endswith(".weight_scale"):
                self.data[key] = self.data[key].bfloat16()
        meta = {"_quantization_metadata": json.dumps({"format": "fp8", "layers": layers})}
        save_file(self.data, self.source, metadata=meta)
        model, _ = self.load_twice_and_reopen()
        for key, value in load_file(model["path"]).items():
            self.assertTrue(torch.equal(value.view(torch.int16), self.dense[key].view(torch.int16)), key)

    def test_int8_convrot_two_descriptor_sources(self):
        self.check_convrot_namespaces("")

    def test_int8_convrot_wrapped_weights_relative_descriptors(self):
        self.check_convrot_namespaces(PREFIX)

    def check_convrot_namespaces(self, prefix):
        self.config = Config(dim=16, ffn_dim=512, num_heads=2, num_layers=2, text_dim=8,
                             freq_dim=8, latent_channels=4)
        data = {k: torch.zeros(v, dtype=torch.bfloat16) for k,v in shapes(self.config, fused=True).items()}
        stem = "layers.0.proj.ffn_down"
        key = stem + ".weight"
        codes = torch.zeros_like(data[key], dtype=torch.int8)
        codes[:, 0], codes[:, 256] = 15, -11
        data[key] = codes
        scale = torch.arange(1, 17, dtype=torch.float32)[:, None] / 11
        data[key + "_scale"] = scale
        fields = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
        into_stem = "layers.1.proj.ffn_down"
        into_key = into_stem + ".weight"
        into_fields = dict(fields, convrot_groupsize=64, orig_dtype="torch.bfloat16")
        # The impulse at column 64 belongs to a new group only on this layer.
        codes64 = torch.zeros_like(codes)
        codes64[:, 0], codes64[:, 64] = 7, -13
        data[into_key] = codes64
        data[into_key + "_scale"] = scale.clone()
        data = {prefix + name: value for name, value in data.items()}
        data[stem + ".comfy_quant"] = descriptor(**fields, per_row=True)
        data[into_stem + ".comfy_quant"] = descriptor(**into_fields, per_row=True)
        def metadata(groupsize):
            layer = dict(fields, convrot_groupsize=groupsize)
            return {"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": {
                stem: layer, into_stem: into_fields}})}
        save_file(data, self.source, metadata=metadata(64))
        with self.assertRaisesRegex(ValueError, "descriptor"):
            assets.prepare_checkpoint(self.source, self.root)
        save_file(data, self.source, metadata=metadata(256))
        self.convert.reset_mock()
        # Force several chunks with a partial final block and different row scales.
        with mock.patch.object(fp8_import, "_CHUNK_BYTES", 3 * 512 + 19):
            model, package = self.load_twice_and_reopen()
        result = load_file(model["path"])
        # First row of H4 tensor-powered four times for the two impulse groups.
        signs = torch.tensor([1., 1., 1., -1.])
        first = torch.kron(torch.kron(signs, signs), torch.kron(signs, signs)) / 16
        expected = torch.cat((15 * scale * first, -11 * scale * first), dim=1).bfloat16()
        self.assertTrue(torch.equal(result[prefix + key], expected))
        first64 = torch.kron(torch.kron(signs, signs), signs) / 8
        expected64 = torch.zeros_like(codes64, dtype=torch.float32)
        expected64[:, :64] = 7 * scale * first64
        expected64[:, 64:128] = -13 * scale * first64
        self.assertTrue(torch.equal(result[prefix + into_key], expected64.bfloat16()))
        self.assertEqual(json.loads((package/"manifest.json").read_text())["source_conversion"]["source_format"],
                         "comfy_int8_convrot")

    def test_convrot_group_validation_and_comfy_defaults(self):
        group = fp8_import._convrot_group
        base = {"format": "int8_tensorwise", "convrot": True}
        self.assertEqual(group(base, QKV, 512), 256)
        self.assertEqual(group(dict(base, params={"convrot_groupsize": 16}), QKV, 512), 16)
        for size in (0, -4, 1, 32, 1024, True, 64.0):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "group size"):
                group(dict(base, convrot_groupsize=size), QKV, 512)
        with self.assertRaisesRegex(ValueError, "group size"):
            group(dict(base, convrot_groupsize=64), QKV, 96)
        for fields in ({"per_row": False}, {"convrot": False}, {"unknown_operation": True}):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "descriptor"):
                group(dict(base, **fields), QKV, 512)

    def test_juggernaut_w6a8_universal_import(self):
        self.config = Config(dim=16, ffn_dim=512, num_heads=2, num_layers=2, text_dim=8,
                             freq_dim=8, latent_channels=4)
        data = {key: torch.zeros(shape, dtype=torch.bfloat16)
                for key, shape in shapes(self.config, fused=True).items()}
        stem = "layers.0.proj.ffn_down"
        key = stem + ".weight"
        rows, width = data[key].shape
        rng = torch.Generator().manual_seed(512)
        codes = torch.randint(0, 64, (rows, width), generator=rng)
        low = (codes[:, ::2] & 15) | ((codes[:, 1::2] & 15) << 4)
        high = sum((codes[:, lane::4] >> 4) << (2 * lane) for lane in range(4))
        data[key] = torch.cat([low, high], dim=1).to(torch.int8)
        data[stem + ".comfy_quant"] = descriptor(format="w6a8_int8", group_size=16)
        group_scales = (torch.arange(width // 16) % 5 + 0.5).repeat(rows, 1).to(torch.float8_e4m3fn)
        channel = torch.linspace(0.013, 0.24, rows)
        data[key + "_s_channel"] = channel
        data[key + "_s_rel"] = group_scales[:, :-1].contiguous()
        save_file(data, self.source)
        with self.assertRaisesRegex(ValueError, "W6A8 group or channel scales"):
            assets.prepare_checkpoint(self.source, self.root)
        self.convert.reset_mock()
        data[key + "_s_rel"] = group_scales
        save_file(data, self.source)
        with mock.patch.object(fp8_import, "_CHUNK_BYTES", 3 * width):
            model, package = self.load_twice_and_reopen()
        actual = load_file(model["path"])
        self.assertEqual(actual.keys(), shapes(self.config, fused=True).keys())
        grid = ((codes - 32) * group_scales.float().repeat_interleave(16, dim=1)).round().clamp(-127, 127)
        rotated = (grid * channel[:, None]).bfloat16()
        h4 = torch.ones(4, 4)
        h4[torch.arange(4), torch.arange(3, -1, -1)] = -1
        h16 = torch.kron(h4, h4)
        basis = (torch.kron(h16, h16) / 16).bfloat16()
        expected = (rotated.reshape(rows, -1, 256) @ basis.T).reshape(rows, width)
        self.assertTrue(torch.equal(actual[key], expected))
        info = json.loads((package / "manifest.json").read_text())["source_conversion"]
        self.assertEqual(info["source_format"], "comfy_w6a8_int8")
        self.assertEqual(info["converted_matrices"], 1)

    def test_invalid_import_cleans_staging(self):
        for key, replacement in (
            (QKV + ".weight_scale", None),
            (QKV + ".weight_scale", torch.ones(2)),
            (QKV + ".weight_scale", torch.tensor(float("nan"))),
            (QKV + ".comfy_quant", descriptor(format="float8_e4m3fn", convrot=True)),
            (PREFIX + "layers.0.comfy_attention.config", descriptor(attention="unknown")),
            (QKV + ".unexpected", torch.tensor(0)),
            (QKV + ".weight", torch.full_like(self.data[QKV + ".weight"].view(torch.uint8), 127)
                                    .view(torch.float8_e4m3fn)),
        ):
            with self.subTest(key=key):
                data = self.data.copy()
                if replacement is None:
                    del data[key]
                else:
                    data[key] = replacement
                save_file(data, self.source)
                with self.assertRaises(ValueError):
                    assets.prepare_checkpoint(self.source, self.root)
                self.assertEqual([p.name for p in (self.root / "MOSS-Image").iterdir()], [".packages.lock"])
