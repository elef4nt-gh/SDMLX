"""Public LoRA node -> Lab sampler integration without full model allocations."""
import tempfile
import unittest
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import mlx.core as mx
from mlx import nn
import numpy as np
import torch
from safetensors.torch import save_file

from .release_scope import RELEASE_030

if RELEASE_030:
    raise unittest.SkipTest("Development-only module: qwen21_lab_bridge")

from .. import nodes as suite
# The Suite's stand-alone import adds its own folder to sys.path. Comfy has
# already imported its top-level `nodes` module in a real server.
sys.path.insert(0, os.environ["COMFYUI_ROOT"])
from qwen21_lab import nodes as lab, runtime, turbo
from comfy_execution.validation import validate_node_input


class Qwen21BridgeTests(unittest.TestCase):
    def test_loader_checkpoint_dropdown_and_model_only_identity(self):
        descriptor={"path":"/selected.safetensors", "file_identity":["test"], "native_targets":297}
        with mock.patch.object(lab,"diffusion_model_names",return_value=["source_directory","redqw21.safetensors"]):
            schema=lab.Qwen21LabLoader.INPUT_TYPES()
            self.assertEqual(list(schema["required"]),["source_directory"])
            self.assertIn("redqw21.safetensors",schema["optional"]["diffusion_model"][0])
        with mock.patch.object(lab,"validate_source",return_value=(Path("unused"),{})) as validate, \
             mock.patch.object(lab,"resolve_checkpoint",return_value=descriptor):
            model,report,clip,vae=lab.Qwen21LabLoader().load("unused","redqw21.safetensors")
        validate.assert_called_once_with("unused",external_transformer=True)
        self.assertEqual(model["transformer_checkpoint"],descriptor)
        self.assertNotIn("transformer_checkpoint",clip)
        self.assertEqual(clip,vae)
        self.assertIn("selected.safetensors",report)
        with mock.patch.object(suite,"resolve_lora_path_or_raise",return_value=str(self.path)):
            patched,_=suite.SDMLX_LoraLoader().load_lora(model,"normal",.5)
        self.assertEqual(patched["transformer_checkpoint"],descriptor)
        with mock.patch.object(runtime,"generate",return_value=(np.zeros((1,32,32,4),dtype=np.float32),
                                                              np.zeros((1,64,2,2),dtype=np.float32))) as generate, \
             mock.patch.object(lab.comfy.model_management,"unload_all_models"):
            lab.Qwen21LabT2I().generate(patched,"prompt","",42,32,32,2,1.)
            self.assertEqual(generate.call_args.kwargs["transformer_checkpoint"],descriptor)
            positive={**clip,"prompt":"prompt","timings":{}}
            negative={**clip,"prompt":""}
            latent={**clip,"width":32,"height":32,"samples":torch.zeros((1,64,2,2))}
            lab.Qwen21LabSampler().sample(patched,positive,negative,latent,42,2,1.)
            self.assertEqual(generate.call_args.kwargs["transformer_checkpoint"],descriptor)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)/"normal.safetensors"
        save_file({"img_in.lora_A.default.weight": torch.ones((2,64),dtype=torch.float16)/16,
                   "img_in.lora_B.default.weight": torch.ones((64,2),dtype=torch.float16)/16},str(self.path))
        self.handle = {"family":"qwen-image-2.1-lab", "model_family":"qwen21-lab",
                       "source":"unused", "loras":[]}

    def tearDown(self):
        self.tmp.cleanup()
        runtime.release_memory()

    def test_source_single_multi_connections_and_immutable_order(self):
        with mock.patch.object(lab,"validate_source",return_value=(Path("unused"),{})):
            handle = lab.Qwen21LabLoader().load("unused")[0]
        self.assertEqual(suite.sdmlx_runtime_family(handle),"qwen21-lab")
        self.assertTrue(validate_node_input(lab.Qwen21LabLoader.RETURN_TYPES[0],
            suite.SDMLX_LoraLoader.INPUT_TYPES()["required"]["sdmlx_model"][0]))
        self.assertTrue(validate_node_input(suite.SDMLX_LoraLoader.RETURN_TYPES[0],
            lab.Qwen21LabSampler.INPUT_TYPES()["required"]["qwen21_model"][0]))
        clip = object()
        with mock.patch.object(suite,"resolve_lora_path_or_raise",return_value=str(self.path)):
            single, out_clip = suite.SDMLX_LoraLoader().load_lora(handle,"normal",.5,mlx_clip=clip)
            multi,_ = suite.SDMLX_MultiLoraLoader().load_loras(single,slot_count=3,
                lora_1="normal",strength_1=.25,lora_2="normal",enabled_2=False,
                lora_3="normal",strength_3=0.)
        self.assertIs(out_clip,clip)
        self.assertEqual(handle["loras"],[])
        self.assertEqual([x["strength_model"] for x in single["loras"]],[.5])
        self.assertEqual([x["strength_model"] for x in multi["loras"]],[.5,.25])
        with self.assertRaisesRegex(RuntimeError,"expected model family"):
            suite.require_sdmlx_family(multi,{"sdxl","qwen"},"Suite sampler")
        with self.assertRaisesRegex(RuntimeError,"contradictory"):
            suite.sdmlx_runtime_family({**multi,"type":"qwen-image"})
        with self.assertRaisesRegex(ValueError,"LoRA Scheduler"):
            suite.SDMLX_LoraLoader().load_lora(handle,"normal",lora_scheduler={})

    def test_public_loader_to_lab_execution_retains_normal_on_mixed_tail(self):
        observed=[]
        class TinyTransformer:
            def __init__(self):
                self.img_in=nn.Linear(64,64,bias=False)
                self.img_in.weight=mx.eye(64,dtype=mx.bfloat16)
            def __call__(self,step,config,latent,text):
                value=float(self.img_in(mx.ones((1,64),dtype=mx.bfloat16))[0,0])
                observed.append((step,self.img_in.enabled,value))
                return mx.zeros_like(latent)
        class TinyVAE:
            post_quant_conv=SimpleNamespace(conv=SimpleNamespace(weight=mx.zeros((1,))))
            def decode(self,latent):
                return mx.zeros((1,4,32,32))
        turbo_path=Path(self.tmp.name)/"turbo.safetensors"
        save_file({"transformer.img_in.lora_A.weight":torch.ones((2,64),dtype=torch.bfloat16)/8,
                   "transformer.img_in.lora_B.weight":torch.ones((64,2),dtype=torch.bfloat16)/8},str(turbo_path))
        with mock.patch.object(suite,"resolve_lora_path_or_raise",return_value=str(self.path)):
            model,_=suite.SDMLX_LoraLoader().load_lora(self.handle,"normal",.5)
        for path,mode,steps in ((str(turbo_path),"viggle_9step",9),(None,"auto",2)):
            observed.clear()
            with mock.patch.object(runtime,"validate_source",return_value=(Path("unused"),{})), \
                 mock.patch.object(runtime,"encode_text",return_value=[mx.zeros((1,2,4096))]), \
                 mock.patch.object(runtime,"load_component",side_effect=lambda r,c,m,i:
                                   TinyTransformer() if c=="transformer" else TinyVAE()), \
                 mock.patch.object(lab,"turbo_lora_path",return_value=path), \
                 mock.patch.object(lab.comfy.model_management,"unload_all_models"):
                image,*_=lab.Qwen21LabT2I().generate(model,"prompt","",42,32,32,steps,1.,
                    turbo_lora="turbo" if path else "none",lora_schedule=mode)
            self.assertEqual(image.shape,(1,32,32,3))
            self.assertEqual([x[1] for x in observed],[True]*7+[False]*2 if path else [True]*2)
            # Base1 + turbo2 + normal(0.5 * 0.5) versus base1 + normal0.25.
            np.testing.assert_array_equal([x[2] for x in observed],
                                          [3.25]*7+[1.25]*2 if path else [1.25]*2)

    def test_stack_append_is_atomic_and_tail_keeps_disjoint_normal_targets(self):
        model=nn.Sequential(nn.Linear(4,4,bias=False),nn.Linear(4,4,bias=False))
        for layer in model.layers: layer.weight=mx.eye(4)
        weights={"transformer.a.lora_A.weight":mx.ones((1,4)),
                 "transformer.a.lora_B.weight":mx.ones((4,1))}
        turbo.bind_adapters(model,weights,{"a":"layers.0"},1.)
        normal=dict(weights, **{"transformer.b.lora_A.weight":mx.ones((1,4)),
                                "transformer.b.lora_B.weight":mx.ones((4,1))})
        first=model.layers[0]
        bad={**normal,"transformer.b.lora_A.weight":mx.ones((1,99))}
        with self.assertRaisesRegex(ValueError,"dimensions"):
            turbo.bind_adapters(model,bad,{"a":"layers.0","b":"layers.1"},.5,role="normal")
        self.assertIs(model.layers[0],first)
        turbo.bind_adapters(model,normal,{"a":"layers.0","b":"layers.1"},.5,role="normal")
        caches=[{"layers":["old-positive"]},{"layers":["old-negative"]}]
        self.assertEqual(turbo.switch_to_base_tail(model,{"a":"layers.0"},caches),2)
        self.assertEqual(caches,[{},{}])
        for layer in model.layers:
            np.testing.assert_array_equal(np.array(layer(mx.ones((1,4)))),np.full((1,4),3.))


if __name__ == "__main__":
    unittest.main()
