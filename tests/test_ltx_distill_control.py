import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import mlx.core as mx
import numpy as np
from safetensors.numpy import save_file
from ..ltx2_distill_control import stage_model, StageDistillation
from ..ltx2_contract import append_ltx2_lora, inspect_ltx2_lora
from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime


class DistillControlTests(unittest.TestCase):
    def test_q8_switch_matches_fresh_fusion_with_normal_stack(self):
        activate_vendored_ltx2_runtime()
        from ..ltx2_runtime import fuse_ltx2_component_loras
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            model=self.fixture(root)
            base={}
            for prefix in ("adaln_single.linear","audio_adaln_single.linear"):
                q,s,b=mx.quantize(mx.arange(256).reshape(4,64).astype(mx.float32)/100,group_size=64,bits=8)
                base.update({prefix+".weight":q,prefix+".scales":s,prefix+".biases":b})
            mx.save_safetensors(str(root/'base.safetensors'),{'transformer.'+k:v for k,v in base.items()})
            normal=root/'normal.safetensors'
            save_file({'diffusion_model.adaln_single.linear.lora_A.weight':np.full((1,64),.1,np.float32),
                       'diffusion_model.adaln_single.linear.lora_B.weight':np.full((4,1),.2,np.float32)},str(normal))
            model=append_ltx2_lora(model|{'quantization_bits':8},normal,.3)
            model=stage_model(model,'distilled custom',.7,.5)
            class Dit:
                def __init__(self):self.weights={}
                def load_weights(self, weights, strict):self.weights.update(weights)
            dit=Dit();stage=StageDistillation(SimpleNamespace(),model)
            for index in (2,1,2):
                stage(dit,index)
                expected=fuse_ltx2_component_loras(base,[(str(normal),.3),(str(root/'adapter.safetensors'),(.7,.5)[index-1])],'transformer')
                for key,value in expected.items():
                    np.testing.assert_array_equal(np.asarray(dit.weights[key]),np.asarray(value))

    def fixture(self, root):
        arrays, base = {}, {}
        for prefix in ("adaln_single.linear", "audio_adaln_single.linear"):
            arrays[f"diffusion_model.{prefix}.lora_A.weight"] = np.ones((2, 64), np.float32) * .02
            arrays[f"diffusion_model.{prefix}.lora_B.weight"] = np.ones((4, 2), np.float32) * .03
            base[f"transformer.{prefix}.weight"] = np.zeros((4, 64), np.float32)
        save_file(arrays, str(root / "adapter.safetensors"), metadata={"model_version":"2.3.0", "adapter_type":"distillation", "lora_rank":"2"})
        save_file(base, str(root / "base.safetensors"))
        model = dict(model_family="ltx2", pipeline_contract="dev_cfg", transformer=str(root/"base.safetensors"), loras=[])
        return append_ltx2_lora(model, root/"adapter.safetensors", .5)

    def test_admission_and_immutable_override(self):
        with tempfile.TemporaryDirectory() as temp:
            model = self.fixture(Path(temp))
            self.assertEqual(model["runtime_dmd"]["classification_source"], "declared_distillation_and_target_signature")
            changed = stage_model(model, "distilled custom", .7, .5)
            self.assertEqual(model["runtime_dmd"]["strength"], .5)
            self.assertEqual(changed["runtime_dmd"]["strength"], .7)
            self.assertIs(stage_model(model, "model standard", .7, .5), model)
            for invalid in (float("nan"), -.3, 11):
                with self.assertRaises(ValueError): stage_model(model, "distilled custom", invalid, .5)

    def test_stage_rebuild_from_original_no_accumulation_and_no_equal_rebuild(self):
        activate_vendored_ltx2_runtime()
        with tempfile.TemporaryDirectory() as temp:
            model = stage_model(self.fixture(Path(temp)), "distilled custom", .7, .5)
            pipeline = SimpleNamespace()
            stage = StageDistillation(pipeline, model)
            class Dit:
                def load_weights(self, weights, strict): self.weights.update(weights)
                weights = {}
            dit = Dit()
            with patch.object(stage, "rebuild", wraps=stage.rebuild) as rebuild:
                stage(dit, 1); self.assertEqual(rebuild.call_count, 0)
                stage(dit, 2)
                first = {k: np.asarray(v).copy() for k,v in dit.weights.items()}
                stage(dit, 1); stage(dit, 2)
                # Independent fresh B*strength @ A under the machine's active
                # matmul precision (M5 TF32 differs from analytic scalar .0006).
                # Do not change runtime precision or weaken repeat-byte checks.
                expected = np.asarray(mx.matmul(mx.full((4,2),.03,dtype=mx.float32)*.5,
                                                mx.full((2,64),.02,dtype=mx.float32)))
                for k, value in first.items():
                    np.testing.assert_array_equal(value, np.asarray(dit.weights[k]))
                    np.testing.assert_allclose(value, expected, atol=1e-8)
                self.assertEqual(rebuild.call_count, 3)
