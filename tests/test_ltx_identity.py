"""Small deterministic math/contract gates; never load trained models."""
import ast
import importlib.util
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import mlx.core as mx

from .. import ltx2_identity as contract
from .. import ltx2_identity_math as math
from .. import ltx2_identity_runtime as runtime
from .. import ltx2_identity_session as sessions

ROOT = Path(__file__).resolve().parents[2]
BFS = Path(os.environ.get("BFS_REFERENCE_PATH", str(ROOT / "ltx2_lab/external_refs/ComfyUI-BFSNodes-20261008/ltx_identity_overlap.py")))


def source_function(path, names, namespace):
    tree = ast.parse(path.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    for node in functions:
        node.decorator_list = []
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


class IdentityMathTests(unittest.TestCase):
    def test_optimized_denoise_exactly_matches_old_loop_and_noise_stream(self):
        calls = []
        def velocity(model, video, audio, sigma, vc, ac, *args):
            calls.append((sigma, vc))
            return video*.17 + vc*.03 + sigma*.02, audio*-.11 + ac*.07
        def old_loop(video, audio, sigmas, key):
            def noise(shape):
                nonlocal key
                key, draw = mx.random.split(key)
                return mx.random.normal(shape, key=draw)
            for s,t in zip(sigmas, sigmas[1:]):
                v,a = velocity(None, video.astype(mx.bfloat16), audio.astype(mx.bfloat16), s, 1., 2.)
                pv,pa = video-s*v.astype(mx.float32), audio-s*a.astype(mx.float32)
                mx.eval(pv,pa)
                v,a = velocity(None, video.astype(mx.bfloat16), audio.astype(mx.bfloat16), s, -1., -2.)
                nv,na = video-s*v.astype(mx.float32), audio-s*a.astype(mx.float32)
                video = math.cfgpp_step(video,pv,nv,noise(video.shape),s,t)
                audio = math.cfgpp_step(audio,pa,na,noise(audio.shape),s,t)
                mx.eval(video,audio)
            return video,audio
        for sigmas,expected_calls in ((math.SIGMAS,14),(math.REFINE_SIGMAS,5)):
            for seed in (0,42,1000):
                v=mx.arange(24,dtype=mx.float32).reshape(1,6,4)/24
                a=mx.arange(12,dtype=mx.float32).reshape(1,3,4)/12
                expected=old_loop(v,a,sigmas,mx.random.key(seed))
                calls.clear()
                with patch.object(runtime,"identity_velocity",side_effect=velocity):
                    actual=runtime._denoise(None,v,a,None,None,None,None,(1.,2.,-1.,-2.),
                                            sigmas,"cfg++",mx.random.key(seed),
                                            SimpleNamespace(update_absolute=lambda n:None),0)
                self.assertEqual(len(calls),expected_calls)
                for result,reference in zip(actual,expected):
                    np.testing.assert_array_equal(np.asarray(result),np.asarray(reference))
                negatives=[s for s,c in calls if c == -1.]
                self.assertEqual(negatives,[s for s,t in zip(sigmas,sigmas[1:]) if s != 1. and t != 0.])

    @unittest.skipUnless(BFS.exists(), "pinned BFS source is an external reference gate")
    def test_rope_matches_pinned_bfs_cos_sin_and_matrix(self):
        ref = source_function(BFS, {"_rotate_ref_block"}, {"torch": torch, "_dbg": lambda *args: None})["_rotate_ref_block"]
        angle = np.linspace(-2, 3, 2*3*7*8, dtype=np.float32).reshape(2,3,7,8)
        c, s = np.cos(angle), np.sin(angle)
        actual = math.rotate_reference_rope((mx.array(c),mx.array(s),"split"),3,4)
        expected = ref((torch.tensor(c),torch.tensor(s),True),3,4,2.)
        for a,e in zip(actual[:2],expected[:2]):
            np.testing.assert_allclose(np.asarray(a),e.numpy(),atol=2e-6,rtol=2e-6)
        # Current fused [B,N,H,L,2,2] representation must agree too.
        ct,st = torch.tensor(c).transpose(1,2),torch.tensor(s).transpose(1,2)
        matrix = torch.stack((torch.stack((ct,-st),-1),torch.stack((st,ct),-1)),-2)
        fused = ref((matrix,True),3,4,2.)[0]
        np.testing.assert_allclose(np.asarray(actual[0]),fused[...,0,0].transpose(1,2).numpy(),atol=2e-6)
        np.testing.assert_array_equal(np.asarray(actual[0])[:,:,:3],c[:,:,:3])

    def test_phase_zero_and_invalid_layout(self):
        pe=(mx.ones((1,2,5,4)),mx.zeros((1,2,5,4)),"split")
        self.assertIs(math.rotate_reference_rope(pe,1,4,0),pe)
        with self.assertRaises(ValueError): math.rotate_reference_rope(pe,3,4)
        with self.assertRaises(ValueError): math.rotate_reference_rope((*pe[:2],"interleaved"),1,4)

    def test_append_clean_timestep_trim_and_restore(self):
        class Model:
            def _compute_rope_freqs(self, positions):
                return mx.ones((1,2,positions.shape[1],4)),mx.zeros((1,2,positions.shape[1],4)),"split"
            def __call__(self, video, audio, sigma, **kw):
                self.seen=video,audio,sigma,kw
                self.video_pe=self._compute_rope_freqs(kw["video_positions"])
                self.audio_pe=self._compute_rope_freqs(kw["audio_positions"])
                return video+7,audio+9
        model=Model()
        v,a=math.identity_velocity(model,mx.ones((1,3,4)),mx.ones((1,2,4)),.75,None,None,
                                   mx.zeros((1,3,3)),mx.zeros((1,2,1)),mx.full((1,2,4),5),mx.ones((1,2,3)))
        self.assertEqual(v.shape,(1,3,4));self.assertEqual(a.shape,(1,2,4))
        np.testing.assert_array_equal(np.asarray(model.seen[3]["video_timesteps"]),[[.75,.75,.75,0,0]])
        np.testing.assert_array_equal(np.asarray(model.seen[0])[:,3:],5.)
        np.testing.assert_array_equal(np.asarray(model.audio_pe[0]),1.)
        self.assertNotIn("_compute_rope_freqs",vars(model))
        with self.assertRaises(RuntimeError):
            with math.reference_rope(model,3,2): raise RuntimeError("test")
        self.assertNotIn("_compute_rope_freqs",vars(model))

    @unittest.skipUnless(importlib.util.find_spec("mlx_arsenal"), "actual pinned model gate requires M5 mlx_arsenal runtime")
    def test_actual_mlx_model_hook_does_not_touch_parameters(self):
        from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime
        activate_vendored_ltx2_runtime()
        from ltx_core_mlx.model.transformer.model import LTXModel,LTXModelConfig
        # Zero blocks: test the real Module hook without allocating DiT weights.
        model=LTXModel(LTXModelConfig(num_layers=0,video_dim=16,audio_dim=16,
                                     video_num_heads=2,audio_num_heads=2,video_head_dim=8,audio_head_dim=8))
        before=set(model.parameters())
        positions=mx.zeros((1,5,3))
        original=model._compute_rope_freqs(positions,2,8)
        with math.reference_rope(model,3,2):
            changed=model._compute_rope_freqs(positions,2,8)
            mx.eval(changed)
        self.assertEqual(set(model.parameters()),before)
        restored=model._compute_rope_freqs(positions,2,8)
        np.testing.assert_array_equal(np.asarray(original[0]),np.asarray(restored[0]))
        self.assertFalse(np.array_equal(np.asarray(changed[0]),np.asarray(original[0])))

    def test_cfgpp_against_comfy_sampler_source_with_identical_noise(self):
        import os
        source=Path(os.environ["COMFYUI_ROOT"])/"comfy/k_diffusion/sampling.py"
        def install(opts,fn,**kw): return {"post":fn}
        ns=source_function(source,{"sample_euler_ancestral_cfg_pp","get_ancestral_step"},
            {"torch":torch,"partial":partial,"trange":lambda n,**kw:range(n),
             "sigma_to_half_log_snr":lambda s,**kw:-s.logit(),
             "to_d":lambda x,s,d:(x-d)/s,
             "comfy":SimpleNamespace(model_patcher=SimpleNamespace(set_model_options_post_cfg_function=install))})
        class Model:
            inner_model=SimpleNamespace(model_patcher=SimpleNamespace(get_model_object=lambda key:SimpleNamespace(noise_scale=1.)))
            def __call__(self,x,s,**kwargs):
                p=x*.17+.12; n=x*-.21+.3
                kwargs["model_options"]["post"]({"uncond_denoised":n,"denoised":p})
                return p
        for sigmas in (math.SIGMAS,math.REFINE_SIGMAS):
            x=torch.tensor([[[.1,-.4],[.3,.8]]]); noise=torch.full_like(x,.23)
            expected=ns["sample_euler_ancestral_cfg_pp"](Model(),x.clone(),torch.tensor(sigmas),noise_sampler=lambda *args:noise)
            actual=mx.array(x.numpy())
            for s,t in zip(sigmas,sigmas[1:]):
                actual=math.cfgpp_step(actual,actual*.17+.12,actual*-.21+.3,mx.array(noise.numpy()),s,t)
            np.testing.assert_allclose(np.asarray(actual),expected.numpy(),atol=2e-6,rtol=2e-6)
            self.assertTrue(np.isfinite(np.asarray(actual)).all())

    def test_euler_and_refine_noise_are_flow_not_additive(self):
        x=mx.array([1.,2.]);p=mx.array([.2,.4]);n=mx.array([-.1,.3])
        np.testing.assert_allclose(np.asarray(math.euler_step(x,p,.8,.4)),[.6,1.2])
        np.testing.assert_allclose(np.asarray(math.flow_noise(x,n,.85)),[.065,.555],atol=1e-6)
        self.assertIs(math.cfgpp_step(x,p,n,n,.5,0),p)
        with self.assertRaises(ValueError): math.cfgpp_step(x,p,n,n,.5,.6)


class IdentityContractTests(unittest.TestCase):
    def test_shared_portrait_keeps_grid_and_retired_recipes_fail_early(self):
        model=dict(model_family="ltx2",pipeline_contract="dev_cfg",model_dir="test",
                   best_faceid_contract=contract.CONTRACT)
        vae=dict(model_family="ltx2",model_dir="test")
        latent=dict(frames=49,width=480,height=736,frame_rate=24.,
                    best_faceid=dict(contract=contract.CONTRACT,profile=contract.CONDITIONING_ONLY))
        with self.assertRaisesRegex(ValueError,"divisible by 64"):
            contract.validate_request(model,latent,vae)
        contract.validate_request(model,latent|dict(width=512,height=768),vae)
        for profile in contract.RETIRED_PROFILES:
            with self.assertRaisesRegex(ValueError, "has been removed"):
                contract.validate_request(model,latent|dict(best_faceid=dict(profile=profile)),vae)

    def test_portrait_upscaler_widget_valid_without_any_installed_upscaler(self):
        with patch("folder_paths.get_filename_list",return_value=[]):
            fields=contract.SDMLXLTX2BestFaceIDReferenceLab.INPUT_TYPES()
        self.assertIn("not used (portrait)",fields["optional"]["spatial_upscaler"][0])

    def test_recipe_clones_handles_and_image_without_inference(self):
        model={"model_family":"ltx2","pipeline_contract":"dev_cfg","model_dir":"test"}
        vae={"model_family":"ltx2","model_dir":"test"}
        pos={"model_family":"ltx2","text":"ref_t2v: test"}
        neg={"model_family":"ltx2","text":"negative"}
        latent={"model_family":"ltx2","frames":9,"width":64,"height":64,
                "requested_width":128,"requested_height":64,"frame_rate":24.}
        image=torch.ones(1,64,96,3)
        with patch("folder_paths.get_full_path",return_value="fixture"), patch.object(contract,"verify_asset",return_value={"path":"fixture"}):
            result=contract.SDMLXLTX2BestFaceIDReferenceLab().configure(model,pos,neg,latent,vae,image,contract.CONDITIONING_ONLY,"fixture",42)
        self.assertNotIn("best_faceid_contract",model)
        self.assertNotIn("best_faceid",latent)
        self.assertEqual(result[3]["width"],128)
        self.assertEqual(result[4].shape,(1,64,128,3))
        result[4].zero_()
        self.assertTrue(bool(result[3]["best_faceid"]["reference"].all()))
        self.assertIsNot(result[1],pos); self.assertIsNot(result[2],neg)

    def test_half_portrait_retains_original_pixels_for_independent_stage_resize(self):
        model=dict(model_family="ltx2",pipeline_contract="dev_cfg",model_dir="test")
        vae=dict(model_family="ltx2",model_dir="test")
        pos=dict(model_family="ltx2",text="ref_t2v: test")
        latent=dict(model_family="ltx2",frames=9,width=64,height=64,frame_rate=24.)
        image=torch.ones(1,96,128,3)
        with patch("folder_paths.get_full_path",return_value="fixture"), \
             patch.object(contract,"verify_asset",return_value={"path":"fixture"}):
            result=contract.SDMLXLTX2BestFaceIDReferenceLab().configure(
                model,pos,pos,latent,vae,image,contract.CONDITIONING_ONLY,"fixture",42,"upscaler")
        self.assertEqual(result[4].shape,(1,64,64,3))
        self.assertEqual(result[3]["best_faceid"]["reference"].shape,image.shape)
        image.zero_()
        self.assertTrue(bool(result[3]["best_faceid"]["reference"].all()))
        with self.assertRaisesRegex(ValueError,"divisible by 64"):
            contract.SDMLXLTX2BestFaceIDReferenceLab().configure(
                model,pos,pos,latent|dict(requested_width=65),vae,image,
                contract.CONDITIONING_ONLY,"fixture",42,"upscaler")

    def test_sampler_dispatches_only_explicit_recipe(self):
        from ..ltx2_nodes import SDMLXLTX2Sampler
        from .. import ltx25_lab
        marker={"best_faceid_contract":contract.CONTRACT}
        with patch.object(ltx25_lab._WORKER,"stop"), patch.object(runtime,"run_identity_pipeline",return_value=("f","a","l")) as run:
            result=SDMLXLTX2Sampler().sample(marker,{}, {}, {}, {},42,"model standard",30,3.,1.)
        self.assertEqual(result,("f","a","l"))
        self.assertEqual(run.call_args.args[-2:],(42,"model standard"))

    def test_tass_is_an_explicit_requirement(self):
        self.assertIsNone(contract.tass_requirement({}))
        metadata={"tass_layout":"overlap","tass_source_phase":"True","tass_source_id":"2","tass_phase_scale":"1"}
        self.assertEqual(contract.tass_requirement(metadata),contract.CONTRACT)
        for k,v in (("tass_source_id","3"),("tass_phase_scale","nan"),("tass_layout","strata")):
            with self.assertRaises(ValueError): contract.tass_requirement({**metadata,k:v})

    def test_unconditioned_runtime_lora_cannot_silently_ignore_tass(self):
        from ..ltx2_contract import runtime_lora_paths
        model={"model_family":"ltx2","loras":[{"required_conditioning":contract.CONTRACT}]}
        with self.assertRaisesRegex(ValueError,"Best-FaceID Reference"):
            runtime_lora_paths(model)

    def test_recipe_rejects_wrong_family_dmd_i2v_and_custom_sampler(self):
        model={"model_family":"ltx2","pipeline_contract":"dev_cfg","model_dir":"test",
               "best_faceid_contract":contract.CONTRACT}
        vae={"model_family":"ltx2","model_dir":"test"}
        video={"frames":9,"width":704,"height":448,"frame_rate":24.,"best_faceid":{"contract":contract.CONTRACT,"profile":"character sheet"}}
        self.assertEqual(contract.validate_request(model,video,vae)["profile"],"character sheet")
        for change in ({"model_version":"2.5"},{"runtime_dmd":{"kind":"distillation"}},
                       {"pipeline_contract":"native_distilled"}):
            with self.assertRaises(ValueError): contract.validate_request({**model,**change},video,vae)
        with self.assertRaises(ValueError): contract.validate_request(model,video,vae,"dev custom")
        with self.assertRaises(ValueError): contract.validate_request(model,{**video,"image":torch.zeros(1)},vae)

    def test_reference_pixels_preserve_native_sheet_and_comfy_portrait_crop(self):
        import comfy.utils
        portrait=torch.arange(1*63*95*3,dtype=torch.float32).reshape(1,63,95,3)/20000
        expected=comfy.utils.common_upscale(portrait.movedim(-1,1),64,32,"bilinear","center").movedim(1,-1)
        torch.testing.assert_close(math.prepare_reference(portrait,64,32,"portrait"),expected,atol=0,rtol=0)
        sheet=torch.zeros((1,1024,1536,3));sheet[:,20,30,1]=.37
        torch.testing.assert_close(math.prepare_reference(sheet,704,448,"character sheet"),sheet,atol=0,rtol=0)
        with self.assertRaises(ValueError): math.prepare_reference(portrait,64,32,"character sheet")

    def test_upscaler_layouts(self):
        w5=mx.arange(2*3*2*4*5).reshape(2,3,2,4,5)
        w4=mx.arange(2*3*4*5).reshape(2,3,4,5)
        weights=runtime.convert_upscaler_weights({"initial_conv.weight":w5,"upsampler.0.weight":w4,"norm.weight":mx.ones(3)})
        np.testing.assert_array_equal(np.asarray(weights["initial_conv.weight"]),np.asarray(w5).transpose(0,2,3,4,1))
        np.testing.assert_array_equal(np.asarray(weights["upsampler.0.weight"]),np.asarray(w4).transpose(0,2,3,1))
        self.assertEqual(weights["norm.weight"].shape,(3,))

    def test_upscaler_accepts_recipe_string_path_and_strict_loads(self):
        import json
        import sys
        from .. import ltx2_contract
        config={"in_channels":128,"mid_channels":1024,"num_blocks_per_stage":4,
                "dims":3,"spatial_upsample":True,"temporal_upsample":False}
        calls=[]
        def header(path):
            self.assertIsInstance(path,Path)
            return {"config":json.dumps(config)},dict.fromkeys(range(72))
        class Upscaler:
            @classmethod
            def from_config(cls,value):
                calls.append(value);return cls()
            def load_weights(self,weights,strict=False):
                calls.append((weights,strict))
            def parameters(self): return {}
        with patch.object(ltx2_contract,"_read_safetensors_header",side_effect=header), \
             patch.object(mx,"load",return_value={}), \
             patch.dict(sys.modules,{"ltx_core_mlx.model.upsampler":SimpleNamespace(LatentUpsampler=Upscaler)}):
            runtime.load_upscaler("fixture-upscaler.safetensors")
        self.assertEqual(calls,[config,([],True)])

    def test_asset_identity_and_sha_gate(self):
        import hashlib
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/"neutral.bin";p.write_bytes(b"neutral fixture")
            good=hashlib.sha256(b"neutral fixture").hexdigest()
            self.assertEqual(contract.verify_asset(p,good)["sha256"],good)
            with self.assertRaises(ValueError): contract.verify_asset(p,"0"*64)


if __name__ == "__main__": unittest.main()
