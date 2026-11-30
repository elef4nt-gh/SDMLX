"""Configurable sampling admission, geometry and native-pipeline gates."""
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import nullcontext

import mlx.core as mx
import numpy as np
import torch

from .. import ltx2_sampling as sampling
from .. import ltx2_identity as identity
from .. import ltx2_runtime as rt
from .. import ltx2_nodes as nodes
from .. import ltx2_identity_session as sessions


class SamplingTests(unittest.TestCase):
    def test_complete_curves_and_exact_default_anchors(self):
        for anchors in (sampling.STAGE1, sampling.STAGE2):
            for steps in (1,2,3,6,8,10,12,100):
                for curve in sampling.CURVES:
                    values=sampling.sigma_curve(anchors,steps,curve)
                    self.assertEqual(len(values),steps+1)
                    self.assertEqual(values[0],anchors[0]);self.assertEqual(values[-1],0)
                    self.assertTrue(all(a>b for a,b in zip(values,values[1:])))
            self.assertEqual(sampling.sigma_curve(anchors,len(anchors)-1),list(anchors))
        for invalid in (0,-1,101,1.5,True):
            with self.assertRaises(ValueError):sampling.sigma_curve(sampling.STAGE1,invalid)
        standard=sampling.sampling_plan("model standard",2,1,"bad","bad","bad")
        self.assertEqual(standard["stage1_sigmas"],list(sampling.STAGE1))
        self.assertEqual(standard["methods"],("euler","euler"))

    def test_conditioning_node_never_resolves_or_injects_distillation(self):
        model=dict(model_family="ltx2",pipeline_contract="dev_cfg",model_dir="fixture")
        text=dict(model_family="ltx2",text="ref_t2v: portrait")
        latent=dict(model_family="ltx2",frames=9,width=64,height=128,frame_rate=24.)
        image=torch.ones(1,96,128,3)
        with patch("folder_paths.get_full_path",side_effect=AssertionError("must not load a recipe asset")):
            result=identity.SDMLXLTX2BestFaceIDReferenceLab().configure(
                model,text,text,latent,model,image,identity.CONDITIONING_ONLY,"unused",42,"unused")
        recipe=result[3]["best_faceid"]
        self.assertNotIn("dynamic",recipe);self.assertNotIn("upscaler",recipe)
        self.assertEqual(recipe["reference"].shape,image.shape)
        self.assertNotIn("loras",result[0]);self.assertNotIn("best_faceid_contract",model)
        self.assertEqual(identity.SDMLXLTX2BestFaceIDReferenceLab.IS_CHANGED(
            identity.CONDITIONING_ONLY,"unused"),identity.CONDITIONING_ONLY)

    def test_free_mode_dispatches_existing_runtime_with_and_without_faceid(self):
        model=dict(model_family="ltx2",pipeline_contract="dev_cfg",runtime_dmd={"kind":"distillation"},
                   execution_pipeline_contract="transient_merged_distilled")
        handle=dict(model_family="ltx2")
        for recipe in (None,dict(profile=identity.CONDITIONING_ONLY)):
            latent=handle|({"best_faceid":recipe} if recipe else {})
            with patch.object(nodes,"run_distilled_pipeline",return_value=(1,2,3)) as run:
                result=nodes.SDMLXLTX2Sampler().sample(model,handle,handle,latent,handle,42,
                    sampling.CUSTOM,30,3.,1.,10,2,"euler","euler","distilled curve")
            self.assertEqual(result,(1,2,3))
            plan=run.call_args.kwargs["sampling"]
            self.assertEqual(len(plan["stage1_sigmas"]),11)
            self.assertEqual(len(plan["stage2_sigmas"]),3)
        plain=model|dict(execution_pipeline_contract="dev_cfg",runtime_dmd=None)
        with self.assertRaisesRegex(ValueError,"official DMD"):
            rt.resolve_ltx2_sampler_request(plain,sampling.CUSTOM,30,3.,1.)

    def test_reference_wrapper_clean_time_coordinates_trim_and_restore(self):
        class Model:
            def _compute_rope_freqs(self,p):return mx.ones((1,2,p.shape[1],4)),mx.zeros((1,2,p.shape[1],4)),"split"
            def __call__(self,video_latent,audio_latent,timestep,**kw):
                self.inputs=(video_latent,kw)
                self.pe=self._compute_rope_freqs(kw["video_positions"])
                return video_latent+1,audio_latent+2
        model=Model()
        wrapper=sampling.FaceIDVelocity(model,mx.ones((1,2,4))*7,mx.ones((1,2,3)))
        v,a=wrapper(mx.zeros((1,3,4)),mx.zeros((1,2,4)),mx.array([.5]),
                    video_positions=mx.zeros((1,3,3)),video_timesteps=None)
        self.assertEqual(v.shape,(1,3,4));self.assertEqual(a.shape,(1,2,4))
        np.testing.assert_array_equal(np.asarray(model.inputs[1]["video_timesteps"]),[[.5,.5,.5,0,0]])
        self.assertNotIn("_compute_rope_freqs",vars(model))
        self.assertFalse(np.array_equal(np.asarray(model.pe[0])[:,:,3:],np.ones((1,2,2,4))))
        incoming=mx.array([[0.,.25,.5]])
        wrapper(mx.zeros((1,3,4)),mx.zeros((1,2,4)),mx.array([.5]),
                video_timesteps=incoming,video_positions=mx.zeros((1,3,3)))
        np.testing.assert_array_equal(np.asarray(model.inputs[1]["video_timesteps"]),[[0,.25,.5,0,0]])
        np.testing.assert_array_equal(np.asarray(incoming),[[0,.25,.5]])
        for mask in ("video_attention_mask", "video_cross_attention_mask"):
            with self.assertRaises(ValueError):
                wrapper(mx.zeros((1,3,4)),mx.zeros((1,2,4)),mx.array([.5]),
                        **{mask:mx.zeros((1,3)), "video_positions":mx.zeros((1,3,3))})

    def test_only_shared_profile_accepts_start_image(self):
        model=dict(model_family="ltx2",pipeline_contract="dev_cfg",model_dir="fixture",
                   best_faceid_contract=identity.CONTRACT)
        latent=dict(model_family="ltx2",frames=9,width=64,height=128,frame_rate=24.,
                    image=torch.ones(1,64,128,3),image_strength=.5,
                    best_faceid=dict(profile=identity.CONDITIONING_ONLY,contract=identity.CONTRACT))
        self.assertIs(identity.validate_request(model,latent,model),latent["best_faceid"])
        for profile in ("character sheet",):
            with self.assertRaisesRegex(ValueError,"not frame-zero"):
                identity.validate_request(model,latent|dict(best_faceid=latent["best_faceid"]|dict(profile=profile)),model)

    def test_cfgpp_i2v_fails_before_loading_and_legacy_recipes_stay_fixed(self):
        model=dict(model_family="ltx2",pipeline_contract="native_distilled",model_dir="fixture")
        handle=dict(model_family="ltx2",text="p")
        latent=handle|dict(image=torch.zeros(1,64,64,3))
        plan=sampling.sampling_plan(sampling.CUSTOM,8,3,"euler_ancestral_cfg_pp","euler")
        with patch.object(rt,"validate_runtime_versions",side_effect=AssertionError("must fail before imports/loads")):
            with self.assertRaisesRegex(ValueError,"choose Euler"):
                rt.run_distilled_pipeline(model,handle,latent,model,42,negative=handle,sampling=plan)
        with self.assertRaisesRegex(ValueError,"explicit author sigmas"):
            identity.validate_request(model|dict(pipeline_contract="dev_cfg"),
                                      dict(best_faceid=dict(profile="character sheet")),model,sampling.CUSTOM)

    def test_shared_runtime_retains_model_and_refs_when_only_steps_change(self):
        counts=dict(construct=0,text=0,reference=0,dit=0,configure=0)
        class Pipeline:
            def __init__(self,*a,**kw):
                counts["construct"]+=1;self.dit=None
                self.prompt_encoder=SimpleNamespace(free=lambda:None)
                self.image_conditioner=SimpleNamespace(free=lambda:None)
                self.video_decoder_block=SimpleNamespace(free=lambda:None)
                self.audio_decoder_block=SimpleNamespace(free=lambda:None)
                self.video_patchifier=SimpleNamespace(patchify=lambda x:(x.transpose(0,2,3,4,1).reshape(1,-1,128),None))
            def _load_text_encoder(self):pass
            def _encode_text(self,p):
                counts["text"]+=1;return mx.ones(1),mx.ones(1)
            def _load_vae_encoder(self):
                def encode(px):
                    counts["reference"]+=1
                    return mx.zeros((1,128,1,px.shape[-2]//32,px.shape[-1]//32))
                self.vae_encoder=SimpleNamespace(encode=encode)
            def generate_two_stage(self,**kw):
                if self.dit is None:counts["dit"]+=1;self.dit=object()
                assert len(kw["stage1_sigmas"]) in (9,11)
                assert kw["text_contexts"] is not None
                return mx.zeros((1,128,2,2,2)),mx.zeros((1,2,128))
        def configure(*a):counts["configure"]+=1
        def release(p):p.dit=None
        model=dict(model_family="ltx2",pipeline_contract="dev_cfg",model_dir="fixture",
                   execution_pipeline_contract="transient_merged_distilled",runtime_dmd={},best_faceid_contract=identity.CONTRACT)
        text=dict(model_family="ltx2",text="ref_t2v: portrait")
        latent=dict(model_family="ltx2",width=64,height=64,frames=9,frame_rate=24.,best_faceid=dict(
            contract=identity.CONTRACT,profile=identity.CONDITIONING_ONLY,reference=torch.ones(1,96,128,3)))
        from .. import ltx2_identity_runtime as old_runtime
        modules={"ltx_pipelines_mlx":SimpleNamespace(DistilledPipeline=Pipeline),
                 "ltx_core_mlx.utils.positions":SimpleNamespace(compute_video_positions=lambda f,h,w,**k:mx.zeros((1,f*h*w,3))),
                 "ltx_core_mlx.utils.memory":SimpleNamespace(aggressive_cleanup=lambda:None)}
        with patch.dict(sys.modules,modules),patch.object(rt,"runtime_dmd_path"), \
             patch.object(old_runtime,"check_assets"),patch.object(rt,"resolve_gemma_model_id",return_value="fixture"), \
             patch.object(rt,"validate_runtime_versions"),patch.object(rt,"configure_ltx2_pipeline_loras",side_effect=configure), \
             patch.object(rt,"_comfy_progress",side_effect=lambda **k:nullcontext()), \
             patch.object(rt,"_decode_outputs",return_value=(torch.zeros(9,64,64,3),{})), \
             patch.object(rt,"_release_generation_components",side_effect=release), \
             patch.object(sessions,"session_key",return_value="shared"),patch.object(sessions,"install_lifecycle_hooks"), \
             patch.object(sessions,"retention_allowed",return_value=True):
            sessions.release()
            try:
                cold=rt.run_distilled_pipeline(model,text,latent,model,42,sampling=sampling.sampling_plan(sampling.CUSTOM))[2]
                warm=rt.run_distilled_pipeline(model,text,latent,model,43,sampling=sampling.sampling_plan(sampling.CUSTOM,10,3))[2]
                self.assertFalse(cold["cache_hit"]);self.assertTrue(warm["cache_hit"])
                self.assertEqual(counts,dict(construct=1,text=1,reference=2,dit=1,configure=1))
                self.assertEqual(len(warm["sampling"]["stage1_sigmas"]),11)
            finally:sessions.release()


@unittest.skipUnless(importlib.util.find_spec("mlx_arsenal"),"native runtime gates require M5 mlx_arsenal")
class NativePipelineTests(unittest.TestCase):
    def setUp(self):
        from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime
        activate_vendored_ltx2_runtime()

    def test_native_i2v_mask_and_x0_survive_faceid_wrapper(self):
        from ltx_pipelines_mlx.utils.helpers import create_noised_state
        from ltx_pipelines_mlx.utils.samplers import denoise_loop
        from ltx_core_mlx.conditioning.types.latent_cond import VideoConditionByLatentIndex
        from ltx_core_mlx.model.transformer.model import X0Model
        class Model:
            def __init__(self):self.times=[]
            def _compute_rope_freqs(self,p):return mx.ones((1,1,p.shape[1],4)),mx.zeros((1,1,p.shape[1],4)),"split"
            def __call__(self,video_latent,audio_latent,**kw):
                self.times.append(kw.get("video_timesteps"))
                return video_latent*.1,audio_latent*.2
        for nr in (2,8):  # separate half/full reference geometry
            for strength in (0.,.5,1.):
                clean=mx.full((1,nr,128),.75)
                state=create_noised_state((1,nr*2,128),
                    [VideoConditionByLatentIndex([0],clean,strength)],(2,1,nr),
                    mx.zeros((1,nr*2,3)),42,legacy_scalar_blend=True)
                audio=create_noised_state((1,4,128),[],(2,1,nr),mx.zeros((1,4,1)),43)
                args=dict(video_state=state,audio_state=audio,video_text_embeds=mx.ones(1),
                          audio_text_embeds=mx.ones(1),sigmas=list(sampling.STAGE1),show_progress=False)
                expected=denoise_loop(model=X0Model(Model()),**args)
                model=Model()
                actual=denoise_loop(model=X0Model(sampling.FaceIDVelocity(
                    model,mx.full((1,nr,128),.2),mx.zeros((1,nr,3)))),**args)
                for name in ("video_latent","audio_latent"):
                    a,b=getattr(actual,name),getattr(expected,name)
                    np.testing.assert_array_equal(np.asarray(a.view(mx.uint8)),np.asarray(b.view(mx.uint8)))
                times=np.asarray(model.times[0].astype(mx.float32))
                np.testing.assert_array_equal(times[:,:nr],np.full((1,nr),1-strength))
                np.testing.assert_array_equal(times[:,nr:2*nr],np.ones((1,nr)))
                np.testing.assert_array_equal(times[:,2*nr:],np.zeros((1,nr)))
                if strength==1:
                    np.testing.assert_array_equal(np.asarray(actual.video_latent[:,:nr].astype(mx.float32)),
                                                  np.asarray(clean.astype(mx.float32)))

    def test_euler_default_control_is_byte_identical_and_cfgpp_call_counts(self):
        from ltx_pipelines_mlx.utils.helpers import create_noised_state
        from ltx_pipelines_mlx.utils.samplers import denoise_loop
        def state(seed):
            return create_noised_state((1,4,128),[],(1,2,2),mx.zeros((1,4,3)),seed)
        def model(video_latent,audio_latent,video_text_embeds,**kw):
            return video_latent*.4+video_text_embeds*.01,audio_latent*.3
        plan=sampling.sampling_plan(sampling.CUSTOM)
        ctrl=sampling.DistilledControl(plan,{},42,"p","n")
        ctrl.contexts=(mx.array(1.),mx.array(1.),mx.array(-1.),mx.array(-1.))
        for stage,anchors in ((1,sampling.STAGE1),(2,sampling.STAGE2)):
            kw=dict(model=model,video_state=state(42),audio_state=state(43),
                    video_text_embeds=ctrl.contexts[0],audio_text_embeds=ctrl.contexts[1],sigmas=list(anchors))
            expected=denoise_loop(**kw)
            actual=ctrl.denoise(stage,**kw)
            for name in ("video_latent","audio_latent"):
                a,b=getattr(actual,name),getattr(expected,name)
                self.assertEqual(a.dtype,b.dtype)
                np.testing.assert_array_equal(np.asarray(a.view(mx.uint8)),np.asarray(b.view(mx.uint8)))
        self.assertEqual(ctrl.calls,[8,3])
        ctrl.plan=sampling.sampling_plan(sampling.CUSTOM,8,3,*(["euler_ancestral_cfg_pp"]*2))
        ctrl.calls=[0,0]
        for stage,anchors in ((1,sampling.STAGE1),(2,sampling.STAGE2)):
            ctrl.denoise(stage,model=model,video_state=state(42),audio_state=state(43),
                         video_text_embeds=ctrl.contexts[0],audio_text_embeds=ctrl.contexts[1],sigmas=list(anchors))
        self.assertEqual(ctrl.calls,[14,5])

    def test_native_pipeline_extensions_preserve_disabled_default_and_stage_shapes(self):
        from ltx_pipelines_mlx.distilled import DistilledPipeline
        from ltx_core_mlx.components.patchifiers import VideoLatentPatchifier,AudioPatchifier
        # Use a tiny fake velocity model and identity codec statistics; all
        # pipeline noise/transition/sampler math is the actual pinned runtime.
        class Model:
            def __call__(self,video_latent,audio_latent,**kw):return video_latent*.1,audio_latent*.2
        # Patchifiers are obtained from a lightweight un-loaded pipeline.
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            pipe=DistilledPipeline(temp,low_memory=False)
            pipe.dit=Model()
            pipe.vae_encoder=SimpleNamespace(denormalize_latent=lambda x:x,normalize_latent=lambda x:x)
            pipe.upsampler=lambda x:mx.repeat(mx.repeat(x,2,axis=-1),2,axis=-2)
            pipe.load=lambda:None
            pipe._load_text_encoder=lambda:None
            pipe._encode_text=lambda p:(mx.ones((1,2,4)),mx.ones((1,2,4)))
            pipe._pre_denoise_flush=lambda *a:None
            kw=dict(prompt="p",height=64,width=64,num_frames=9,frame_rate=24.,seed=42)
            normal=pipe.generate_two_stage(**kw)
            original_path=os.environ.get("SDMLX_LTX_ORIGINAL_PIPELINE")
            if original_path:
                spec=importlib.util.spec_from_file_location("ltx_pipelines_mlx._original_distilled",original_path)
                original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
                before=original.DistilledPipeline.generate_two_stage(pipe,**kw)
                for a,b in zip(normal,before):
                    self.assertEqual(a.dtype,b.dtype)
                    np.testing.assert_array_equal(np.asarray(a.view(mx.uint8)),np.asarray(b.view(mx.uint8)))
            explicit=pipe.generate_two_stage(**kw,stage1_sigmas=list(sampling.STAGE1),
                                              stage2_sigmas=list(sampling.STAGE2),
                                              text_contexts=pipe._encode_text("p"))
            for a,b in zip(normal,explicit):
                self.assertEqual(a.dtype,b.dtype)
                np.testing.assert_array_equal(np.asarray(a.view(mx.uint8)),np.asarray(b.view(mx.uint8)))
            stages=[]
            def wrap(model,stage):stages.append(stage);return model
            custom=pipe.generate_two_stage(**kw,stage_model_fn=wrap,
                stage1_sigmas=sampling.sigma_curve(sampling.STAGE1,6),stage2_sigmas=sampling.sigma_curve(sampling.STAGE2,2))
            self.assertEqual(stages,[1,2])
            self.assertEqual(custom[0].shape,normal[0].shape)
