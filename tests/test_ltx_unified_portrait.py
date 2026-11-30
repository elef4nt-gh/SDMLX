"""Unified controls, legacy preservation and tiny native execution gates."""
import ast
from functools import partial
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import mlx.core as mx
from .release_scope import RELEASE_030
from .. import ltx2_nodes as nodes, ltx2_sampling as sampling, ltx2_identity as identity
from .. import ltx2_identity_session as sessions


class UnifiedTests(unittest.TestCase):
    def test_resolution_does_not_select_dev_or_distilled_execution(self):
        text=dict(model_family='ltx2',text='p')
        latent=dict(model_family='ltx2',width=64,height=128,frames=9,frame_rate=24.)
        for resolution in ('Full','Half → Full','legacy'):
            model=dict(model_family='ltx2',model_version='2.3',pipeline_contract='dev_cfg',model_dir='fixture')
            for mode in ('model standard','dev custom','standard'):
                with patch.object(nodes,'run_dev_pipeline',return_value=(1,2,3)) as run:
                    nodes.SDMLXLTX2Sampler().sample(model,text,text,latent,model,42,mode,17,2.,.5,resolution_mode=resolution)
                self.assertEqual(run.call_args.args[-3:],(17,2.,.5) if mode=='dev custom' else (30,3.,1.))
            with self.assertRaisesRegex(ValueError,'distilled custom needs'):
                nodes.SDMLXLTX2Sampler().sample(model,text,text,latent,model,42,'distilled custom',17,2.,.5,resolution_mode=resolution)
            distilled=model|dict(pipeline_contract='native_distilled')
            with self.assertRaisesRegex(ValueError,'not dev custom'):
                nodes.SDMLXLTX2Sampler().sample(distilled,text,text,latent,distilled,42,'dev custom',17,2.,.5,resolution_mode=resolution)

    @unittest.skipIf(RELEASE_030, "Development MSR or historical unpromoted candidate contract")
    def test_fixed_recipes_do_not_require_legacy_resolution(self):
        from .. import ltx2_identity_runtime, ltx2_msr_runtime, ltx25_lab
        from ..ltx2_msr import AUTHOR
        text=dict(model_family='ltx2',text='p')
        model=dict(model_family='ltx2',pipeline_contract='dev_cfg',model_dir='fixture')
        for resolution in ('Full','Half → Full'):
            latent=dict(model_family='ltx2',best_faceid=dict(profile='character sheet'))
            with patch.object(ltx2_identity_runtime,'run_identity_pipeline',return_value=(1,2,3)) as run:
                nodes.SDMLXLTX2Sampler().sample(model,text,text,latent,model,42,'model standard',30,3.,1.,resolution_mode=resolution)
            self.assertEqual(run.call_args.args[-1],'model standard')
            latent=dict(model_family='ltx2',msr=dict(profile=AUTHOR))
            with patch.object(ltx2_msr_runtime,'run_msr_pipeline',return_value=(1,2,3)) as run:
                nodes.SDMLXLTX2Sampler().sample(model,text,text,latent,model,42,'model standard',30,3.,1.,resolution_mode=resolution)
            self.assertEqual(run.call_args.args[-1],'model standard')
            latent=dict(model_family='ltx2',pipeline_contract=nodes.KEYFRAME_PIPELINE_CONTRACT)
            with patch.object(nodes,'resolve_ltx2_keyframe_sampler_request') as validate, \
                 patch.object(nodes,'run_keyframe_pipeline',return_value=(1,2,3)) as run:
                nodes.SDMLXLTX2Sampler().sample(model,text,text,latent,model,42,'model standard',30,3.,1.,resolution_mode=resolution)
            validate.assert_called_once_with(model,'model standard');run.assert_called_once()
            with patch.object(ltx25_lab,'run_pipeline',return_value=(1,2,3)) as run:
                nodes.SDMLXLTX2Sampler().sample(model|dict(model_version='2.5'),text,text,dict(model_family='ltx2'),model,42,'dev custom',30,3.,1.,resolution_mode=resolution)
            self.assertEqual(run.call_args.args[-1],'dev custom')

    def test_new_modes_route_and_legacy_recipes_do_not_migrate(self):
        model=dict(model_family='ltx2',model_version='2.3',pipeline_contract='native_distilled',model_dir='fixture')
        text=dict(model_family='ltx2',text='test')
        latent=dict(model_family='ltx2',width=64,height=128,frames=9,frame_rate=24.)
        for resolution in ('Full','Half → Full'):
            for mode in ('standard','custom'):
                with patch.object(nodes,'run_distilled_pipeline',return_value=(1,2,3)) as run:
                    nodes.SDMLXLTX2Sampler().sample(model,text,text,latent,model,42,mode,30,3.,1.,6,2,resolution_mode=resolution)
                plan=run.call_args.kwargs['sampling']
                self.assertEqual(plan['resolution_mode'],resolution)
                self.assertEqual(len(plan['stage1_sigmas'])-1,8 if mode=='standard' else 6)
                self.assertEqual(len(plan['stage2_sigmas'])-1,3 if mode=='standard' else 2)
                self.assertTrue(plan['masked_cfgpp'])
        recipe=dict(contract=identity.CONTRACT,profile=identity.PORTRAIT_TWO_STAGE)
        with self.assertRaisesRegex(ValueError,'Legacy'):
            nodes.SDMLXLTX2Sampler().sample(model,text,text,latent|dict(best_faceid=recipe),model,42,'standard',30,3.,1.,resolution_mode='Full')
        with self.assertRaisesRegex(ValueError,'has been removed'):
            nodes.SDMLXLTX2Sampler().sample(model,text,text,latent|dict(best_faceid=recipe),model,42,'model standard',30,3.,1.)

    def test_profile_aliases_keep_canonical_recipe_and_images(self):
        model=dict(model_family='ltx2',pipeline_contract='dev_cfg',model_dir='fixture')
        text=dict(model_family='ltx2',text='ref_t2v: portrait')
        latent=dict(model_family='ltx2',width=64,height=128,frames=9,frame_rate=24.)
        with patch('folder_paths.get_full_path',return_value='fixture'),patch.object(identity,'verify_asset',return_value={'path':'fixture'}):
            for label,canonical in identity.PROFILE_LABELS.items():
                shape=(1,1024,1536,3) if canonical=='character sheet' else (1,64,64,3)
                out=identity.SDMLXLTX2BestFaceIDReferenceLab().configure(model,text,text,latent,model,torch.ones(shape),label,'fixture',42,'fixture')
                self.assertEqual(out[3]['best_faceid']['profile'],canonical)
                self.assertEqual('dynamic' in out[3]['best_faceid'],canonical!=identity.CONDITIONING_ONLY)

    def test_full_preserves_second_stage_negative_choice(self):
        plan=sampling.sampling_plan(sampling.CUSTOM,6,2,'euler','euler_ancestral_cfg_pp',resolution_mode='Full')
        self.assertTrue(sampling.needs_negative(plan))
        self.assertEqual(plan['methods'],('euler','euler_ancestral_cfg_pp'))
        self.assertEqual(len(plan['stage2_sigmas'])-1,2)

    def test_only_custom_can_disable_refinement(self):
        for resolution in ('Full', 'Half → Full'):
            for steps in (-1, True, .5, 101):
                with self.assertRaises(ValueError):
                    sampling.sampling_plan(sampling.CUSTOM,8,steps,resolution_mode=resolution)
            off=sampling.sampling_plan(sampling.CUSTOM,8,0,'euler','euler_ancestral_cfg_pp',resolution_mode=resolution)
            self.assertEqual(off['stage2_sigmas'],[0.])
            self.assertFalse(sampling.needs_negative(off))
            control=sampling.DistilledControl(off,{},42,'p','n');control.contexts=(None,)*4
            self.assertTrue(control.kwargs()['skip_refinement'])
            plan=sampling.sampling_plan('model standard',6,0,resolution_mode=resolution)
            self.assertEqual(plan['stage1_sigmas'],list(sampling.STAGE1))
            self.assertEqual(plan['stage2_sigmas'],list(sampling.STAGE2))

    def test_zero_refinement_routes_and_ignores_inactive_strength(self):
        model=dict(model_family='ltx2',model_version='2.3',pipeline_contract='native_distilled',model_dir='fixture')
        text=dict(model_family='ltx2',text='test')
        latent=dict(model_family='ltx2',width=64,height=128,frames=9,frame_rate=24.,
                    image=torch.ones(1,128,64,3),image_strength=1.)
        with patch.object(nodes,'run_distilled_pipeline',return_value=(1,2,3)) as run:
            nodes.SDMLXLTX2Sampler().sample(model,text,text,latent,model,42,'custom',30,3.,1.,
                stage2_steps=0,stage1_sampler='euler_ancestral_cfg_pp',stage2_distill_strength=.4,resolution_mode='Full')
        plan=run.call_args.kwargs['sampling']
        self.assertEqual(plan['stage2_sigmas'],[0.]);self.assertTrue(plan['masked_cfgpp'])
        self.assertIs(run.call_args.args[2]['image'],latent['image'])

    def test_full_forwards_both_distill_strengths(self):
        model=dict(model_family='ltx2',model_version='2.3',pipeline_contract='native_distilled',model_dir='fixture')
        text=dict(model_family='ltx2',text='test')
        latent=dict(model_family='ltx2',width=64,height=128,frames=9,frame_rate=24.)
        with patch(nodes.__package__+'.ltx2_distill_control.stage_model',return_value=model) as stage_model, \
             patch.object(nodes,'run_distilled_pipeline',return_value=(1,2,3)):
            nodes.SDMLXLTX2Sampler().sample(model,text,text,latent,model,42,'custom',30,3.,1.,
                stage1_distill_strength=.7,stage2_distill_strength=.4,resolution_mode='Full')
        self.assertEqual(stage_model.call_args.args[-2:],(.7,.4))

    @unittest.skipIf(RELEASE_030, "Development MSR or historical unpromoted candidate contract")
    def test_unified_does_not_bypass_msr_adapter_admission(self):
        from ..ltx2_msr import CONTRACT
        model=dict(model_family='ltx2',model_version='2.3',pipeline_contract='native_distilled',
                   loras=[dict(required_conditioning=CONTRACT)])
        handle=dict(model_family='ltx2')
        with self.assertRaisesRegex(ValueError,'MSR'):
            nodes.SDMLXLTX2Sampler().sample(model,handle,handle,handle,model,42,'standard',30,3.,1.,resolution_mode='Full')

    def test_cache_resolution_separates_full_from_half(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'transformer';path.touch()
            model=dict(model_dir=temp,transformer=str(path))
            recipe=dict(profile=identity.CONDITIONING_ONLY,reference=torch.ones(1,8,8,3))
            args=(model,temp,recipe,'p','n',64,128,24.)
            half=sessions.session_key(*args)
            full=sessions.session_key(model,temp,recipe|dict(sampling_resolution='Full'),*args[3:])
            explicit=sessions.session_key(model,temp,recipe|dict(sampling_resolution='Half → Full'),*args[3:])
            self.assertNotEqual(half,full);self.assertEqual(half,explicit)


@unittest.skipUnless(importlib.util.find_spec('mlx_arsenal'),'native gates require M5 mlx_arsenal')
class NativeUnifiedTests(unittest.TestCase):
    def setUp(self):
        from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime
        activate_vendored_ltx2_runtime()

    def test_zero_refinement_returns_clean_stage1_without_second_noise_or_wrapper(self):
        from ltx_pipelines_mlx import distilled
        from ltx_pipelines_mlx.distilled import DistilledPipeline
        class Model:
            def __call__(self,video_latent,audio_latent,**kw): return video_latent*.1,audio_latent*.2
        for full in (False,True):
            for low_memory in (False,True):
                with self.subTest(full=full,low_memory=low_memory), tempfile.TemporaryDirectory() as temp:
                    pipe=DistilledPipeline(temp,low_memory=low_memory);pipe.dit=Model()
                    pipe.vae_encoder=SimpleNamespace(normalize_latent=lambda x:x,denormalize_latent=lambda x:x)
                    pipe._load_vae_encoder=lambda:None
                    upsampled=[]
                    def upscale(x):
                        upsampled.append(x)
                        return mx.repeat(mx.repeat(x,2,axis=3),2,axis=4)
                    pipe.upsampler=None if full else upscale
                    pipe._load_upsampler=lambda:self.fail('Unexpected upscaler load')
                    pipe._pre_denoise_flush=lambda *a:None
                    plan=sampling.sampling_plan(sampling.CUSTOM,8,0,resolution_mode='Full' if full else 'Half → Full')
                    control=sampling.DistilledControl(plan,{},42,'p','n')
                    control.contexts=(mx.ones((1,2,4)),mx.ones((1,2,4)),None,None)
                    stages=[];first=[]
                    def stage1(**kw):
                        output=control.denoise(1,**kw);first.append(output);return output
                    kwargs=control.kwargs() | dict(stage1_denoise=stage1,
                        stage_model_fn=lambda m,s:(stages.append(s) or m),
                        stage2_denoise=lambda **kw:self.fail('Stage2 denoiser called'))
                    with patch.object(distilled,'create_noised_state',wraps=distilled.create_noised_state) as noising:
                        video,audio=pipe.generate_two_stage('p',height=64,width=128,num_frames=9,frame_rate=24.,
                            full_resolution=full,**kwargs)
                    self.assertEqual(stages,[1]);self.assertEqual(control.calls,[8,0])
                    self.assertEqual(noising.call_count,2)  # initial video+audio ONLY
                    expected=pipe.video_patchifier.unpatchify(first[0].video_latent,(2,2 if full else 1,4 if full else 2))
                    if not full:expected=mx.repeat(mx.repeat(expected,2,axis=3),2,axis=4)
                    np.testing.assert_array_equal(np.asarray(video.astype(mx.float32)),np.asarray(expected.astype(mx.float32)))
                    np.testing.assert_array_equal(np.asarray(audio.astype(mx.float32)),np.asarray(pipe.audio_patchifier.unpatchify(first[0].audio_latent).astype(mx.float32)))
                    self.assertEqual(len(upsampled),0 if full else 1)

    def test_full_native_runs_both_full_stages_and_skips_upscaler(self):
        from ltx_pipelines_mlx.distilled import DistilledPipeline
        class Model:
            def __call__(self,video_latent,audio_latent,**kw): return video_latent*.1,audio_latent*.2
        with tempfile.TemporaryDirectory() as temp:
            pipe=DistilledPipeline(temp,low_memory=False)
            pipe.dit=Model()
            pipe.vae_encoder=SimpleNamespace()
            pipe._load_vae_encoder=lambda:None
            pipe._load_upsampler=lambda: self.fail('Full must not load upscaler')
            pipe._load_text_encoder=lambda:None
            pipe._encode_text=lambda p:(mx.ones((1,2,4)),mx.ones((1,2,4)))
            pipe._pre_denoise_flush=lambda *a:None
            stages=[]
            out=pipe.generate_two_stage('p',height=64,width=128,num_frames=9,frame_rate=24.,
                full_resolution=True,stage_model_fn=lambda m,s:(stages.append(s) or m))
            self.assertEqual(stages,[1,2]);self.assertEqual(out[0].shape,(1,128,2,2,4))
            self.assertIsNone(pipe.upsampler)
            loads=[]
            pipe._load_upsampler=lambda:loads.append(True)
            pipe.load()
            self.assertEqual(loads,[True])

    def test_full_prepares_faceid_once_at_output_geometry(self):
        from ltx_pipelines_mlx.distilled import DistilledPipeline
        shapes=[]
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        pipe=DistilledPipeline(temp.name,low_memory=False)
        pipe._load_text_encoder=lambda:None
        pipe._encode_text=lambda p:(mx.ones(1),mx.ones(1))
        pipe._load_vae_encoder=lambda:None
        def encode(pixels):
            shapes.append(pixels.shape)
            return mx.zeros((1,128,1,pixels.shape[-2]//32,pixels.shape[-1]//32))
        pipe.vae_encoder=SimpleNamespace(encode=encode)
        latent=dict(width=128,height=64,frame_rate=24.,best_faceid=dict(reference=torch.ones(1,96,128,3)))
        plan=sampling.sampling_plan('model standard',resolution_mode='Full')
        control=sampling.DistilledControl(plan,latent,42,'p','n');control.prepare(pipe)
        self.assertEqual(shapes,[(1,3,1,64,128)])
        self.assertIs(control.refs[0],control.refs[1])
        self.assertEqual(control.refs[0][0].shape,(1,8,128))

    def test_full_refinement_renoises_video_and_audio_and_honors_two_steps(self):
        from ltx_pipelines_mlx.distilled import DistilledPipeline
        class Model:
            def __call__(self,video_latent,audio_latent,**kw): return video_latent*.1,audio_latent*.2
        for low_memory in (False,True):
            for steps in (2,3):
                with self.subTest(low_memory=low_memory,steps=steps), tempfile.TemporaryDirectory() as temp:
                    pipe=DistilledPipeline(temp,low_memory=low_memory)
                    pipe.dit=Model();pipe.vae_encoder=SimpleNamespace()
                    pipe._load_vae_encoder=lambda:None
                    pipe._load_upsampler=lambda:self.fail('Full loaded a spatial upscaler')
                    pipe._pre_denoise_flush=lambda *a:None
                    plan=sampling.sampling_plan(sampling.CUSTOM,8,steps,resolution_mode='Full')
                    control=sampling.DistilledControl(plan,{},42,'p','n')
                    control.contexts=(mx.ones((1,2,4)),mx.ones((1,2,4)),None,None)
                    first=[]
                    def stage1(**kw):
                        out=control.denoise(1,**kw);first.append(out);return out
                    def stage2(**kw):
                        self.assertEqual(kw['sigmas'],plan['stage2_sigmas'])
                        sigma=plan['stage2_sigmas'][0]
                        for name in ('video','audio'):
                            state=kw[name+'_state'];clean=getattr(first[0],name+'_latent')
                            np.testing.assert_array_equal(np.asarray(state.clean_latent.view(mx.uint8)),
                                                          np.asarray(clean.view(mx.uint8)))
                            mx.random.seed(44)
                            noise=mx.random.normal(clean.shape).astype(mx.bfloat16 if name=='video' else clean.dtype)
                            scale=sigma if name=='video' else mx.ones((*clean.shape[:2],1),dtype=mx.bfloat16)*sigma
                            expected=noise*scale+clean*(1-scale)
                            np.testing.assert_array_equal(np.asarray(state.latent.view(mx.uint8)),
                                                          np.asarray(expected.view(mx.uint8)))
                        return control.denoise(2,**kw)
                    kwargs=control.kwargs() | dict(stage1_denoise=stage1,stage2_denoise=stage2)
                    video,audio=pipe.generate_two_stage('p',height=64,width=128,num_frames=9,frame_rate=24.,
                        full_resolution=True,seed=42,**kwargs)
                    mx.eval(video,audio)
                    self.assertEqual(control.calls,[8,steps])
                    self.assertEqual(video.shape,(1,128,2,2,4))

    def test_masked_cfgpp_matches_comfy_wrapper_and_keeps_times(self):
        from ltx_core_mlx.conditioning.types.latent_cond import LatentState
        source=Path(os.environ['COMFYUI_ROOT'])/'comfy/k_diffusion/sampling.py'
        tree=ast.parse(source.read_text());tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('sample_euler_ancestral_cfg_pp','get_ancestral_step')]
        for n in tree.body:n.decorator_list=[]
        ns=dict(torch=torch,partial=partial,trange=lambda n,**kw:range(n),sigma_to_half_log_snr=lambda s,**kw:-s.logit(),
            to_d=lambda x,s,d:(x-d)/s,comfy=SimpleNamespace(model_patcher=SimpleNamespace(set_model_options_post_cfg_function=lambda o,fn,**kw:{'post':fn})))
        exec(compile(tree,str(source),'exec'),ns)
        for strength in (0.,.5,1.):
            x=torch.tensor([[[.1,-.4],[.3,.8]]]);clean=torch.full_like(x,.75)
            mask=torch.tensor([[[1-strength],[1.]]])
            class Ref:
                inner_model=SimpleNamespace(model_patcher=SimpleNamespace(get_model_object=lambda _:SimpleNamespace(noise_scale=1.)))
                def __call__(self,value,s,**kwargs):
                    inp=value*mask+clean*(1-mask)
                    p,n=inp*.17+.12,inp*-.21+.3
                    kwargs['model_options']['post']({'denoised':p,'uncond_denoised':n})
                    return p*mask+clean*(1-mask)
            expected=ns['sample_euler_ancestral_cfg_pp'](Ref(),x.clone(),torch.tensor(sampling.STAGE1),noise_sampler=lambda *a:torch.full_like(x,.23))
            state=LatentState(mx.array(x.numpy()),mx.array(clean.numpy()),mx.array(mask.numpy()),mx.zeros((1,2,3)))
            seen=[]
            def model(video_latent,audio_latent,video_text_embeds,**kw):
                seen.append(kw)
                return (video_latent*.17+.12,audio_latent*.17+.12) if float(video_text_embeds.item())==1 else (video_latent*-.21+.3,audio_latent*-.21+.3)
            plan=sampling.sampling_plan(sampling.CUSTOM,stage1_sampler='euler_ancestral_cfg_pp',resolution_mode='Full')
            control=sampling.DistilledControl(plan,{},42,'p','n');control.contexts=tuple(mx.array(v) for v in (1.,1.,2.,2.))
            with patch.object(mx.random,'normal',side_effect=lambda shape,**kw:mx.full(shape,.23)):
                actual=control.denoise(1,model=model,video_state=state,audio_state=state,
                    video_text_embeds=control.contexts[0],audio_text_embeds=control.contexts[1],sigmas=list(sampling.STAGE1))
            np.testing.assert_allclose(np.asarray(actual.video_latent),expected.numpy(),rtol=3e-6,atol=3e-6)
            if strength:
                np.testing.assert_array_equal(np.asarray(seen[0]['video_timesteps']),mask.numpy()[...,0])
            if strength==1:
                np.testing.assert_array_equal(np.asarray(actual.video_latent[:,:1]),clean.numpy()[:,:1])

    def test_full_pipeline_combines_start_frame_and_faceid_with_both_samplers(self, reference_frames=1, stage2_steps=3, use_start=True, transient=False):
        from ltx_pipelines_mlx.distilled import DistilledPipeline
        from ltx_core_mlx.conditioning.types.latent_cond import VideoConditionByLatentIndex
        from ltx_pipelines_mlx.utils.args import ImageConditioningInput
        class Model:
            def __init__(self):self.times=[]
            def _compute_rope_freqs(self,p):return mx.ones((1,1,p.shape[1],4)),mx.zeros((1,1,p.shape[1],4)),"split"
            def __call__(self,video_latent,audio_latent,**kw):
                self.times.append(kw['video_timesteps'])
                return video_latent*.1,audio_latent*.2
        with tempfile.TemporaryDirectory() as temp:
            for method in sampling.METHODS:
                pipe=DistilledPipeline(temp,low_memory=False);pipe.dit=Model()
                pipe.vae_encoder=SimpleNamespace();pipe._load_vae_encoder=lambda:None
                if transient:
                    from .. import ltx2_runtime as runtime
                    base=Path(temp)/'base';base.touch()
                    with patch.object(runtime,'_transient_dmd_upscaler_dir',return_value=Path(temp)):
                        runtime._install_transient_dmd_loader(pipe,dict(transformer=str(base)))
                pipe._pre_denoise_flush=lambda *a:None
                plan=sampling.sampling_plan(sampling.CUSTOM,stage2_steps=stage2_steps,stage1_sampler=method,stage2_sampler=method,resolution_mode='Full')
                control=sampling.DistilledControl(plan,{},42,'p','n')
                control.contexts=tuple(mx.ones((1,2,4))*v for v in (1,1,-1,-1))
                ref=(mx.full((1,8*reference_frames,128),.2),mx.zeros((1,8*reference_frames,3)))
                control.refs=[ref,ref]
                def conditioning(images,**kw):
                    self.assertEqual((kw['enc_h'],kw['enc_w']),(64,128))
                    return [VideoConditionByLatentIndex([0],mx.full((1,8,128),.75),1.)]
                with patch('ltx_pipelines_mlx.utils._orchestration.combined_image_conditionings',side_effect=conditioning) as encode:
                    video,_=pipe.generate_two_stage('p',height=64,width=128,num_frames=9,frame_rate=24.,
                        full_resolution=True,images=[ImageConditioningInput(path='unused',frame_idx=0,strength=1.)] if use_start else None,**control.kwargs())
                self.assertEqual(encode.call_count,1 if use_start else 0)
                if use_start:
                    np.testing.assert_array_equal(np.asarray(video[:,:,0].astype(mx.float32)),np.full((1,128,2,4),.75))
                np.testing.assert_array_equal(np.asarray(pipe.dit.times[0].astype(mx.float32)),
                                              [[0. if use_start else 1.]*8+[1.]*8+[0.]*(8*reference_frames)])
                self.assertEqual(control.calls,[8,3 if stage2_steps else 0] if method=='euler' else [14,5 if stage2_steps else 0])
                # Reference tokens stay clean in refinement, not just stage 1.
                np.testing.assert_array_equal(np.asarray(pipe.dit.times[-1][:,-8*reference_frames:].astype(mx.float32)),
                                              np.zeros((1,8*reference_frames)))

    def test_full_i2v_with_two_faceid_references_preserves_start_frame_and_calls(self):
        self.test_full_pipeline_combines_start_frame_and_faceid_with_both_samplers(reference_frames=2)

    def test_author_recipe_controls_accept_start_frame_with_stage2_off(self):
        for references in (1,2):
            self.test_full_pipeline_combines_start_frame_and_faceid_with_both_samplers(
                reference_frames=references,stage2_steps=0)

    def test_portrait_only_recipe_does_not_create_a_start_frame_constraint(self):
        self.test_full_pipeline_combines_start_frame_and_faceid_with_both_samplers(
            stage2_steps=0,use_start=False)

    def test_transient_loader_full_faceid_with_and_without_start_frame(self):
        for use_start in (False,True):
            for stage2 in (0,3):
                self.test_full_pipeline_combines_start_frame_and_faceid_with_both_samplers(
                    stage2_steps=stage2,use_start=use_start,transient=True)
