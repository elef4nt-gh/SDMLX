"""Small reference gates. Never loads a base checkpoint or starts Comfy."""
import ast
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
import unittest
from unittest.mock import patch
import numpy as np
import torch
import mlx.core as mx

from .release_scope import RELEASE_030

if RELEASE_030:
    raise unittest.SkipTest("Development-only module: ltx_msr")

from .. import ltx2_msr as msr
from .. import ltx2_msr_preprocess as prep
from .. import ltx2_runtime as rt
from .. import ltx2_nodes as nodes
from .. import ltx2_identity_session as sessions
from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime
activate_vendored_ltx2_runtime()
from ..ltx2_msr_math import flow_ancestral_step,nag_mix,MSRVelocity,nag_attention,NAGAttention

# Keep the author snapshots in the project, independently of the original
# external handoff folder. Installed-source gates may still provide an override.
DEFAULT_PREP = Path(__file__).resolve().parents[2] / 'lab_archive' / 'integration-prep' / 'Licon-MSR-V2-2026-10-08'
REF = Path(os.environ.get('SDMLX_MSR_PREP', DEFAULT_PREP)) / 'reference'


def reference_functions(path, names, scope):
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef,ast.ClassDef)) and n.name in names]
    exec(compile(tree,str(path),'exec'),scope)
    return scope


class MSRTests(unittest.TestCase):
    def test_optional_blank_background_is_exact_white_input_and_toggle_wins(self):
        create=prep.LiconMSR().create_video
        white=torch.ones(1,64,32,3)
        black=torch.zeros_like(white)
        for count in prep.LiconMSR.FRAME_COUNTS:
            for n in range(5):
                subjects={str(i+1):torch.full((1,32,32,3),i*.2) for i in range(n)}
                expected=create(32,64,count,background=white,**subjects)[0]
                actual=create(32,64,count,use_transparent_background=True,**subjects)[0]
                self.assertTrue(torch.equal(expected,actual))
                connected=create(32,64,count,background=black,use_transparent_background=True,**subjects)[0]
                self.assertTrue(torch.equal(expected,connected))
        self.assertTrue(torch.equal(create(32,64,17,background=black)[0],
            create(32,64,17,background=black,use_transparent_background=False)[0]))
        self.assertFalse(bool(create(32,64,17,background=black,use_transparent_background=False)[0].any()))
        # ON must not inspect or preprocess the ignored background value.
        with patch.object(prep.LiconMSR,'_prepare_image',side_effect=AssertionError('ignored background')):
            self.assertTrue(bool(create(32,64,17,background=object(),use_transparent_background=True)[0].all()))
        with self.assertRaisesRegex(ValueError,'background input is required'):
            create(32,64,17)
        with self.assertRaisesRegex(ValueError,'background input is required'):
            create(32,64,17,use_transparent_background=False)
        fields=prep.LiconMSR.INPUT_TYPES()
        self.assertFalse(fields['optional']['use_transparent_background'][1]['default'])
        self.assertEqual(list(fields['required']),['width','height','frame_count'])

    def tearDown(self):
        sessions.release()

    def test_hybrid_arcface_widget_defaults_and_original_portrait(self):
        from .. import ltx2_identity_projector as projector
        handle=dict(model_family='ltx2',model_dir='fixture',pipeline_contract='native_distilled')
        latent=handle|dict(width=64,height=128,frames=17,frame_rate=24.)
        text=handle|dict(text='images')
        face=torch.ones(1,40,50,3)
        args=(handle,text,text,latent,handle,torch.zeros(17,32,32,3),'action')
        configure=msr.SDMLXLTX2MSRReferenceLab().configure
        descriptor=dict(path='projector',strength=1.)
        with patch.object(msr,'validate'),patch.object(projector,'describe',return_value=descriptor) as describe:
            out=configure(*args,profile=msr.SINGLE_FACEID,faceid_reference=face,identity_projector='projector')
            describe.assert_called_once_with('projector',1.,'auto_adjust','portrait')
        recipe=out[3]['msr']
        self.assertIs(recipe['faceid_reference'],recipe['arcface_reference'])
        self.assertEqual(recipe['arcface_reference'].shape,(1,40,50,3))
        face.zero_();self.assertTrue(bool(recipe['arcface_reference'].all()))
        with patch.object(msr,'validate'),patch.object(projector,'recognition_assets',side_effect=AssertionError('must not access')):
            for name,mode in (('None','auto_adjust'),('missing-file','disable')):
                off=configure(*args,profile=msr.SINGLE_FACEID,faceid_reference=face,
                              identity_projector=name,arcface_mode=mode)
                self.assertNotIn('projector',off[3]['msr']);self.assertNotIn('arcface_reference',off[3]['msr'])
            for profile in (msr.AUTHOR,msr.CONDITIONING_ONLY):
                with self.assertRaisesRegex(ValueError,'ArcFace requires'):
                    configure(*args,profile=profile,identity_projector='projector')
        with patch('folder_paths.get_filename_list',return_value=[]):
            fields=msr.SDMLXLTX2MSRReferenceLab.INPUT_TYPES()['optional']
        self.assertEqual(list(fields),['profile','faceid_reference','identity_projector','id_strength','arcface_mode','faceid_reference_2','nag_enabled'])
        self.assertIs(fields['nag_enabled'][1]['default'],True)
        self.assertEqual(fields['identity_projector'][1]['default'],'None')
        with patch.object(projector,'describe',return_value=descriptor) as describe:
            change=msr.SDMLXLTX2MSRReferenceLab.IS_CHANGED(msr.SINGLE_FACEID,'projector')
            self.assertEqual(change,(msr.SINGLE_FACEID,descriptor))
            describe.reset_mock()
            self.assertEqual(msr.SDMLXLTX2MSRReferenceLab.IS_CHANGED(msr.SINGLE_FACEID,'missing',arcface_mode='disable'),msr.SINGLE_FACEID)
            describe.assert_not_called()
        with patch.object(projector,'describe',side_effect=ValueError('changed')):
            import math
            self.assertTrue(math.isnan(msr.SDMLXLTX2MSRReferenceLab.IS_CHANGED(msr.SINGLE_FACEID,'projector')))

    def test_hybrid_admission_is_explicit_and_portrait_only(self):
        from .. import ltx2_identity as identity
        from ..ltx2_identity_runtime import FACE_SHA256
        handle=dict(model_family='ltx2',model_dir='fixture',pipeline_contract='native_distilled')
        latent=handle|dict(width=64,height=128,frames=17,frame_rate=24.)
        text=handle|dict(text='images')
        face=torch.ones(1,40,40,3)
        entries=[dict(required_conditioning=msr.CONTRACT,path='msr',pair_count=480),
                 dict(required_conditioning=identity.CONTRACT,path='portrait')]
        model=handle|dict(loras=entries)
        reference=torch.zeros(17,32,32,3)
        configure=msr.SDMLXLTX2MSRReferenceLab().configure
        with patch.object(msr,'weight_requirement',return_value=msr.CONTRACT), \
             patch(msr.__package__+'.ltx2_contract.runtime_lora_paths'), \
             patch.object(identity,'verify_asset') as asset:
            out=configure(model,text,text,latent,handle,reference,'action',msr.SINGLE_FACEID,face)
            asset.assert_called_with('portrait',FACE_SHA256['portrait'])
            self.assertEqual(out[1]['text'],'ref_t2v: images action')
            self.assertNotIn('best_faceid',out[3]);self.assertNotIn('best_faceid_contract',out[0])
            self.assertNotIn('msr_faceid_contract',model)
            face.zero_();self.assertTrue(bool(out[3]['msr']['faceid_reference'].all()))
            with patch.object(nodes,'run_distilled_pipeline',return_value=(1,2,3)) as run:
                nodes.SDMLXLTX2Sampler().sample(*out,handle,42,'distilled custom',30,3.,1.,7,2)
                self.assertEqual(len(run.call_args.kwargs['sampling']['stage1_sigmas']),8)
            for bad in (None,torch.zeros(2,40,40,3),torch.full_like(face,float('nan'))):
                with self.assertRaisesRegex(ValueError,'one finite RGB portrait'):
                    configure(model,text,text,latent,handle,reference,'action',msr.SINGLE_FACEID,bad)
            with self.assertRaisesRegex(ValueError,'exactly one'):
                configure(handle|dict(loras=entries[:1]),text,text,latent,handle,reference,'action',msr.SINGLE_FACEID,face)
            with self.assertRaisesRegex(ValueError,'other specialized'):
                configure(model,text,text,latent,handle,reference,'action',msr.CONDITIONING_ONLY)
            with self.assertRaisesRegex(ValueError,'explicit single-person'):
                msr.validate(out[0],out[3]|dict(msr=out[3]['msr']|dict(profile=msr.CONDITIONING_ONLY)),handle)
            with self.assertRaisesRegex(ValueError,'native LTX'):
                configure(model|dict(pipeline_contract='dev_cfg'),text,text,latent,handle,reference,'action',msr.SINGLE_FACEID,face)
            with patch.object(identity,'verify_asset',side_effect=ValueError('wrong portrait digest')):
                with self.assertRaisesRegex(ValueError,'portrait digest'):
                    configure(model,text,text,latent,handle,reference,'action',msr.SINGLE_FACEID,face)

    def test_hybrid_token_ranges_times_rope_and_exception_restore(self):
        from ..ltx2_sampling import FaceIDVelocity
        from ..ltx2_identity_math import rotate_reference_rope
        class Model:
            fail=False
            def _compute_rope_freqs(self,positions):
                return mx.ones((1,2,positions.shape[1],4)),mx.zeros((1,2,positions.shape[1],4)),'split'
            def __call__(self,video_latent,audio_latent,timestep,**kw):
                self.inputs=(video_latent,kw)
                self.video_pe=self._compute_rope_freqs(kw['video_positions'])
                self.audio_pe=self._compute_rope_freqs(kw['audio_positions'])
                if self.fail: raise RuntimeError('cancel')
                return video_latent+1,audio_latent+2
        base=Model()
        gen=mx.zeros((1,4,8));audio=mx.zeros((1,3,8))
        face=mx.ones((1,2,8))*9;guide=mx.ones((1,6,8))*7
        wrapper=MSRVelocity(FaceIDVelocity(base,face,mx.ones((1,2,3))*3),guide,mx.ones((1,6,3))*2)
        kw=dict(video_positions=mx.ones((1,4,3)),audio_positions=mx.ones((1,3,1)))
        v,a=wrapper(gen,audio,mx.array([.5]),**kw)
        self.assertEqual(v.shape,gen.shape);self.assertEqual(a.shape,audio.shape)
        np.testing.assert_array_equal(np.asarray(base.inputs[0]),np.asarray(mx.concatenate((gen,guide,face),axis=1)))
        np.testing.assert_array_equal(np.asarray(base.inputs[1]['video_timesteps']),[[.5]*4+[0]*8])
        expected=rotate_reference_rope(base._compute_rope_freqs(mx.zeros((1,12,3))),10,2)
        for got,want in zip(base.video_pe[:2],expected[:2]):
            np.testing.assert_array_equal(np.asarray(got),np.asarray(want))
        np.testing.assert_array_equal(np.asarray(base.audio_pe[0]),np.ones((1,2,3,4)))
        self.assertNotIn('_compute_rope_freqs',vars(base))
        base.fail=True
        with self.assertRaisesRegex(RuntimeError,'cancel'): wrapper(gen,audio,mx.array([.5]),**kw)
        self.assertNotIn('_compute_rope_freqs',vars(base))

    def test_native_faceid_runtime_admission_requires_hybrid_marker(self):
        import tempfile
        from ..ltx2_contract import runtime_lora_paths
        from ..ltx2_identity import CONTRACT as FACE
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'fixture';path.write_bytes(b'header-checked-before-runtime')
            stat=path.stat()
            entry=dict(path=str(path),kind='standard_video',strength=.5,
                       required_conditioning=FACE,file_identity=dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns))
            base=dict(model_family='ltx2',pipeline_contract='native_distilled',loras=[entry],
                      best_faceid_contract=FACE)
            with self.assertRaisesRegex(ValueError,'Best-FaceID Reference'): runtime_lora_paths(base)
            hybrid=base|dict(msr_contract=msr.CONTRACT,msr_faceid_contract=msr.HYBRID_CONTRACT)
            hybrid.pop('best_faceid_contract')
            self.assertEqual(runtime_lora_paths(hybrid),[(str(path.resolve()),.5)])
            for override in (dict(model_version='2.5'),dict(runtime_dmd={'path':'dmd'}),
                             dict(msr_contract=None),dict(msr_faceid_contract=None)):
                with self.assertRaisesRegex(ValueError,'Best-FaceID Reference'): runtime_lora_paths(hybrid|override)

    def test_hybrid_native_pipeline_both_guides_cold_warm_and_cleanup(self):
        self.test_shared_native_pipeline_both_reference_sizes_nag_reuse_and_cleanup(hybrid=True)

    def test_hybrid_arcface_native_pipeline_encodes_nag_negatives_once(self):
        self.test_shared_native_pipeline_both_reference_sizes_nag_reuse_and_cleanup(hybrid=True,arcface=True)

    def test_shared_profile_admission_dispatch_and_legacy_default(self):
        from .. import ltx2_sampling as sampling
        handle=dict(model_family='ltx2',model_dir='fixture',pipeline_contract='native_distilled')
        latent=handle|dict(width=64,height=128,frames=17,frame_rate=24.)
        text=handle|dict(text='images')
        reference=torch.zeros(17,32,32,3)
        with patch.object(msr,'weight_requirement',return_value=msr.CONTRACT), \
             patch(msr.__package__ + '.ltx2_contract.runtime_lora_paths'):
            model=handle|dict(loras=[dict(required_conditioning=msr.CONTRACT,path='fixture',pair_count=480)])
            shared=msr.SDMLXLTX2MSRReferenceLab().configure(model,text,text,latent,handle,reference,'action',msr.CONDITIONING_ONLY)
            legacy=msr.SDMLXLTX2MSRReferenceLab().configure(model,text,text,latent,handle,reference,'action')
            self.assertEqual(legacy[3]['msr']['profile'],msr.AUTHOR)
            for profile,expected in ((msr.AUTHOR,legacy),(msr.CONDITIONING_ONLY,shared)):
                # Even malformed inactive values must not be inspected. The
                # graph may keep a portrait cable when switching MSR profiles.
                for unused in (torch.ones(1,40,40,3),object()):
                    actual=msr.SDMLXLTX2MSRReferenceLab().configure(
                        model,text,text,latent,handle,reference,'action',profile,unused)
                    self.assertEqual(actual,expected)
                    self.assertNotIn('faceid_reference',actual[3]['msr'])
            with self.assertRaisesRegex(ValueError,'divisible by64'):
                msr.SDMLXLTX2MSRReferenceLab().configure(model,text,text,latent|dict(requested_height=144),handle,reference,'action',msr.CONDITIONING_ONLY)
            with patch.object(nodes,'run_distilled_pipeline',return_value=(1,2,3)) as run:
                nodes.SDMLXLTX2Sampler().sample(*shared,handle,42,sampling.CUSTOM,30,3.,1.,10,2)
                self.assertEqual(len(run.call_args.kwargs['sampling']['stage1_sigmas']),11)
                self.assertEqual(len(run.call_args.kwargs['sampling']['stage2_sigmas']),3)
                for resolution in ('Full','Half → Full'):
                    for mode in ('standard','custom'):
                        nodes.SDMLXLTX2Sampler().sample(*shared,handle,42,mode,30,3.,1.,6,2,
                                                      resolution_mode=resolution)
                        plan=run.call_args.kwargs['sampling']
                        self.assertEqual(plan['resolution_mode'],resolution)
                        self.assertEqual(len(plan['stage1_sigmas'])-1,8 if mode=='standard' else 6)
                    with patch(msr.__package__+'.ltx2_msr_runtime.run_msr_pipeline',return_value=(1,2,3)) as author:
                        nodes.SDMLXLTX2Sampler().sample(*legacy,handle,42,'standard',30,3.,1.,resolution_mode=resolution)
                    self.assertEqual(author.call_args.args[-1],'model standard')
                    nodes.SDMLXLTX2Sampler().sample(*shared,handle,42,'custom',30,3.,1.,6,2,
                                                  'euler_ancestral_cfg_pp','euler',resolution_mode=resolution)
                    self.assertEqual(run.call_args.kwargs['sampling']['methods'],
                                     ('euler_ancestral_cfg_pp','euler'))
                    invalid=shared[0]|dict(msr_contract=None)
                    with self.assertRaisesRegex(ValueError,'BOTH model and latent'):
                        nodes.SDMLXLTX2Sampler().sample(invalid,*shared[1:],handle,42,'standard',30,3.,1.,resolution_mode=resolution)
            plan=sampling.sampling_plan(sampling.CUSTOM,8,3,'euler_ancestral_cfg_pp','euler')
            with patch.object(rt,'resolve_gemma_model_id',return_value='fixture'), \
                 patch.object(rt,'validate_runtime_versions',side_effect=AssertionError('must not load')):
                with self.assertRaisesRegex(AssertionError,'must not load'):
                    rt.run_distilled_pipeline(shared[0],shared[1],shared[3],handle,42,negative=shared[2],sampling=plan)
            with self.assertRaisesRegex(ValueError,'one-stage8'):
                msr.validate(legacy[0],legacy[3],handle,sampling.CUSTOM)

    @unittest.skipUnless(importlib.util.find_spec('mlx_arsenal'), 'Requires declared MLX Arsenal runtime dependency')
    def test_shared_native_pipeline_both_reference_sizes_nag_reuse_and_cleanup(self, hybrid=False, arcface=False, resolution=None, second=False, methods=None, recipe_mode='model standard', nag_enabled=None):
        import tempfile
        from unittest.mock import Mock
        from .. import ltx2_identity_projector as projector
        from .. import ltx2_sampling as sampling
        from ..ltx2_msr_runtime import MSRControl
        from ltx_pipelines_mlx import DistilledPipeline
        from ltx_core_mlx.model.transformer.model import LTXModel,LTXModelConfig
        mx.random.seed(42)
        dit=LTXModel(LTXModelConfig(num_layers=1,video_dim=64,audio_dim=32,video_num_heads=2,
            video_head_dim=32,audio_num_heads=2,audio_head_dim=16,av_cross_num_heads=2,av_cross_head_dim=16))
        encoded=[]
        def encode(px):
            encoded.append(tuple(px.shape))
            return mx.ones((1,128,(px.shape[2]-1)//8+1,px.shape[3]//32,px.shape[4]//32))*.1
        codec=SimpleNamespace(encode=encode,denormalize_latent=lambda x:x,normalize_latent=lambda x:x)
        plan=sampling.sampling_plan(recipe_mode,resolution_mode=resolution)
        if methods:
            plan=sampling.sampling_plan(sampling.CUSTOM,8,3,*methods,resolution_mode=resolution)
        full=resolution=='Full'
        latent=dict(width=64,height=128,frames=17,frame_rate=24.,msr=dict(reference=torch.ones(17,80,96,3)))
        if nag_enabled is not None: latent['msr']['nag_enabled']=nag_enabled
        if hybrid: latent['msr']['faceid_reference']=torch.ones(1,60,50,3)*.5
        if second: latent['msr']['faceid_reference_2']=torch.ones(1,50,40,3)*.25
        if arcface: latent['msr']['projector']={'fixture':True}
        contexts=(mx.ones((1,4,64)),mx.ones((1,4,32)),mx.zeros((1,4,64)),mx.zeros((1,4,32)))
        pos_id=mx.ones((1,4,4096));neg_id=mx.ones((1,4,4096))*.25
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(projector,'prepare_tokens',return_value=(pos_id,neg_id)) as project_tokens:
            pipe=DistilledPipeline(temp,low_memory=False)
            pipe.dit=dit;pipe.vae_encoder=codec
            pipe._load_vae_encoder=lambda:None
            pipe.image_conditioner.free=lambda:None
            pipe._encode_text_with_negative=lambda *a:contexts
            encoder=Mock(side_effect=[contexts[:2],contexts[2:]])
            if arcface:
                pipe._load_text_encoder=lambda:None
                pipe.prompt_encoder.encode=encoder
            pipe.load=lambda **kw:None
            def upscale(x):
                self.assertFalse(full, 'Full must not call the upscaler')
                return mx.repeat(mx.repeat(x,2,axis=-1),2,axis=-2)
            pipe.upsampler=upscale
            pipe._pre_denoise_flush=lambda *a:None
            control=MSRControl(plan,latent,42,'p','n')
            control.prepare(pipe)
            expected=[(1,3,17,64,32),(1,3,17,128,64)]
            if hybrid: expected=[expected[0],(1,3,1,64,32),expected[1],(1,3,1,128,64)]
            if second: expected=[expected[0],expected[1],expected[1],expected[2],expected[3],expected[3]]
            if full: expected=expected[len(expected)//2:]
            self.assertEqual(encoded,expected)
            self.assertEqual([r[0].shape[1] for r in control.refs],[24,24] if full else [6,24])
            if hybrid:
                counts=[8,8] if full else [2,8]
                self.assertEqual([r[0].shape[1] for r in control.faceid_refs],[n*(2 if second else 1) for n in counts])
            if full:
                self.assertIs(control.refs[0],control.refs[1])
                if hybrid: self.assertIs(control.faceid_refs[0],control.faceid_refs[1])
            kw=dict(prompt='p',height=128,width=64,num_frames=17,frame_rate=24.,seed=42)
            if full: kw['full_resolution']=True
            with patch.object(control,'prediction_context',wraps=control.prediction_context) as branch:
                cold=pipe.generate_two_stage(**kw,**control.kwargs())
            negatives=sum(call.kwargs['negative'] for call in branch.call_args_list)
            self.assertEqual(negatives,(6 if plan['methods'][0]!='euler' else 0)+
                                      (2 if plan['methods'][1]!='euler' else 0))
            self.assertEqual(control.calls,[14 if plan['methods'][0]!='euler' else 8,
                                            5 if plan['methods'][1]!='euler' else 3])
            self.assertEqual(cold[0].shape,(1,128,3,4,2))
            self.assertNotIsInstance(dit.transformer_blocks[0].attn2,NAGAttention)
            if arcface:
                project_tokens.assert_called_once_with(latent['msr'])
                self.assertEqual(encoder.call_count,2)
                self.assertIs(encoder.call_args_list[0].kwargs['extra_tokens'],pos_id)
                self.assertIs(encoder.call_args_list[1].kwargs['extra_tokens'],neg_id)
            else:
                project_tokens.assert_not_called()
            cache=dict(contexts=control.contexts,reference_tokens=control.refs[0][0],
                       reference_positions=control.refs[0][1],refine_reference=control.refs[1])
            if hybrid: cache['faceid_references']=control.faceid_refs
            warm=MSRControl(plan,latent,42,'p','n',cache);warm.prepare(pipe)
            out=pipe.generate_two_stage(**kw,**warm.kwargs())
            self.assertEqual(encoded,expected)
            for a,b in zip(cold,out):
                np.testing.assert_array_equal(np.asarray(a.view(mx.uint8)),np.asarray(b.view(mx.uint8)))
            predecessor=os.environ.get('SDMLX_MSR_CONTROL_BEFORE')
            if predecessor and not methods:
                spec=importlib.util.spec_from_file_location(msr.__package__+'.msr_control_before',predecessor)
                previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
                # Compare Full/Half, single/two portraits and ArcFace against
                # the saved controller; all native math/inputs/seeds identical.
                old=previous.MSRControl(plan,latent,42,'p','n',cache)
                old.prepare(pipe)
                # OFF oracle: saved old controller with ONLY its NAG install
                # replaced by a no-op, keeping native attention/math intact.
                with patch(msr.__package__+'.ltx2_msr_math.nag_attention',lambda *a:nullcontext()) if nag_enabled is False else nullcontext():
                    original=pipe.generate_two_stage(**kw,**old.kwargs())
                for a,b in zip(cold,original):
                    np.testing.assert_array_equal(np.asarray(a.view(mx.uint8)),np.asarray(b.view(mx.uint8)))
            custom=MSRControl(sampling.sampling_plan(sampling.CUSTOM,2,1,resolution_mode=resolution),latent,42,'p','n',cache)
            custom.prepare(pipe);pipe.generate_two_stage(**kw,**custom.kwargs())
            self.assertEqual(custom.calls,[2,1])
            off=MSRControl(sampling.sampling_plan(sampling.CUSTOM,2,0,resolution_mode=resolution),latent,42,'p','n',cache)
            off.prepare(pipe)
            result=pipe.generate_two_stage(**kw,**off.kwargs())
            self.assertEqual(off.calls,[2,0]);self.assertEqual(result[0].shape,cold[0].shape)
            self.assertNotIsInstance(dit.transformer_blocks[0].attn2,NAGAttention)
            again=MSRControl(plan,latent,42,'p','n',cache);again.prepare(pipe)
            restored=pipe.generate_two_stage(**kw,**again.kwargs())
            for a,b in zip(cold,restored):
                np.testing.assert_array_equal(np.asarray(a.view(mx.uint8)),np.asarray(b.view(mx.uint8)))
            if arcface:
                project_tokens.assert_called_once_with(latent['msr'])
                self.assertEqual(encoder.call_count,2)  # No recognition/projection/text work on warm calls.
            if nag_enabled is not None:
                latent['msr']['nag_enabled']=not nag_enabled
                toggled=MSRControl(plan,latent,42,'p','n',cache);toggled.prepare(pipe)
                switched=pipe.generate_two_stage(**kw,**toggled.kwargs())
                self.assertNotIsInstance(dit.transformer_blocks[0].attn2,NAGAttention)
                latent['msr']['nag_enabled']=nag_enabled
                back=MSRControl(plan,latent,42,'p','n',cache);back.prepare(pipe)
                returned=pipe.generate_two_stage(**kw,**back.kwargs())
                for a,b in zip(cold,returned):
                    np.testing.assert_array_equal(np.asarray(a.view(mx.uint8)),np.asarray(b.view(mx.uint8)))
            with patch.object(sampling.DistilledControl,'denoise',side_effect=RuntimeError('cancel')):
                with self.assertRaisesRegex(RuntimeError,'cancel'):
                    pipe.generate_two_stage(**kw,**warm.kwargs())
            self.assertNotIsInstance(dit.transformer_blocks[0].attn2,NAGAttention)

    def test_accepted_comfy_8plus3_full_half_plain_hybrid_arcface(self):
        for resolution in ('Full','Half → Full'):
            for hybrid, arcface in ((False,False),(True,False),(True,True)):
                with self.subTest(resolution=resolution,hybrid=hybrid,arcface=arcface):
                    self.test_shared_native_pipeline_both_reference_sizes_nag_reuse_and_cleanup(
                        hybrid=hybrid,arcface=arcface,resolution=resolution,recipe_mode='distilled')

    def test_cfgpp_msr_hybrid_full_half_mixed_stages(self):
        cfg='euler_ancestral_cfg_pp'
        for resolution in ('Full','Half → Full'):
            for hybrid,arcface,methods in ((False,False,(cfg,'euler')),
                                          (True,False,('euler',cfg)),
                                          (True,True,(cfg,cfg))):
                with self.subTest(resolution=resolution,hybrid=hybrid,methods=methods):
                    self.test_shared_native_pipeline_both_reference_sizes_nag_reuse_and_cleanup(
                        hybrid=hybrid,arcface=arcface,resolution=resolution,methods=methods)

    def test_cfgpp_negative_attention_is_unmodified_and_restored_on_error(self):
        from ..ltx2_msr_runtime import MSRControl
        from ..ltx2_sampling import sampling_plan, CUSTOM
        from ltx_core_mlx.model.transformer.model import LTXModel,LTXModelConfig
        mx.random.seed(42)
        model=LTXModel(LTXModelConfig(num_layers=1,video_dim=64,audio_dim=32,video_num_heads=2,
            video_head_dim=32,audio_num_heads=2,audio_head_dim=16,av_cross_num_heads=2,av_cross_head_dim=16))
        block=model.transformer_blocks[0]
        originals=(block.attn2,block.audio_attn2)
        control=MSRControl(sampling_plan(CUSTOM,8,3,'euler_ancestral_cfg_pp'),{},42,'p','n')
        control._stage_model=model
        neg=(mx.ones((1,4,64))*.2,mx.ones((1,4,32))*.3)
        with nag_attention(model,*neg):
            wrappers=(block.attn2,block.audio_attn2)
            for negative in (False,True,False):
                with control.prediction_context(negative=negative):
                    self.assertEqual((block.attn2,block.audio_attn2),originals if negative else wrappers)
                    if negative:
                        for active,original,context,dim in zip((block.attn2,block.audio_attn2),originals,neg,(64,32)):
                            x=mx.ones((1,8,dim))
                            a=active(x,encoder_hidden_states=context)
                            b=original(x,encoder_hidden_states=context)
                            np.testing.assert_array_equal(np.asarray(a),np.asarray(b))
            with self.assertRaisesRegex(RuntimeError,'cancel negative'):
                with control.prediction_context(negative=True):
                    raise RuntimeError('cancel negative')
            self.assertEqual((block.attn2,block.audio_attn2),wrappers)
        self.assertEqual((block.attn2,block.audio_attn2),originals)

    def test_full_msr_native_pipeline(self):
        self.test_shared_native_pipeline_both_reference_sizes_nag_reuse_and_cleanup(resolution='Full')

    def test_full_hybrid_native_pipeline(self):
        self.test_shared_native_pipeline_both_reference_sizes_nag_reuse_and_cleanup(hybrid=True,resolution='Full')

    def test_full_hybrid_arcface_native_pipeline(self):
        self.test_shared_native_pipeline_both_reference_sizes_nag_reuse_and_cleanup(hybrid=True,arcface=True,resolution='Full')

    def test_explicit_half_hybrid_arcface_preserves_legacy(self):
        self.test_shared_native_pipeline_both_reference_sizes_nag_reuse_and_cleanup(hybrid=True,arcface=True,resolution='Half → Full')

    def test_two_portraits_hybrid_arcface_full(self):
        self.test_shared_native_pipeline_both_reference_sizes_nag_reuse_and_cleanup(hybrid=True,arcface=True,resolution='Full',second=True)

    def test_two_portraits_hybrid_half(self):
        self.test_shared_native_pipeline_both_reference_sizes_nag_reuse_and_cleanup(hybrid=True,resolution='Half → Full',second=True)

    def test_msr_resolution_and_face_cache_identity(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            transformer=Path(temp)/'weights';transformer.touch()
            model=dict(model_dir=temp,transformer=str(transformer))
            recipe=dict(profile=msr.SINGLE_FACEID,reference=torch.ones(17,8,8,3),
                        faceid_reference=torch.ones(1,8,8,3))
            def key(r): return sessions.session_key(model,temp,r,'p','n',64,128,24.)
            self.assertEqual(key(recipe),key(recipe|dict(sampling_resolution='Half → Full')))
            self.assertNotEqual(key(recipe),key(recipe|dict(sampling_resolution='Full')))
            self.assertNotEqual(key(recipe),key(recipe|dict(faceid_reference=torch.zeros(1,8,8,3))))

    def test_shared_session_graph_boundary_and_failed_admission(self):
        graph={"1":{"class_type":"SDMLXLTX2MSRReferenceLab"},
               "2":{"class_type":"SDMLXLiconMSRPrepare"},"3":{"class_type":"SDMLXLTX2Sampler"}}
        self.assertTrue(sessions.reusable_graph(graph))
        for other in ("SDMLXLTX2BestFaceIDReferenceLab","KSampler","SDMLXTextGenerateQwen21"):
            self.assertFalse(sessions.reusable_graph(graph|{"4":{"class_type":other}}))
        from ..ltx2_msr_runtime import run_msr_pipeline
        for error in (ValueError("bad input"),KeyboardInterrupt()):
            with patch.object(msr,'validate',side_effect=error),patch.object(sessions,'release') as release:
                with self.assertRaises(type(error)):
                    run_msr_pipeline(*([dict(model_family='ltx2')]*5),42)
                release.assert_called_once()

    def test_node_recovers_32_grid_and_keeps_prompt_inputs_immutable(self):
        handle=dict(model_family='ltx2',model_dir='fixture',pipeline_contract='native_distilled')
        latent=handle|dict(width=1280,height=704,requested_width=1280,requested_height=720,frames=121,frame_rate=50)
        text=handle|dict(text='reference descriptions')
        with patch.object(msr,'validate'):
            model,pos,neg,out=msr.SDMLXLTX2MSRReferenceLab().configure(handle,text,text,latent,handle,
                torch.zeros(65,32,32,3),'  walking together  ')
        self.assertEqual(out['height'],704)
        self.assertEqual(pos['text'],'reference descriptions walking together')
        self.assertEqual(text['text'],'reference descriptions')
        self.assertNotIn('msr',latent)
        self.assertEqual(model['msr_contract'],msr.CONTRACT)

    @unittest.skipUnless(importlib.util.find_spec('mlx_arsenal'), 'Requires declared MLX Arsenal runtime dependency')
    def test_full_orchestrator_with_tiny_native_dit(self, nag_enabled=None):
        from ..ltx2_msr_runtime import run_msr_pipeline
        from ltx_core_mlx.model.transformer.model import LTXModel,LTXModelConfig
        from ltx_core_mlx.components.patchifiers import VideoLatentPatchifier,AudioPatchifier
        import ltx_pipelines_mlx
        mx.random.seed(42)
        dit=LTXModel(LTXModelConfig(num_layers=1,video_dim=64,audio_dim=32,video_num_heads=2,
            video_head_dim=32,audio_num_heads=2,audio_head_dim=16,av_cross_num_heads=2,av_cross_head_dim=16))
        model=dict(model_family='ltx2',model_dir='fixture',pipeline_contract='native_distilled',transformer='fixture/base.safetensors')
        latent=model|dict(width=64,height=64,frames=17,frame_rate=50.,
                          msr=dict(contract=msr.CONTRACT,reference=torch.zeros(17,64,64,3)))
        if nag_enabled is not None: latent['msr']['nag_enabled']=nag_enabled
        texts=model|dict(text='test')
        encoded_inputs=[]
        def encode(pixels):
            encoded_inputs.append(pixels.shape)
            return mx.zeros((1,128,3,2,2))
        free=SimpleNamespace(free=lambda:None)
        pipe=SimpleNamespace(prompt_encoder=free,image_conditioner=free,vae_encoder=SimpleNamespace(encode=encode),
            video_patchifier=VideoLatentPatchifier(),audio_patchifier=AudioPatchifier(),
            video_decoder_block=SimpleNamespace(free=lambda:None),audio_decoder_block=free,
            _load_vae_encoder=lambda:None,_load_transformer_with_optional_streaming=lambda p:dit,
            _encode_text_with_negative=lambda *a:(mx.ones((1,4,64)),mx.ones((1,4,32)),
                                                 mx.zeros((1,4,64)),mx.zeros((1,4,32))))
        decoded=[]
        def decode(p,v,a,fps):
            decoded.append((v.shape,a.shape,fps))
            return torch.zeros(17,64,64,3),{'waveform':torch.zeros(1,2,100),'sample_rate':24000}
        with patch.object(msr,'validate'),patch.object(rt,'resolve_gemma_model_id',return_value='fixture'), \
             patch.object(rt,'configure_ltx2_runtime_loras') as configure,patch.object(ltx_pipelines_mlx,'DistilledPipeline',return_value=pipe) as construct, \
             patch.object(sessions,'install_lifecycle_hooks'),patch.object(sessions,'session_key',side_effect=lambda m,g,r,p,*a:p), \
             patch.object(sessions,'retention_allowed',return_value=True), \
             patch.object(rt,'_decode_outputs',side_effect=decode):
            output=run_msr_pipeline(model,texts,texts,latent,model,42)
            warm=run_msr_pipeline(model,texts,texts,latent,model,42)
            self.assertFalse(output[2]['cache_hit']);self.assertTrue(warm[2]['cache_hit'])
            for key in ('video_latent','audio_latent'):
                np.testing.assert_array_equal(np.asarray(output[2][key].astype(mx.float32)),
                                              np.asarray(warm[2][key].astype(mx.float32)))
            for key in ('prompt_seconds','reference_seconds','transformer_load_lora_seconds'):
                self.assertEqual(warm[2]['timings'][key],0.)
            self.assertEqual(construct.call_count,1);self.assertEqual(configure.call_count,1)
            self.assertEqual(len(encoded_inputs),1)
            original_call=NAGAttention.__call__
            def without_kv_reuse(owner,*args,**kwargs):
                owner._negative_kv=None
                return original_call(owner,*args,**kwargs)
            with patch.object(NAGAttention,'__call__',without_kv_reuse):
                uncached_math=run_msr_pipeline(model,texts,texts,latent,model,42)
            for key in ('video_latent','audio_latent'):
                np.testing.assert_array_equal(np.asarray(output[2][key].astype(mx.float32)),
                                              np.asarray(uncached_math[2][key].astype(mx.float32)))
            changed=run_msr_pipeline(model,texts|{'text':'changed'},texts,latent,model,42)
            self.assertFalse(changed[2]['cache_hit'])
            self.assertEqual(construct.call_count,2);self.assertEqual(len(encoded_inputs),2)
            # No eligibility means no retained model, including on a warm hit.
            with patch.object(sessions,'retention_allowed',return_value=False):
                run_msr_pipeline(model,texts|{'text':'changed'},texts,latent,model,42)
            self.assertIsNone(sessions.acquire('changed'))
            with patch.object(rt,'_decode_outputs',side_effect=RuntimeError('decode failed')):
                with self.assertRaisesRegex(RuntimeError,'decode failed'):
                    run_msr_pipeline(model,texts,texts,latent,model,42)
            self.assertIsNone(sessions.acquire('test'))
        self.assertTrue(all(x==(1,3,17,64,64) for x in encoded_inputs))
        self.assertEqual(decoded[0][0],(1,128,3,2,2))  # not 6 frames with guide
        self.assertEqual(decoded[0][1],(1,8,9,16))  # author ceil(17/50*25), no guide duration
        self.assertEqual(output[2]['model_calls'],8)
        self.assertEqual(output[2]['nag'],None if nag_enabled is False else (11.,.25,2.5))
        self.assertNotIsInstance(dit.transformer_blocks[0].attn2,NAGAttention)

    @unittest.skipUnless(importlib.util.find_spec('mlx_arsenal'), 'Requires declared MLX Arsenal runtime dependency')
    def test_negative_kv_reused_positive_recomputed_and_matches_uncached(self):
        from ltx_core_mlx.model.transformer.attention import Attention
        a=Attention(16,16,num_heads=2,head_dim=8,use_rope=False)
        x=mx.ones((1,7,16));negative=mx.ones((1,5,16))*.3
        wrapper=NAGAttention(a,negative)
        with patch.object(a,'to_k',wraps=a.to_k) as calls:
            for i in range(3):
                positive=mx.ones((1,5,16))*(i+.2)
                actual=wrapper(x,encoder_hidden_states=positive)
                mx.eval(actual)
                # Two first-call projections, then only positive on later calls.
                self.assertEqual(calls.call_count,3*i+2)
                expected=NAGAttention(a,negative)(x,encoder_hidden_states=positive)
                np.testing.assert_array_equal(np.asarray(actual),np.asarray(expected))

    def test_preprocess_exact_slots_pixels_and_small_budget(self):
        if not REF.exists(): self.skipTest('Pinned external reference package unavailable')
        spec=importlib.util.spec_from_file_location('licon_reference',REF/'Licon/licon_msr.py')
        original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
        schema=prep.LiconMSR.INPUT_TYPES()
        # The explicitly approved trailing convenience switch is the only UI
        # extension; all author slots and defaults must remain byte-for-byte.
        self.assertFalse(schema['optional'].pop('use_transparent_background')[1]['default'])
        self.assertEqual(schema,original.LiconMSR.INPUT_TYPES())
        images={str(i):torch.linspace(0,1,2*19*27*4).reshape(2,19,27,4).roll(i,2) for i in range(1,5)}
        bg=torch.rand(1,11,21,3,generator=torch.Generator().manual_seed(42))
        for count in (17,33,41,65):
            for slots in ({'2':images['2'],'4':images['4']},images,{}):
                actual=prep.LiconMSR().create_video(32,64,str(count),background=bg,**slots)[0]
                expected=original.LiconMSR().create_video(32,64,str(count),background=bg,**slots)[0]
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        frames=prep.LiconMSR._expand_frames([1,2],3,65)
        self.assertEqual(frames,[1]*33+[2]*24+[3]*8)
        with self.assertRaisesRegex(ValueError,'background'):prep.LiconMSR().create_video(32,32,'17')

    def test_nag_matches_pinned_inplace_reference(self):
        if not REF.exists(): self.skipTest('Pinned external reference package unavailable')
        scope=reference_functions(REF/'KJNodes/nodes/ltxv_nodes.py',{'normalized_attention_guidance'},{'torch':torch})
        owner=SimpleNamespace(nag_scale=11.,nag_alpha=.25,nag_tau=2.5,inplace=True)
        rng=np.random.default_rng(42)
        p=rng.normal(size=(1,9,32)).astype(np.float32)
        n=rng.normal(size=p.shape).astype(np.float32)
        expected=scope['normalized_attention_guidance'](owner,torch.from_numpy(p.copy()),torch.from_numpy(n.copy()))
        actual=nag_mix(mx.array(p),mx.array(n))
        np.testing.assert_allclose(np.asarray(actual),expected.numpy(),atol=2e-6,rtol=2e-6)
        # Production BF16: same inputs with a bounded cross-backend arithmetic
        # tolerance; this is not an image-quality or bit-parity assertion.
        pt=torch.from_numpy(p.copy()).to(torch.bfloat16)
        nt=torch.from_numpy(n.copy()).to(torch.bfloat16)
        expected_bf16=scope['normalized_attention_guidance'](owner,pt.clone(),nt.clone()).float().numpy()
        actual_bf16=nag_mix(mx.array(pt.float().numpy()).astype(mx.bfloat16),
                           mx.array(nt.float().numpy()).astype(mx.bfloat16)).astype(mx.float32)
        np.testing.assert_allclose(np.asarray(actual_bf16),expected_bf16,atol=.03125,rtol=.008)
        self.assertTrue(bool(mx.all(mx.isfinite(nag_mix(mx.zeros((1,2,4)),mx.zeros((1,2,4)))))))

    def test_flow_step_matches_pinned_rf_sampler(self):
        if not REF.exists(): self.skipTest('Pinned external reference package unavailable')
        scope=reference_functions(REF/'ComfyUI/comfy/k_diffusion/sampling.py',{'sample_euler_ancestral_RF'},
                                  {'torch':torch,'trange':lambda n,**kw:range(n)})
        rng=np.random.default_rng(42)
        x=rng.normal(size=(1,3,8)).astype(np.float32);d=x*.23;noise=x*.37
        for s,t in ((1,.99375),(.99375,.9875),(.725,.421875),(.421875,0)):
            expected=scope['sample_euler_ancestral_RF'](lambda *a,**kw:torch.from_numpy(d),torch.from_numpy(x.copy()),
                torch.tensor([s,t]),noise_sampler=lambda *a:torch.from_numpy(noise),disable=True)
            actual=flow_ancestral_step(mx.array(x),mx.array(d),mx.array(noise),s,t)
            np.testing.assert_allclose(np.asarray(actual),expected.numpy(),atol=2e-6,rtol=2e-6)

    def test_guide_positions_clean_times_no_faceid_phase_and_trim(self):
        from ltx_core_mlx.utils.positions import compute_video_positions
        if not REF.exists(): self.skipTest('Pinned external reference package unavailable')
        spec=importlib.util.spec_from_file_location('comfy_symmetric_reference',REF/'ComfyUI/comfy/ldm/lightricks/symmetric_patchifier.py')
        ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
        _,coords=ref.SymmetricPatchifier(1,start_end=True).patchify(torch.zeros(1,128,3,2,3))
        pixel=ref.latent_to_pixel_coords(coords,(8,32,32),causal_fix=True).float().mean(-1)
        pixel[:,0]/=50
        actual=compute_video_positions(3,2,3,frame_rate=50)
        np.testing.assert_allclose(np.asarray(actual),pixel.transpose(1,2).numpy(),atol=1e-7)
        class Model:
            def __call__(self,video_latent,audio_latent,timestep,**kw):
                self.inputs=(video_latent,kw)
                return video_latent+1,audio_latent+2
        model=Model();wrapper=MSRVelocity(model,mx.ones((1,18,128))*7,actual)
        v,a=wrapper(mx.zeros((1,24,128)),mx.zeros((1,9,128)),mx.array([.5]),
                    video_positions=compute_video_positions(4,2,3,frame_rate=50))
        self.assertEqual(v.shape,(1,24,128));self.assertEqual(a.shape,(1,9,128))
        np.testing.assert_array_equal(np.asarray(model.inputs[1]['video_timesteps']),[[.5]*24+[0]*18])
        np.testing.assert_array_equal(np.asarray(model.inputs[1]['video_positions'][:,24:]),np.asarray(actual))

    @unittest.skipUnless(importlib.util.find_spec('mlx_arsenal'), 'Requires declared MLX Arsenal runtime dependency')
    def test_nag_attention_exact_order_and_restoration(self):
        from ltx_core_mlx.model.transformer.attention import Attention
        mx.random.seed(42)
        a=Attention(16,16,num_heads=2,head_dim=8,use_rope=False)
        block=SimpleNamespace(attn2=a,audio_attn2=a)
        model=SimpleNamespace(transformer_blocks=[block])
        neg=mx.random.normal((1,5,16));pos=mx.random.normal((1,5,16));x=mx.random.normal((1,7,16))
        with self.assertRaisesRegex(RuntimeError,'test'):
            with nag_attention(model,neg,neg):
                self.assertIsInstance(block.attn2,NAGAttention)
                output=block.attn2(x,encoder_hidden_states=pos)
                self.assertEqual(output.shape,x.shape)
                self.assertTrue(bool(mx.all(mx.isfinite(output))))
                raise RuntimeError('test')
        self.assertIs(block.attn2,a);self.assertIs(block.audio_attn2,a)

    @unittest.skipUnless(importlib.util.find_spec('mlx_arsenal'), 'Requires declared MLX Arsenal runtime dependency')
    def test_full_nag_attention_against_pinned_torch_forward(self):
        if not REF.exists():self.skipTest('Pinned external reference package unavailable')
        from ltx_core_mlx.model.transformer.attention import Attention
        def attention(q,k,v,heads,**kwargs):
            b,n,c=q.shape
            def split(t):return t.reshape(b,-1,heads,c//heads).transpose(1,2)
            out=torch.nn.functional.scaled_dot_product_attention(split(q),split(k),split(v))
            return out.transpose(1,2).reshape(b,n,c)
        comfy=SimpleNamespace(ldm=SimpleNamespace(modules=SimpleNamespace(attention=SimpleNamespace(optimized_attention=attention))))
        scope=reference_functions(REF/'KJNodes/nodes/ltxv_nodes.py',
            {'_compute_attention','nag_attention','normalized_attention_guidance','ltxv_crossattn_forward_nag'},
            {'torch':torch,'comfy':comfy})
        mx.random.seed(42)
        a=Attention(16,16,num_heads=2,head_dim=8,use_rope=False)
        owner=SimpleNamespace(heads=2,dim_head=8,attn_precision=None,nag_scale=11.,nag_alpha=.25,nag_tau=2.5,inplace=True)
        for name in ('to_q','to_k','to_v','to_out','to_gate_logits'):
            layer=getattr(a,name)
            t=torch.nn.Linear(layer.weight.shape[1],layer.weight.shape[0],bias=True)
            t.weight.data.copy_(torch.from_numpy(np.asarray(layer.weight).copy()))
            t.bias.data.copy_(torch.from_numpy(np.asarray(layer.bias).copy()))
            setattr(owner,name,t)
        for name in ('q_norm','k_norm'):
            layer=getattr(a,name)
            t=torch.nn.RMSNorm(16,eps=1e-6)
            t.weight.data.copy_(torch.from_numpy(np.asarray(layer.weight).copy()))
            setattr(owner,name,t)
        rng=np.random.default_rng(42)
        x=rng.normal(size=(1,7,16)).astype(np.float32)
        p=rng.normal(size=(1,5,16)).astype(np.float32)
        n=rng.normal(size=(1,5,16)).astype(np.float32)
        owner.nag_context=torch.from_numpy(n)
        with torch.no_grad():expected=scope['ltxv_crossattn_forward_nag'](owner,torch.from_numpy(x),torch.from_numpy(p))
        actual=NAGAttention(a,mx.array(n))(mx.array(x),encoder_hidden_states=mx.array(p))
        np.testing.assert_allclose(np.asarray(actual),expected.numpy(),atol=3e-6,rtol=3e-5)
        # Paired KJ reference: positive gets NAG, negative is original attention.
        # Our CFG++ predicts these serially, without doubling resident tokens.
        from ..ltx2_msr_math import nag_negative_branch
        xn=rng.normal(size=x.shape).astype(np.float32)
        with torch.no_grad():
            expected_pair=scope['ltxv_crossattn_forward_nag'](
                owner,torch.from_numpy(np.concatenate((x,xn))),
                torch.from_numpy(np.concatenate((p,n))))
        block=SimpleNamespace(attn2=a,audio_attn2=a)
        model=SimpleNamespace(transformer_blocks=[block])
        with nag_attention(model,mx.array(n),mx.array(n)):
            positive=block.attn2(mx.array(x),encoder_hidden_states=mx.array(p))
            with nag_negative_branch(model):
                negative=block.attn2(mx.array(xn),encoder_hidden_states=mx.array(n))
            self.assertIsInstance(block.attn2,NAGAttention)
        actual_pair=mx.concatenate((positive,negative))
        np.testing.assert_allclose(np.asarray(actual_pair),expected_pair.numpy(),atol=3e-6,rtol=3e-5)

    def test_real_adapter_has_content_marker_without_renaming(self):
        from ..ltx2_contract import inspect_ltx2_lora
        path=REF.parent/'weights/LTX-2.3-Licon-MSR-V2.safetensors'
        if not path.exists():self.skipTest('Real adapter unavailable')
        contract=inspect_ltx2_lora(path)
        self.assertEqual(contract['required_conditioning'],msr.CONTRACT)
        self.assertEqual(contract['pair_count'],480)
        self.assertEqual(contract['rank_distribution'],{64:480})

    def test_missing_reference_never_falls_into_ordinary_sampler(self):
        model=dict(model_family='ltx2',pipeline_contract='native_distilled',loras=[{'required_conditioning':msr.CONTRACT}])
        with self.assertRaisesRegex(ValueError,'BOTH'):
            nodes.SDMLXLTX2Sampler().sample(model,model,model,model,model,42,'model standard',30,3.,1.)
