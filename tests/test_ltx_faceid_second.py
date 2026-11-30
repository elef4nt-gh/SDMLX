"""Two-view FaceID contract, no trained weights or server required."""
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

if RELEASE_030:
    raise unittest.SkipTest("Development-only module: ltx_faceid_second")

from .. import ltx2_identity as identity, ltx2_identity_math as math
from .. import ltx2_msr as msr, ltx2_identity_session as sessions, ltx2_sampling as sampling
from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime
activate_vendored_ltx2_runtime()


class SecondReferenceTests(unittest.TestCase):
    def setUp(self):
        self.first=torch.ones(1,48,64,3)*.25
        self.second=torch.ones(1,80,40,3)*.75
        self.model=dict(model_family='ltx2',model_version='2.3',model_dir='fixture',pipeline_contract='native_distilled')
        self.text=dict(model_family='ltx2',text='ref_t2v: person')
        self.latent=dict(model_family='ltx2',width=64,height=128,frames=17,frame_rate=24.)
        self.asset=dict(path='/fixture/face',identity=(1,2,3))
        self.entry=dict(path=self.asset['path'],required_conditioning=identity.CONTRACT,strength=.5)
        for name,kwargs in (
            ('folder_paths.get_full_path',dict(return_value=self.asset['path'])),
            (identity.__name__+'.verify_asset',dict(return_value=self.asset)),
            (identity.__name__+'.identity',dict(return_value=self.asset['identity'])),
            (identity.__package__+'.ltx2_contract.append_ltx2_lora',dict(side_effect=lambda model,*a:
                model|dict(loras=[*model.get('loras',()),self.entry]))),
            (identity.__package__+'.ltx2_contract.runtime_lora_paths',dict(return_value=[])),
            (msr.__name__+'.weight_requirement',dict(return_value=msr.CONTRACT)),
        ):
            p=patch(name,**kwargs);p.start();self.addCleanup(p.stop)

    def test_compact_snapshot_passthrough_and_normalization(self):
        apply=identity.SDMLXLTX2FaceID().apply
        model,out=apply(self.model,self.first,'face',reference_image_2=self.second)
        self.assertIs(out,self.first)
        self.assertIsNot(model[identity.MODEL_REFERENCE]['reference_2'],self.second)
        normalized=identity.bind_model_reference(model,self.text,self.text,self.latent,self.model)
        self.assertTrue(torch.equal(normalized[3]['best_faceid']['reference_2'],self.second))
        self.second.zero_()
        self.assertGreater(float(normalized[3]['best_faceid']['reference_2'].sum()),0.)
        for opts in (dict(enabled=False),dict(strength=0.)):
            disabled,image=apply(self.model,self.first,'missing',reference_image_2=object(),**opts)
            self.assertIs(disabled,self.model);self.assertIs(image,self.first)
        for bad in (torch.ones(2,40,40,3),torch.ones(1,0,20,3),torch.full_like(self.first,float('nan'))):
            with self.assertRaisesRegex(ValueError,'Second FaceID reference'):
                apply(self.model,self.first,'face',reference_image_2=bad)

    def test_shared_reference_and_sheet_guard(self):
        configure=identity.SDMLXLTX2BestFaceIDReferenceLab().configure
        args=(self.model,self.text,self.text,self.latent,self.model,self.first)
        out=configure(*args,identity.CONDITIONING_ONLY,'unused',42,reference_image_2=self.second)
        self.assertTrue(torch.equal(out[3]['best_faceid']['reference_2'],self.second))
        self.assertEqual(out[-1].shape,(1,128,64,3))
        with self.assertRaisesRegex(ValueError,'Character Sheet'):
            configure(*args,'character sheet','unused',42,reference_image_2=self.second)

    def test_msr_direct_compact_arcface_and_inactive_second(self):
        base=self.model|dict(loras=[dict(path='msr',required_conditioning=msr.CONTRACT,pair_count=480)])
        configure=msr.SDMLXLTX2MSRReferenceLab().configure
        guide=torch.ones(17,64,64,3)
        compact=identity.SDMLXLTX2FaceID().apply(base,self.first,'face',reference_image_2=self.second)[0]
        bound=configure(compact,self.text,self.text,self.latent,base,guide,'action',msr.CONDITIONING_ONLY)
        self.assertTrue(torch.equal(bound[3]['msr']['faceid_reference_2'],self.second))
        direct=configure(base|dict(loras=[*base['loras'],self.entry]),self.text,self.text,self.latent,base,
                         guide,'action',msr.SINGLE_FACEID,self.first,faceid_reference_2=self.second)
        self.assertTrue(torch.equal(direct[3]['msr']['faceid_reference_2'],self.second))
        for profile in (msr.AUTHOR,msr.CONDITIONING_ONLY):
            plain=configure(base,self.text,self.text,self.latent,base,guide,'action',profile,
                            faceid_reference=object(),faceid_reference_2=object())
            self.assertNotIn('faceid_reference_2',plain[3]['msr'])
        from .. import ltx2_identity_projector as projector
        with patch.object(projector,'describe',return_value={'fixture':True}),patch.object(projector,'verify_descriptor'):
            arc=configure(base|dict(loras=[*base['loras'],self.entry]),self.text,self.text,self.latent,base,
                          guide,'action',msr.SINGLE_FACEID,self.first,'projector',faceid_reference_2=self.second)
        self.assertTrue(torch.equal(arc[3]['msr']['arcface_reference'],self.first))
        self.assertFalse(torch.equal(arc[3]['msr']['arcface_reference'],self.second))

    def test_pair_is_separate_stills_then_causal_latent_frames(self):
        from ltx_core_mlx.components.patchifiers import VideoLatentPatchifier
        seen=[]
        def encode(px):
            seen.append(px)
            return mx.full((1,128,1,4,2),float(px.mean().item()))
        pipe=SimpleNamespace(vae_encoder=SimpleNamespace(encode=encode),video_patchifier=VideoLatentPatchifier())
        tokens,positions=math.encode_portrait_pair(pipe,self.first,self.second,64,128,24.)
        self.assertEqual([tuple(x.shape) for x in seen],[(1,3,1,128,64)]*2)
        self.assertEqual(tokens.shape,(1,16,128))
        np.testing.assert_array_equal(np.asarray(tokens[0,:8]),np.full((8,128),-.5))
        np.testing.assert_array_equal(np.asarray(tokens[0,8:]),np.full((8,128),.5))
        # Independent reconstruction of Comfy causal interval midpoints:
        # latent frame0 -> pixels[0,1]; frame1 -> pixels[1,9].
        np.testing.assert_allclose(np.asarray(positions[0,:,0]),[.5/24]*8+[5/24]*8,rtol=1e-6)

    def test_secondary_content_and_order_in_cache_key(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'transformer';path.touch()
            model=dict(model_dir=temp,transformer=str(path))
            for primary,secondary,profile in (('reference','reference_2',identity.CONDITIONING_ONLY),
                                              ('faceid_reference','faceid_reference_2',msr.SINGLE_FACEID)):
                recipe=dict(profile=profile,reference=self.first)
                recipe[primary]=self.first
                def key(r):return sessions.session_key(model,temp,r,'p','n',64,128,24.)
                old=key(recipe)
                pair=recipe|{secondary:self.second}
                self.assertNotEqual(old,key(pair))
                self.assertEqual(key(pair),key(recipe|{secondary:self.second.clone()}))
                self.assertNotEqual(key(pair),key(recipe|{secondary:self.first}))
                self.assertNotEqual(key(pair),key(pair|{primary:self.second,secondary:self.first}))

    @unittest.skipUnless(importlib.util.find_spec('mlx_arsenal'),'native runtime dependency unavailable')
    def test_per_stage_pair_preparation_single_image_predecessor_and_warm(self):
        from ltx_pipelines_mlx import DistilledPipeline
        snapshot=os.environ.get('SDMLX_FACEID_SINGLE_BEFORE')
        with tempfile.TemporaryDirectory() as temp:
            for resolution in ('Full','Half → Full'):
                pipe=DistilledPipeline(temp,low_memory=False)
                encoded=[]
                def encode(px):
                    encoded.append(tuple(px.shape))
                    return mx.full((1,128,1,px.shape[-2]//32,px.shape[-1]//32),float(px.mean().item()))
                pipe.vae_encoder=SimpleNamespace(encode=encode)
                pipe._load_vae_encoder=lambda:None;pipe._load_text_encoder=lambda:None
                pipe.image_conditioner.free=lambda:None
                pipe._encode_text=lambda p:(mx.ones(1),mx.ones(1))
                plan=sampling.sampling_plan('model standard',resolution_mode=resolution)
                recipe=dict(reference=self.first)
                latent=self.latent|dict(best_faceid=recipe)
                single=sampling.DistilledControl(plan,latent,42,'p','n');single.prepare(pipe)
                if snapshot:
                    spec=importlib.util.spec_from_file_location(identity.__package__+'.sampling_single_before',snapshot)
                    before=importlib.util.module_from_spec(spec);spec.loader.exec_module(before)
                    old=before.DistilledControl(plan,latent,42,'p','n');old.prepare(pipe)
                    for now,previous in zip(single.refs,old.refs):
                        for a,b in zip(now,previous):np.testing.assert_array_equal(np.asarray(a),np.asarray(b))
                encoded.clear()
                latent=latent|dict(best_faceid=recipe|dict(reference_2=self.second))
                control=sampling.DistilledControl(plan,latent,42,'p','n');control.prepare(pipe)
                shapes=[(1,3,1,128,64)]*2 if resolution=='Full' else [(1,3,1,64,32)]*2+[(1,3,1,128,64)]*2
                self.assertEqual(encoded,shapes)
                cache=dict(contexts=control.contexts,reference_tokens=control.refs[0][0],
                           reference_positions=control.refs[0][1],refine_reference=control.refs[1])
                warm=sampling.DistilledControl(plan,latent,42,'p','n',cache);warm.prepare(pipe)
                self.assertEqual(encoded,shapes)
                self.assertIs(warm.refs[0][0],control.refs[0][0])
