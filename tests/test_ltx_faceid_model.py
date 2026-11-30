"""Compact UI transport must normalize to the already validated requests."""
from pathlib import Path
import unittest
from unittest.mock import patch
import torch

from .release_scope import RELEASE_030

if RELEASE_030:
    raise unittest.SkipTest("Development-only module: ltx_faceid_model")

from .. import ltx2_identity as face
from .. import ltx2_contract as contract
from .. import ltx2_msr as msr
from .. import ltx2_nodes as nodes
from .. import ltx2_identity_session as sessions


class ModelFaceIDTests(unittest.TestCase):
    def setUp(self):
        self.model = dict(model_family='ltx2', model_dir='fixture', pipeline_contract='dev_cfg')
        self.text = dict(model_family='ltx2', text='ref_t2v: portrait')
        self.latent = dict(model_family='ltx2', width=64, height=128, frames=17, frame_rate=24.)
        self.image = torch.linspace(0, 1, 40*50*3).reshape(1,40,50,3)
        self.asset = dict(path='/fixture/face.safetensors', identity=(1,2,3,4,5))
        self.entry = dict(path=self.asset['path'], strength=.5, required_conditioning=face.CONTRACT)
        for target, kwargs in (
            ('folder_paths.get_full_path', dict(return_value=self.asset['path'])),
            (face.__name__+'.identity', dict(return_value=self.asset['identity'])),
            (face.__name__+'.verify_asset', dict(return_value=self.asset)),
            (contract.__name__+'.append_ltx2_lora', dict(side_effect=lambda model,path,strength:
                {**model, 'loras': [*model.get('loras',()), {**self.entry,'strength':strength}]})),
        ):
            context = patch(target, **kwargs)
            context.start(); self.addCleanup(context.stop)

    def apply(self, model=None, image=None, strength=.5, enabled=True):
        return face.SDMLXLTX2FaceID().apply(self.model if model is None else model,
            self.image if image is None else image, 'face.safetensors', strength, enabled)[0]

    def test_single_model_socket_and_filtered_choices(self):
        with patch.object(face,'portrait_lora_choices',return_value=['face.safetensors']):
            fields=face.SDMLXLTX2FaceID.INPUT_TYPES()['required']
        self.assertEqual(list(fields),['sdmlx_model','reference_image','faceid_lora','strength','enabled'])
        self.assertEqual(face.SDMLXLTX2FaceID.RETURN_TYPES,('sdmlx_model','IMAGE'))
        self.assertEqual(face.SDMLXLTX2FaceID.RETURN_NAMES,('sdmlx_model','reference_out'))
        with patch('folder_paths.get_filename_list',return_value=['portrait','style','projector']), \
             patch('folder_paths.get_full_path',side_effect=lambda _,name:name), \
             patch.object(face,'_portrait_candidate',side_effect=lambda path,_:path=='portrait'):
            self.assertEqual(face.portrait_lora_choices(),['portrait'])

    def test_reference_out_is_original_image_enabled_disabled_and_zero_strength(self):
        original = self.image.clone()
        for strength,enabled in ((.5,True),(1.,False),(0.,True)):
            model,reference = face.SDMLXLTX2FaceID().apply(
                self.model,self.image,'face.safetensors',strength,enabled)
            self.assertIs(reference,self.image)
            self.assertTrue(torch.equal(reference,original))
            if enabled and strength:
                self.assertIsNot(model[face.MODEL_REFERENCE]['reference'],reference)
                self.assertTrue(torch.equal(model[face.MODEL_REFERENCE]['reference'],reference))
            else:
                self.assertIs(model,self.model)

    def test_off_is_passthrough_without_assets_or_image(self):
        with patch.object(face,'verify_asset',side_effect=AssertionError('off')), \
             patch('folder_paths.get_full_path',side_effect=AssertionError('off')):
            for strength,enabled in ((0.,True),(1.,False)):
                self.assertIs(self.apply(image='not an image',strength=strength,enabled=enabled),self.model)
                self.assertEqual(face.SDMLXLTX2FaceID.IS_CHANGED('missing',strength,enabled),'disabled')

    def test_portrait_request_exactly_matches_old_node(self):
        compact=self.apply()
        oldmodel={**self.model,'loras':[self.entry]}
        old=face.SDMLXLTX2BestFaceIDReferenceLab().configure(oldmodel,self.text,self.text,
            self.latent,self.model,self.image,face.CONDITIONING_ONLY,'unused',42)
        new=face.bind_model_reference(compact,self.text,self.text,self.latent,self.model)
        self.assertEqual(new[0],old[0]); self.assertEqual(new[1:3],old[1:3])
        for key in new[3]:
            if key!='best_faceid':self.assertEqual(new[3][key],old[3][key])
        a,b=new[3]['best_faceid'],old[3]['best_faceid']
        self.assertEqual(set(a),set(b));self.assertTrue(torch.equal(a['reference'],b['reference']))
        self.assertEqual({k:v for k,v in a.items() if k!='reference'},
                         {k:v for k,v in b.items() if k!='reference'})
        self.assertNotIn(face.MODEL_REFERENCE,new[0]);self.assertNotIn('loras',self.model)
        self.assertNotIn('best_faceid',self.latent)
        self.image.zero_();self.assertGreater(float(a['reference'].sum()),0.)

    def test_rejects_duplicate_wrong_family_invalid_images(self):
        for model in (self.apply(),self.model|{'best_faceid_contract':face.CONTRACT},
                      self.model|{'loras':[self.entry]}):
            with self.assertRaisesRegex(ValueError,'already attached'):self.apply(model)
        for model in (self.model|{'model_version':'2.5'},self.model|{'model_family':'qwen'}):
            with self.assertRaises(ValueError):self.apply(model)
        for image in (torch.zeros(2,32,32,3),torch.full((1,32,32,3),float('nan'))):
            with self.assertRaisesRegex(ValueError,'one finite RGB'):self.apply(image=image)
        with self.assertRaises(ValueError):self.apply(strength=float('nan'))
        with self.assertRaises(ValueError):self.apply(strength=5.)

    def test_sampler_normalizes_before_existing_dispatch(self):
        model=self.apply(self.model|dict(runtime_dmd={'kind':'distillation'},
            execution_pipeline_contract='transient_merged_distilled'))
        with patch.object(nodes,'run_distilled_pipeline',return_value=(1,2,3)) as run:
            self.assertEqual(nodes.SDMLXLTX2Sampler().sample(model,self.text,self.text,self.latent,
                self.model,42,'distilled custom',30,3.,1.,10,2),(1,2,3))
        args=run.call_args.args
        self.assertNotIn(face.MODEL_REFERENCE,args[0])
        self.assertEqual(args[2]['best_faceid']['profile'],face.CONDITIONING_ONLY)
        self.assertEqual(len(run.call_args.kwargs['sampling']['stage1_sigmas']),11)

    def test_i2v_and_old_input_passthrough(self):
        start=torch.ones(1,128,64,3)
        latent=self.latent|dict(image=start,image_strength=.5)
        new=face.bind_model_reference(self.apply(),self.text,self.text,latent,self.model)
        self.assertIs(new[3]['image'],start);self.assertEqual(new[3]['image_strength'],.5)
        inputs=(self.model,self.text,self.text,latent,self.model)
        unchanged=face.bind_model_reference(*inputs)
        for old,new in zip(inputs[:4],unchanged):self.assertIs(old,new)

    def test_changed_asset_duplicate_lora_and_legacy_recipe_rejected(self):
        model=self.apply()
        with patch.object(face,'identity',return_value=(9,)):
            with self.assertRaisesRegex(ValueError,'asset changed'):
                face.bind_model_reference(model,self.text,self.text,self.latent,self.model)
        for changed,latent in ((model|{'loras':[self.entry,self.entry]},self.latent),
                              (model,self.latent|{'best_faceid':{'profile':face.CONDITIONING_ONLY}})):
            with self.assertRaises(ValueError):
                face.bind_model_reference(changed,self.text,self.text,latent,self.model)

    def test_msr_before_and_after_compact_match_old_hybrid(self):
        base=self.model|dict(pipeline_contract='native_distilled',
                            loras=[dict(path='msr',required_conditioning=msr.CONTRACT,pair_count=480)])
        text=self.text|{'text':'images'}
        ref=torch.zeros(17,32,32,3)
        configure=msr.SDMLXLTX2MSRReferenceLab().configure
        with patch.object(msr,'weight_requirement',return_value=msr.CONTRACT), \
             patch.object(contract,'runtime_lora_paths'):
            old=configure(base|{'loras':[*base['loras'],self.entry]},text,text,self.latent,base,
                          ref,'action',msr.SINGLE_FACEID,self.image)
            before=configure(self.apply(base),text,text,self.latent,base,ref,'action',msr.CONDITIONING_ONLY)
            plain=configure(base,text,text,self.latent,base,ref,'action',msr.CONDITIONING_ONLY)
            for enabled in (False,True):
                attached=configure(self.apply(base,enabled=enabled),text,text,self.latent,base,
                                   ref,'action',msr.CONDITIONING_ONLY)
                self.assertEqual(attached[3]['msr']['profile'],msr.SINGLE_FACEID if enabled else msr.CONDITIONING_ONLY)
                for resolution in ('Full','Half → Full'):
                    with patch.object(nodes,'run_distilled_pipeline',return_value=(1,2,3)) as run:
                        nodes.SDMLXLTX2Sampler().sample(*attached,base,42,'custom',30,3.,1.,6,2,resolution_mode=resolution)
                    self.assertEqual(run.call_args.kwargs['sampling']['resolution_mode'],resolution)
                    self.assertEqual(run.call_args.args[2]['msr']['profile'],attached[3]['msr']['profile'])
            after=face.bind_model_reference(self.apply(plain[0]),*plain[1:],base)
            for new in (before,after):
                self.assertEqual(new[0],old[0]);self.assertEqual(new[1:3],old[1:3])
                self.assertEqual(new[1]['text'],'ref_t2v: images action')
                a,b=new[3]['msr'],old[3]['msr']
                self.assertEqual(set(a),set(b))
                for key in a:
                    if isinstance(a[key],torch.Tensor):self.assertTrue(torch.equal(a[key],b[key]))
                    else:self.assertEqual(a[key],b[key])
            with self.assertRaisesRegex(ValueError,'MSR conditioning'):
                configure(self.apply(base),text,text,self.latent,base,ref,'action',msr.AUTHOR)

    def test_distilled_without_msr_admitted_but_keyframes_rejected(self):
        for pipeline in ('native_distilled','merged_distilled'):
            native=self.model|dict(pipeline_contract=pipeline)
            out=face.bind_model_reference(self.apply(native),self.text,self.text,self.latent,native)
            self.assertEqual(out[0]['pipeline_contract'],pipeline)
            self.assertEqual(out[0]['best_faceid_profile'],face.CONDITIONING_ONLY)
            self.assertNotIn('runtime_dmd',out[0])
        with self.assertRaises(ValueError):
            face.bind_model_reference(self.apply(),self.text,self.text,
                self.latent|dict(pipeline_contract='keyframe_interpolation'),self.model)

    def test_graph_retention_includes_compact_without_weakening_mixed_gate(self):
        graph={'1':{'class_type':'SDMLXLTX2FaceID'},'2':{'class_type':'SDMLXLTX2Sampler'}}
        self.assertTrue(sessions.reusable_graph(graph))
        self.assertTrue(sessions.reusable_graph(graph|{'3':{'class_type':'SDMLXLTX2MSRReferenceLab'}}))
        self.assertFalse(sessions.reusable_graph(graph|{'3':{'class_type':'SDMLXLTX2BestFaceIDReferenceLab'}}))
        self.assertFalse(sessions.reusable_graph(graph|{'3':{'class_type':'KSampler'}}))
