"""Qwen21 weight residency and cold/warm correctness with tiny MLX objects."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import mlx.core as mx
from mlx import nn

from .. import nodes
from ..qwen21_native import residency, runtime, edit, contract, single_file, turbo, reference_cache
from ..qwen21_native.native import qwen21_text_encoder
from ..qwen21_native.native.qwen3_vl import qwen3_vl_vision_model
from ..qwen21_native.native.model.qwen21_transformer import qwen21_transformer
from ..qwen21_native.native.model.qwen21_vae import qwen21_vae


class QwenResidencyTests(unittest.TestCase):
    def setUp(self):
        residency.clear()
        self.addCleanup(residency.clear)
        reference_cache.clear()
        self.addCleanup(reference_cache.clear)
        before=nodes.MEMORY_CACHE_POLICY.copy()
        self.addCleanup(nodes.MEMORY_CACHE_POLICY.update,before)
        nodes.MEMORY_CACHE_POLICY['mode']='balanced'

    def test_model_identity_reuse_and_low_memory(self):
        calls=[]
        a,hit=residency.get('clip',('source-a',),lambda: calls.append('a') or object())
        b,hit2=residency.get('clip',('source-a',),lambda: calls.append('unexpected') or object())
        self.assertIs(a,b);self.assertFalse(hit);self.assertTrue(hit2);self.assertEqual(calls,['a'])
        c,hit3=residency.get('clip',('source-b',),lambda: calls.append('b') or object())
        self.assertIsNot(c,a);self.assertFalse(hit3)
        nodes.MEMORY_CACHE_POLICY['mode']='low_memory'
        d,hit4=residency.get('clip',('source-b',),lambda: object())
        self.assertIsNot(c,d);self.assertFalse(hit4)
        self.assertIsNone(residency._MODELS['clip'])

    def test_key_tracks_full_ordered_adapters_and_schedule(self):
        def desc(sha,scale):return {'sha256':sha,'scales':{'a':scale},'mapping':{'a':'x'}}
        a,b=desc('a',1.),desc('b',2.)
        def key(ad=a,scale=1.,schedule='viggle_9step',normal=()):
            return residency.transformer_key('/unused',{'path':'model','file_identity':['x',1]},ad,scale,schedule,normal)
        self.assertEqual(key(),key())
        self.assertNotEqual(key(),key(ad=b))
        self.assertNotEqual(key(),key(scale=.5))
        self.assertNotEqual(key(),key(schedule='standard'))
        self.assertNotEqual(key(normal=[(a,1.),(b,.5)]),key(normal=[(b,.5),(a,1.)]))
        self.assertNotEqual(key(normal=[(a,1.)]),key(normal=[(desc('a',3.),1.)]))

    def test_mixed_viggle_tail_is_restored_without_losing_normal_lora(self):
        model=SimpleNamespace(proj=turbo.UnmergedLinear(nn.Linear(2,2,bias=False),mx.ones((1,2)),mx.ones((2,1)),1.,'turbo'),
                              _geometry_cache={'old':mx.ones((1,))},_edit_geometry=('old',),_edit_geometry_key='old')
        model.proj.extra_adapters=[turbo.AdapterBranch(mx.ones((1,2)),mx.ones((2,1)),.5)]
        cache=[{'data':'old'}]
        turbo.switch_to_base_tail(model,{'a':'proj'},cache)
        self.assertFalse(model.proj.enabled);self.assertEqual(cache,[{}])
        residency.clean_transformer(model,{'mapping':{'a':'proj'}},True)
        self.assertTrue(model.proj.enabled);self.assertEqual(len(model.proj.extra_adapters),1)
        self.assertEqual(model._geometry_cache,{})
        self.assertFalse(hasattr(model,'_edit_geometry'))

    def test_errors_cancel_residency_and_family_switch_clears(self):
        class Item:
            def parameters(self):return {}
        residency.get('clip',('1',),Item)
        @residency.serialized
        def fails():raise RuntimeError('cancelled')
        with self.assertRaisesRegex(RuntimeError,'cancelled'):fails()
        self.assertTrue(all(value is None for value in residency._MODELS.values()))
        residency.get('clip',('1',),Item);residency.get('unet',('2',),Item)
        nodes.release_qwen21_for_family_switch(model={'model_family':'sdxl'})
        self.assertTrue(all(value is None for value in residency._MODELS.values()))
        residency.get('clip',('1',),Item)
        with mock.patch.object(nodes,'configure_mlx_memory_limits'):
            nodes.set_memory_assist('low_memory')
        self.assertTrue(all(value is None for value in residency._MODELS.values()))

    def test_native_sampling_cold_and_warm_match_and_apply_lora_once(self):
        class Model:
            def __init__(self):self.factor=1.;self._geometry_cache={}
            def parameters(self):return {}
            def __call__(self, step, config, latents, encoded):return mx.ones_like(latents)*self.factor
        class VAE:
            post_quant_conv=SimpleNamespace(conv=SimpleNamespace(weight=SimpleNamespace(dtype=mx.float32)))
            def decode(self, latent):return mx.zeros((1,4,2,2))
        calls={'model':0,'vae':0,'apply':0}
        def component(root,name,model,interrupt):
            if name=='transformer':calls['model']+=1;return Model()
            calls['vae']+=1;return VAE()
        desc={'path':'/mock','sha256':'adapter-one','scales':{'a':1.},'mapping':{'a':'x'},'target_count':1,'profile':None,'rank':1,'alpha':1}
        def apply(model,descriptor,interrupt,strength=1.,role='turbo'):
            calls['apply']+=1;model.factor+=strength;return 1
        kwargs=dict(noise=np.ones((1,64,2,2),np.float32),turbo_lora_path='/mock',lora_schedule='custom_fixed')
        with mock.patch.object(residency,'source_key',return_value=('model-identity',)), \
             mock.patch.object(runtime,'validate_source',return_value=('/source',{})), \
             mock.patch.object(runtime,'load_component',side_effect=component), \
             mock.patch.object(runtime,'encode_text',return_value=[mx.zeros((1,1))]), \
             mock.patch.object(runtime,'release_memory'), \
             mock.patch.object(qwen21_transformer,'Qwen21Transformer',return_value=None), \
             mock.patch.object(qwen21_vae,'Qwen21VAE',return_value=None), \
             mock.patch.object(turbo,'inspect_adapter',return_value=desc), \
             mock.patch.object(turbo,'adapter_sigmas',return_value=(np.array([1.,.5,0.],np.float32),'custom_fixed')), \
             mock.patch.object(turbo,'apply_adapter',side_effect=apply):
            t1={};out1=runtime.generate('/source','one','',1,32,32,2,1.,timings=t1,**kwargs)
            t2={};out2=runtime.generate('/source','two','',1,32,32,2,1.,timings=t2,**kwargs)
            self.assertFalse(t1['dit_model_reused']);self.assertTrue(t2['dit_model_reused'])
            np.testing.assert_array_equal(out1[1],out2[1])
            self.assertEqual(calls,{'model':1,'vae':2,'apply':1})
            t3={};runtime.generate('/source','three','',1,32,32,2,1.,timings=t3,lora_strength=.5,**kwargs)
            self.assertFalse(t3['dit_model_reused']);self.assertEqual(calls['model'],2)
            self.assertEqual(calls['apply'],2)

    def test_conditioning_reuses_weights_but_recomputes_reference(self):
        calls={'vision_load':0,'clip_load':0,'vae_load':0,'vision_forward':0,'text_forward':0}
        class Vision:
            def parameters(self): return {}
            def __call__(self, patches, grid, return_deepstack):
                calls['vision_forward']+=1
                value=mx.mean(patches).reshape((1,1))
                return value,[value]
        class Text:
            def parameters(self): return {}
            def __call__(self, ids, **kwargs):
                calls['text_forward']+=1
                return mx.ones((1,1,1)) * (mx.sum(ids)+mx.sum(kwargs['image_embeds']))
        class VAE:
            def encode(self, image): return mx.mean(image).reshape((1,1,1,1))
        def component(root,name,model,interrupt):
            if name=='vision': calls['vision_load']+=1;return Vision()
            if name=='text_encoder': calls['clip_load']+=1;return Text()
            calls['vae_load']+=1;return VAE()
        config={key:1 for key in ('patch_size','temporal_patch_size','in_channels','hidden_size','num_heads',
                  'intermediate_size','depth','spatial_merge_size','num_position_embeddings','out_hidden_size',
                  'deepstack_visual_indexes','hidden_act')}
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'encoder.safetensors';source.write_bytes(b'fixture')
            image1=torch.zeros((1,32,32,3));image2=torch.ones((1,32,32,3))
            with mock.patch.object(contract,'validate_encoder_source',return_value=(source,{})), \
                 mock.patch.object(single_file,'vision_config',return_value=config), \
                 mock.patch.object(single_file,'tokenizer_dir',return_value=directory), \
                 mock.patch('transformers.AutoTokenizer.from_pretrained',return_value=object()), \
                 mock.patch.object(edit,'load_component',side_effect=component), \
                 mock.patch.object(edit,'release_memory'), \
                 mock.patch.object(edit,'prompt_layout',side_effect=lambda tokenizer,prompt,grids,keep_vision: ([len(prompt)],np.zeros((3,1,1),dtype=np.int32),[],[0],[])), \
                 mock.patch.object(qwen3_vl_vision_model,'Qwen3VLVisionModel',return_value=None), \
                 mock.patch.object(qwen21_text_encoder,'Qwen21TextEncoder',return_value=None), \
                 mock.patch.object(qwen21_vae,'Qwen21VAE',return_value=None):
                first=edit.encode_conditioning(source,['a'],[image1],[image1],True)[0]
                warm=edit.encode_conditioning(source,['bb'],[image2],[image2],True)[0]
                self.assertTrue(warm['timings']['vision_model_reused'])
                self.assertTrue(warm['timings']['text_model_reused'])
                self.assertNotEqual(first['hidden'].item(),warm['hidden'].item())
                self.assertNotEqual(first['reference_latents'][0].item(),warm['reference_latents'][0].item())
                residency.clear()
                reference_cache.clear()
                cold=edit.encode_conditioning(source,['bb'],[image2],[image2],True)[0]
                np.testing.assert_array_equal(warm['hidden'],cold['hidden'])
                np.testing.assert_array_equal(warm['reference_latents'][0],cold['reference_latents'][0])
                self.assertEqual(calls,{'vision_load':2,'clip_load':2,'vae_load':3,'vision_forward':3,'text_forward':3})
