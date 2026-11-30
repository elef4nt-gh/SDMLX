"""Correctness gates for exact preparation and opt-in cache/profiling."""
import os
import unittest
from unittest import mock
from types import SimpleNamespace
import mlx.core as mx
import numpy as np
import torch
from .. import krea2_nodes as suite, krea2_reference_nodes as nodes
from .. import nodes as core
from ..krea2_native import diagnostics, loader, reference as ref
from ..krea2_native.diagnostics import ReferenceKVCache, REFERENCE_KV_CACHE, reference_fingerprint
from ..krea2_native.transformer import Krea2Transformer
from ..krea2_native.sampling import image_positions
from .test_krea2_suite import CONFIG, as_float


class ReferencePerformanceTests(unittest.TestCase):
    def tearDown(self):REFERENCE_KV_CACHE.clear()

    def test_prepared_rope_exact_for_every_mode_and_timestep(self):
        mx.random.seed(51);model=Krea2Transformer(CONFIG)
        image=mx.random.normal((1,4,64));text=mx.random.normal((1,3,3,32))
        fused=model.prepare_context(text);pos=image_positions(1,3,2,2)
        refs=mx.random.normal((1,6,64));rpos=ref.reference_positions(1,1,2,3,(2,2))
        kv=ref.precompute_reference_kv(model,refs,rpos)
        for mode in ('ostris_cached','ostris_joint','identity_edit'):
            rope=ref.prepare_reference_rope(model,pos,rpos,3,mode)
            bias=ref.reference_bias(3,[(2,3)],4,4.) if mode=='identity_edit' else None
            for t in (.9,.5,.1):
                args=(model,image,fused,mx.array([t]),pos,refs,rpos)
                a=ref.forward_reference(*args,mode=mode,kv=kv,bias=bias)
                b=ref.forward_reference(*args,mode=mode,kv=kv,bias=bias,prepared_rope=rope)
                np.testing.assert_array_equal(as_float(a),as_float(b))

    def test_cache_bounds_identity_content_dtype_and_release(self):
        from ..krea2_native.loader import release_transformer
        a=mx.ones((1,2,3));p=mx.zeros((1,2,3));key=reference_fingerprint(a,p)
        self.assertNotEqual(key,reference_fingerprint(a*2,p))
        self.assertNotEqual(key,reference_fingerprint(a,p+1))
        self.assertNotEqual(key,reference_fingerprint(a.astype(mx.bfloat16),p))
        cache=ReferenceKVCache(max_bytes=48);owner=object();value=[(a,a)]
        cache.put(owner,key,value);self.assertIs(cache.get(owner,key),value)
        self.assertIsNone(cache.get(owner,(key,'changed adapter state')))
        cache.put(owner,key,value)
        self.assertIsNone(cache.get(object(),key));self.assertEqual(cache.nbytes,0)
        cache.put(owner,key,[(a,a),(a,a)]);self.assertIsNone(cache.value)
        REFERENCE_KV_CACHE.put(owner,key,value);release_transformer()
        self.assertEqual(REFERENCE_KV_CACHE.nbytes,0);self.assertIsNone(REFERENCE_KV_CACHE.owner)

    def test_sampling_cache_and_diagnostic_flags_preserve_latents(self):
        mx.random.seed(71);model=Krea2Transformer(CONFIG)
        context={'model_family':'krea2','context':mx.ones((1,3,3,32))*.01,
                 'mask':mx.ones((1,3),dtype=mx.bool_),
                 'reference_latents':[{'samples':torch.ones((1,16,4,4))*.2}]}
        latent={'samples':torch.zeros((1,16,4,4))}
        handle={'model_family':'krea2','checkpoint':{},'variant':'turbo','loras':[]}
        handle=nodes.SDMLXKrea2OstrisEditModelPatch().patch(handle,True)[0]
        def run(seed=17,c=context):
            return suite.sample(handle,None,c,None,latent,seed,3,1.,'euler','simple',decode=False)[1]['samples']
        with mock.patch.object(loader, 'get_transformer',return_value=(model,[])), \
             mock.patch('comfy.model_management.unload_all_models'), \
             mock.patch.dict(core.MEMORY_CACHE_POLICY,{'mode':'balanced'}), \
             mock.patch.object(ref,'precompute_reference_kv',wraps=ref.precompute_reference_kv) as precompute:
            with mock.patch.dict(os.environ,{'SDMLX_KREA_REID_CACHE':'0','SDMLX_KREA_REFERENCE_PREPARE':'0','SDMLX_KREA_PROFILE':'0'}):
                a=run();b=run(18)
            with mock.patch.dict(os.environ,{'SDMLX_KREA_REID_CACHE':'1','SDMLX_KREA_REFERENCE_PREPARE':'1','SDMLX_KREA_PROFILE':'1'}), \
                 mock.patch.object(diagnostics.logging, 'info') as log:
                torch.testing.assert_close(run(),a,atol=0,rtol=0)
                count=precompute.call_count
                torch.testing.assert_close(run(18),b,atol=0,rtol=0)
                self.assertEqual(precompute.call_count,count)
                self.assertTrue(log.called)
                import json
                report=json.loads(log.call_args.args[1])
                self.assertEqual(report['contract']['reference_cache_hits'],1)
                self.assertEqual(len(report['step_s']),3)
                self.assertIn('transformer_load_lora',report['phases_s'])
                changed={**context,'reference_latents':[{'samples':torch.ones((1,16,4,4))*.3}]}
                run(c=changed);self.assertEqual(precompute.call_count,count+1)
                with mock.patch.dict(core.MEMORY_CACHE_POLICY,{'mode':'low_memory'}):
                    run();self.assertIsNone(REFERENCE_KV_CACHE.value)
                run();self.assertIsNotNone(REFERENCE_KV_CACHE.value)
                with mock.patch.object(suite,'integrate',side_effect=RuntimeError('test interruption')):
                    with self.assertRaisesRegex(RuntimeError,'test interruption'):run()
                self.assertIsNone(REFERENCE_KV_CACHE.value)
                self.assertIsNone(REFERENCE_KV_CACHE.owner)

    def test_scheduled_adapters_bypass_persistent_cache(self):
        mx.random.seed(7);model=Krea2Transformer(CONFIG)
        wrapper=SimpleNamespace(_entries=[{'target':'blocks.0.attn.wq','strength_model':1.,
            'current':1.,'schedule':{'test':True}}])
        c={'model_family':'krea2','context':mx.ones((1,3,3,32))*.01,'mask':mx.ones((1,3),dtype=mx.bool_),
           'reference_latents':[{'samples':torch.ones((1,16,4,4))}]}
        model_handle=nodes.SDMLXKrea2OstrisEditModelPatch().patch(
            {'model_family':'krea2','checkpoint':{},'variant':'turbo'},True)[0]
        with mock.patch.object(loader, 'get_transformer',return_value=(model,[wrapper])), \
             mock.patch('comfy.model_management.unload_all_models'), \
             mock.patch.object(core, 'schedule_effective_strength',side_effect=lambda s,p:1-p), \
             mock.patch.dict(os.environ,{'SDMLX_KREA_REID_CACHE':'1'}), \
             mock.patch.object(ref,'precompute_reference_kv',wraps=ref.precompute_reference_kv) as precompute:
            for _ in range(2):suite.sample(model_handle,None,c,None,{'samples':torch.zeros((1,16,4,4))},17,3,1.,'euler','simple',decode=False)
            self.assertEqual(precompute.call_count,6)
            self.assertIsNone(REFERENCE_KV_CACHE.value)
