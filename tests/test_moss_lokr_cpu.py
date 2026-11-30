"""Tiny CPU-only native-Comfy adapter oracle. No server, weights or GPU needed."""
import hashlib
import importlib
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from typing import Optional
from unittest import mock

import numpy as np
import torch
import mlx.core as mx
mx.set_default_device(mx.cpu)
from mlx import nn

torch.set_default_device('cpu')
torch.set_num_threads(1)
ROOT = Path(os.environ.get('SDMLX_TEST_SUITE_ROOT', Path(__file__).resolve().parents[1]))
PACKAGE = '_moss_lokr_cpu'
pkg = types.ModuleType(PACKAGE)
pkg.__path__ = [str(ROOT / 'moss_native')]
sys.modules[PACKAGE] = pkg
lora = importlib.import_module(PACKAGE + '.lora')
Config = lora.Config
CONFIG = Config(dim=16, ffn_dim=24, num_heads=2, num_layers=1,
                text_dim=16, freq_dim=8, latent_channels=8)
PREFIX = 'diffusion_model.layers.0.proj.'
FIXTURE = Path(__file__).parent / 'fixtures/moss_lokr_native.json'
AB_FIXTURE = Path(__file__).parent / 'fixtures/moss_ab_native.json'
COMMUNITY_FIXTURE = Path(__file__).parent / 'fixtures/moss_community_headers.json'
COMMUNITY_SHA = 'a803b770810c55c63cd7b7db6fd2ef0075a99bbe98c352ce69735551992b6c6b'
AB_SHA = 'd33ad8508291c41a42b8eaf6ada4e2968c3560bff8fb407ee85154536ed9aead'
FIXTURE_SHA = '88ec3d359fa0f8199b643d46a69147b3f789994b04f922f1c060afff03d8c2f9'


def array(x):
    return np.array(x.astype(mx.float32))


def torch_array(x):
    return torch.from_numpy(array(x)).to({mx.float32: torch.float32,
        mx.bfloat16: torch.bfloat16, mx.float16: torch.float16}[x.dtype])


def model(dtype=mx.bfloat16):
    result = types.SimpleNamespace(config=CONFIG, layers=[types.SimpleNamespace(proj={})])
    for name, shape in lora.shapes(CONFIG).items():
        if name.startswith('layers.0.proj.'):
            layer = nn.Linear(shape[1], shape[0], bias=False)
            # Dyadic source values isolate store order from backend GEMM drift.
            value = (np.arange(np.prod(shape)).reshape(shape) % 17 - 8) / 64
            layer.weight = mx.array(value.astype(np.float32)).astype(dtype)
            result.layers[0].proj[name.split('.')[-2]] = layer
    return result


def factors(name='q', mode=(), alpha=None, dtype=mx.bfloat16):
    shape = [48, 16] if name == 'qkv' else lora.shapes(CONFIG)[f'layers.0.proj.{name}.weight']
    def value(shape, seed):
        return mx.array((np.random.default_rng(seed).integers(-4, 5, shape) / 32).astype(np.float32)).astype(dtype)
    data = {}
    # Fused rows: 16-row split cuts through 12-row w2 blocks.
    for i, size, rank in ((1, (4, 4), 2), (2, (shape[0]//4, shape[1]//4), 3)):
        stem = 'lokr_w'+str(i)
        if i in mode:
            data[stem+'_a'] = value((size[0], rank), 20+i)
            data[stem+'_b'] = value((rank, size[1]), 30+i)
        else:
            data[stem] = value(size, 10+i)
    if alpha is not None:
        data['alpha'] = mx.array(alpha, dtype=dtype)
    return {PREFIX+name+'.'+key: v for key, v in data.items()}


def ordinary(name='q'):
    shape = lora.shapes(CONFIG)[f'layers.0.proj.{name}.weight']
    return {PREFIX+name+'.lora_down.weight': mx.ones((2,shape[1])) / 16,
            PREFIX+name+'.lora_up.weight': mx.ones((shape[0],2)) / 32,
            PREFIX+name+'.alpha': mx.array(3.)}


class MossLoKr(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = FIXTURE.read_bytes()
        assert hashlib.sha256(data).hexdigest() == FIXTURE_SHA, 'Reference drift'
        cls.reference = json.loads(data)
        extra = AB_FIXTURE.read_bytes()
        assert hashlib.sha256(extra).hexdigest() == AB_SHA, 'A/B reference drift'
        cls.ab_reference = json.loads(extra)
        namespace = {'torch': torch, 'Optional': Optional}
        exec(compile(cls.ab_reference['load'], 'comfy/weight_adapter/lora.py', 'exec'), namespace)
        def init(self, loaded_keys, weights):
            self.loaded_keys, self.weights = loaded_keys, weights
        cls.native_lora = type('NativeLoRA', (), {'__init__': init, 'load': classmethod(namespace['load'])})
        community = COMMUNITY_FIXTURE.read_bytes()
        assert hashlib.sha256(community).hexdigest() == COMMUNITY_SHA, 'Community reference drift'
        cls.community = json.loads(community)
        class NativeMoss:
            def state_dict(self):
                return {'diffusion_model.'+k:types.SimpleNamespace(shape=v)
                        for k,v in lora.shapes(Config(), fused=True).items()}
        namespace = {'comfy':types.SimpleNamespace(model_base=types.SimpleNamespace(MOSSImage=NativeMoss))}
        exec(compile(cls.community['key_map'], 'comfy/lora.py selected MOSS branches', 'exec'), namespace)
        cls.native_key_map = namespace['model_lora_keys_unet'](NativeMoss(), {})
        cls.oracles = {}
        def fail(message):
            raise AssertionError(message)
        for kind, record in cls.reference['methods'].items():
            namespace = {'torch': torch, 'logging': types.SimpleNamespace(error=fail),
                'comfy': types.SimpleNamespace(model_management=types.SimpleNamespace(
                    cast_to_device=lambda x, device, dtype: x.to(device=device, dtype=dtype)))}
            exec(compile(record['source'], record['path'], 'exec'), namespace)
            cls.oracles[kind] = namespace['calculate_weight']

    def native(self, weight, state, name, strength):
        p = (name if name.startswith('diffusion_model.') else PREFIX+name)+'.'
        raw = {k[len(p):]: torch_array(v) for k, v in state.items() if k.startswith(p)}
        alpha = raw['alpha'].item() if 'alpha' in raw else None
        if 'lora_down.weight' in raw or 'lora_A.weight' in raw:
            kind = 'lora'; weights = self.native_lora.load(p[:-1], {p+k:v for k,v in raw.items()}, alpha, None).weights
        else:
            kind = 'lokr'; weights = tuple(raw.get(k) for k in
                ('lokr_w1','lokr_w2'))+(alpha,)+tuple(raw.get(k) for k in
                ('lokr_w1_a','lokr_w1_b','lokr_w2_a','lokr_w2_b','lokr_t2','dora_scale'))
        return self.oracles[kind](types.SimpleNamespace(weights=weights,name=kind),
                                  weight, p, strength, 1., None, lambda x: x)

    def merge(self, m, states, strengths, temp='float16'):
        with tempfile.TemporaryDirectory() as tmp:
            entries=[]
            for i,(state,strength) in enumerate(zip(states,strengths)):
                path = Path(tmp)/f'{i}.safetensors'
                mx.save_safetensors(str(path), state)
                entries.append({**lora.inspect_adapter(path,CONFIG), 'strength_model':strength})
            return lora.merge_comfy_adapters(m, entries, temporary_dtype=temp)

    def test_every_transformer_linear_matches_native_merge(self):
        transformer = importlib.import_module(PACKAGE + '.model').Transformer(CONFIG)
        state, expected = {}, {}
        for name, layer in transformer.named_modules():
            if not isinstance(layer, nn.Linear):
                continue
            target = 'diffusion_model.' + name
            rows, columns = layer.weight.shape
            state[target + '.alpha'] = mx.array(3.)
            state[target + '.lora_down.weight'] = mx.full((2, columns), 0.25)
            state[target + '.lora_up.weight'] = mx.full((rows, 2), 0.125)
            weight = self.native(torch_array(layer.weight), state, target, -0.5)
            expected[name] = (layer, weight, layer.get('bias'))
        result = self.merge(transformer, [state], [-0.5], temp='float32')
        self.assertEqual(result['targets'], len(expected))
        self.assertTrue({'final_linear_video', 'video_embedder', 'time_embedding.0',
                         'time_embedding.2', 'text_embedder.proj', 'shared_block_modulation',
                         'video_head_modulation'} <= expected.keys())
        for name, (layer, weight, bias) in expected.items():
            with self.subTest(name=name):
                np.testing.assert_array_equal(array(layer.weight), weight.numpy())
                self.assertIs(layer.get('bias'), bias)

    def test_every_installed_community_header_and_native_namespace(self):
        expected={'FameGrid-MOSS-Preview.safetensors':164,'MOSSRealisticSnapshotV1.safetensors':164,
                  'MOSS_Threesome_Trio_3k.safetensors':252,'MosspenetrationcontrolV4.safetensors':246,
                  'MysticXXX-Moss-V1.safetensors':246,'agrip_v1-MOSS.safetensors':252,
                  'anal_assitant_V1.safetensors':246,'deepthroat_blowjob_moss_v1.safetensors':164,
                  'moss_deepthroat_5epoc-k3nk.safetensors':178}
        self.assertEqual(set(self.community['headers']),set(expected))
        for filename,header in self.community['headers'].items():
            with self.subTest(file=filename):
                layout=lora._adapter_layout(header,Config())
                self.assertEqual(len(layout),expected[filename])
                for name,plan in layout.items():
                    for part,key in plan['parts'].items():
                        # Actual source spelling, independently admitted by native key map.
                        source=key.split('.lora_',1)[0] if '.lora_' in key else key.rsplit('.',1)[0]
                        self.assertIn(source,self.native_key_map)
                        native=self.native_key_map[source]
                        if isinstance(native,tuple):
                            self.assertEqual(native[0],name.rsplit('.',1)[0]+'.qkv.weight')
                            self.assertEqual(native[1][0],0)
                            self.assertEqual(native[1][1],('q','k','v').index(name.rsplit('.',1)[1])*3072)
                        else:self.assertEqual(native,name+'.weight')

    def test_bare_and_kohya_names_preserve_weight_math(self):
        for style in ('bare','kohya'):
            for kind in ('lora','ab','lokr'):
                original=factors() if kind=='lokr' else ordinary()
                if kind=='ab':original={k.replace('lora_down','lora_A').replace('lora_up','lora_B'):v for k,v in original.items()}
                prefix=PREFIX+'q'
                alias=prefix.removeprefix('diffusion_model.')
                if style=='kohya':alias='lora_unet_'+alias.replace('.','_')
                self.assertIn(alias,self.native_key_map)
                state={alias+k[len(prefix):]:v for k,v in original.items()}
                m=model();before=torch_array(m.layers[0].proj['q'].weight)
                expected=self.native(before.half(),original,'q',-.5).bfloat16()
                self.merge(m,[state],[-.5])
                np.testing.assert_array_equal(array(m.layers[0].proj['q'].weight),expected.float().numpy())

    def test_duplicate_namespace_rejected_before_mutation(self):
        state=ordinary()
        state['lora_unet_layers_0_proj_q.lora_down.weight']=state[PREFIX+'q.lora_down.weight']
        m=model();before=array(m.layers[0].proj['q'].weight)
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            self.merge(m,[state],[1.])
        np.testing.assert_array_equal(array(m.layers[0].proj['q'].weight),before)

    def test_actual_ab_header_complete(self):
        layout=lora._adapter_layout(self.ab_reference['header'], Config())
        self.assertEqual(len(layout),178)
        self.assertEqual(sum(len(v['destinations']) for v in layout.values()),262)
        self.assertEqual({v['kind'] for v in layout.values()},{'lora'})

    def test_ab_fused_and_optional_alpha_match_native(self):
        for fused in (False,True):
            name='qkv' if fused else 'q'
            out=48 if fused else 16
            for alpha in (None,3.):
                for dtype in (mx.bfloat16,mx.float32):
                    for temp in ('float16','float32','bfloat16'):
                        state={PREFIX+name+'.lora_A.weight': mx.ones((2,16))/32,
                               PREFIX+name+'.lora_B.weight': mx.arange(out*2).reshape(out,2).astype(mx.float32)/128}
                        if alpha is not None:state[PREFIX+name+'.alpha']=mx.array(alpha)
                        m=model(dtype)
                        names=('q','k','v') if fused else ('q',)
                        before=torch.cat([torch_array(m.layers[0].proj[n].weight) for n in names])
                        expected=self.native(before.to(getattr(torch,temp)),state,name,-.75)
                        self.merge(m,[state],[-.75],temp)
                        actual=np.concatenate([array(m.layers[0].proj[n].weight) for n in names])
                        np.testing.assert_array_equal(actual,expected.to(before.dtype).float().numpy())

    def test_ab_text_block_projection_weights_and_biases(self):
        m=model();m.text_embedder=types.SimpleNamespace(blocks=[])
        states={};expected={};biases={}
        for i in range(2):
            block=types.SimpleNamespace();m.text_embedder.blocks.append(block)
            for n in ('qkv','proj','ffn_gate','ffn_up','ffn_down'):
                name=f'diffusion_model.text_embedder.blocks.{i}.{n}'
                out,inp=lora.shapes(CONFIG)[name.removeprefix('diffusion_model.')+'.weight']
                layer=nn.Linear(inp,out);layer.weight=mx.full((out,inp),.125,dtype=mx.bfloat16)
                layer.bias=mx.full((out,),.25,dtype=mx.bfloat16);setattr(block,n,layer)
                states[name+'.lora_A.weight']=mx.ones((2,inp))/32
                states[name+'.lora_B.weight']=mx.ones((out,2))/16
                expected[name]=self.native(torch_array(layer.weight).half(),states,name,.5).bfloat16().float().numpy()
                biases[name]=array(layer.bias)
        pristine=array(m.layers[0].proj['q'].weight)
        self.merge(m,[states],[.5])
        for name,value in expected.items():
            parent,child=lora.target(m,name.removeprefix('diffusion_model.'));layer=getattr(parent,child)
            np.testing.assert_array_equal(array(layer.weight),value)
            np.testing.assert_array_equal(array(layer.bias),biases[name])
        np.testing.assert_array_equal(array(m.layers[0].proj['q'].weight),pristine)

    def test_ab_alias_collision_and_bad_pair_fail_before_mutation(self):
        base=ordinary();ab={k.replace('lora_down','lora_A').replace('lora_up','lora_B'):v for k,v in base.items()}
        mixed={**base,PREFIX+'q.lora_A.weight':mx.ones((2,16))}
        missing={k:v for k,v in ab.items() if not k.endswith('lora_B.weight')}
        mismatched={**ab,PREFIX+'q.lora_B.weight':mx.ones((16,3))}
        for state in (mixed,missing,mismatched):
            m=model();before=array(m.layers[0].proj['q'].weight)
            with self.assertRaises(ValueError):self.merge(m,[ordinary(),state],[1.,1.])
            np.testing.assert_array_equal(array(m.layers[0].proj['q'].weight),before)

    def test_ab_lokr_and_ordinary_lora_chain(self):
        m=model()
        ab={PREFIX+'qkv.lora_A.weight':mx.ones((2,16))/32,
            PREFIX+'qkv.lora_B.weight':mx.arange(96).reshape(48,2).astype(mx.float32)/128}
        states=[ab,ordinary(),factors('qkv')]
        expected=torch.cat([torch_array(m.layers[0].proj[n].weight) for n in ('q','k','v')]).half()
        expected=self.native(expected,ab,'qkv',.5)
        expected[:16]=self.native(expected[:16],states[1],'q',-.75)
        expected=self.native(expected,states[2],'qkv',1.)
        self.merge(m,states,[.5,-.75,1.])
        actual=np.concatenate([array(m.layers[0].proj[n].weight) for n in ('q','k','v')])
        np.testing.assert_array_equal(actual,expected.bfloat16().float().numpy())

    def test_real_community_headers(self):
        for name, header in self.reference['headers'].items():
            with self.subTest(file=name):
                layouts = lora._adapter_layout(header,Config())
                self.assertEqual(len(layouts),164)
                self.assertEqual(sum(len(v['destinations']) for v in layouts.values()),246)
                self.assertEqual({v['kind'] for v in layouts.values()},{'lokr'})
                self.assertTrue(all(v['rank'] is None for v in layouts.values()))

    def test_all_factor_forms_scaling_precision_and_strength(self):
        for mode in ((),(1,),(2,),(1,2)):
            for alpha in (None,5.):
                for temp in ('float16','float32','bfloat16'):
                    for dtype in (mx.bfloat16,mx.float32):
                        for strength in (0.,-.75,1.2):
                            with self.subTest(mode=mode,alpha=alpha,temp=temp,dtype=dtype,strength=strength):
                                m=model(dtype); state=factors(mode=mode,alpha=alpha,dtype=dtype)
                                base=torch_array(m.layers[0].proj['q'].weight)
                                expected=self.native(base.to(getattr(torch,temp)),state,'q',strength).to(base.dtype)
                                self.merge(m,[state],[strength],temp)
                                np.testing.assert_array_equal(array(m.layers[0].proj['q'].weight),expected.float().numpy())

    def test_fused_qkv_row_boundaries_and_sidecars(self):
        for mode in ((),(1,),(2,),(1,2)):
            m=model(); state=factors('qkv',mode,alpha=5.)
            state.update({PREFIX+n+'.alpha':mx.array(123.) for n in ('q','k','v')})
            base=torch.cat([torch_array(m.layers[0].proj[n].weight) for n in ('q','k','v')])
            expected=self.native(base.half(),state,'qkv',-.75).bfloat16()
            stats=self.merge(m,[state],[-.75])
            self.assertEqual(stats['targets'],3)
            actual=np.concatenate([array(m.layers[0].proj[n].weight) for n in ('q','k','v')])
            np.testing.assert_array_equal(actual,expected.float().numpy())

    def test_mixed_ordered_chain_and_original_lora(self):
        for order in (('lokr','lora','lokr'),('lora','lokr','lora')):
            for dtype in (mx.bfloat16,mx.float32):
                m=model(dtype)
                states=[factors('qkv',alpha=19.) if kind=='lokr' else ordinary() for kind in order]
                base=torch.cat([torch_array(m.layers[0].proj[n].weight) for n in ('q','k','v')])
                expected=base.half()
                for kind,state,strength in zip(order,states,(1.,-.75,.5)):
                    if kind=='lokr':expected=self.native(expected,state,'qkv',strength)
                    else:expected[:16]=self.native(expected[:16],state,'q',strength)
                self.merge(m,states,[1.,-.75,.5])
                actual=np.concatenate([array(m.layers[0].proj[n].weight) for n in ('q','k','v')])
                np.testing.assert_array_equal(actual,expected.to(base.dtype).float().numpy())
        m=model();state=ordinary();before=torch_array(m.layers[0].proj['q'].weight)
        expected=self.native(before.half(),state,'q',.7).bfloat16()
        self.merge(m,[state],[.7])
        np.testing.assert_array_equal(array(m.layers[0].proj['q'].weight),expected.float().numpy())

    def test_ffn_geometry_and_untouched_projections(self):
        m=model(); before=array(m.layers[0].proj['q'].weight)
        for name in ('ffn_up_gate','ffn_down','o'):
            state=factors(name)
            original=torch_array(m.layers[0].proj[name].weight)
            expected=self.native(original.half(),state,name,1.).bfloat16()
            self.merge(m,[state],[1.])
            np.testing.assert_array_equal(array(m.layers[0].proj[name].weight),expected.float().numpy())
        np.testing.assert_array_equal(array(m.layers[0].proj['q'].weight),before)

    def test_invalid_later_adapter_leaves_model_pristine(self):
        valid=factors();prefix=PREFIX+'q.'
        cases=[{prefix+'lokr_w1':mx.ones((4,4))},
               {**valid,prefix+'lokr_w2':mx.ones((3,4))},
               {**valid,prefix+'lokr_w1_a':mx.ones((4,2))},
               {**valid,prefix+'lokr_t2':mx.ones((2,2,1,1))},
               {**valid,prefix+'dora_scale':mx.ones((16,))},
               {**valid,**ordinary()},
               {**valid,prefix+'alpha':mx.ones((2,))},
               {**valid,prefix+'lokr_w2':mx.full((4,4),float('nan'))},
               {**valid,prefix+'alpha':mx.array(float('inf'))},
               {**valid,PREFIX+'k.alpha':mx.array(1.)},
               {**valid,PREFIX+'q.lokr_w2':mx.ones((4,4),dtype=mx.int32)}]
        for i,state in enumerate(cases):
            with self.subTest(case=i):
                m=model(); before={k:array(v.weight).copy() for k,v in m.layers[0].proj.items()}
                with self.assertRaises(ValueError):self.merge(m,[ordinary(),state],[1.,1.])
                for k,v in m.layers[0].proj.items():np.testing.assert_array_equal(array(v.weight),before[k])

    def test_duplicate_file_cached_and_replacement_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'a.safetensors';state=factors();mx.save_safetensors(str(p),state)
            entry={**lora.inspect_adapter(p,CONFIG),'strength_model':.5}
            m=model()
            with mock.patch.object(mx,'load',wraps=mx.load) as load:
                stats=lora.merge_comfy_adapters(m,[entry,entry],temporary_dtype='float16')
                self.assertEqual(load.call_count,1);self.assertEqual(stats['unique_files'],1)
            p.touch()
            with self.assertRaisesRegex(ValueError,'changed'):lora.merge_comfy_adapters(model(),[entry],temporary_dtype='float16')

    def test_bad_fused_sidecar_is_validated_before_mutation(self):
        state=factors('qkv')
        state[PREFIX+'q.alpha']=mx.array(float('nan'))
        m=model();before=array(m.layers[0].proj['q'].weight)
        with self.assertRaisesRegex(ValueError,'Nonfinite'):
            self.merge(m,[ordinary(),state],[1.,1.])
        np.testing.assert_array_equal(array(m.layers[0].proj['q'].weight),before)

    def test_historical_online_lora_still_works(self):
        m=model();state=ordinary();before=array(m.layers[0].proj['q'].weight)
        self.assertEqual(lora.attach(m,state,require_complete=False),1)
        np.testing.assert_array_equal(array(m.layers[0].proj['q'].weight),before)
        with self.assertRaises(ValueError):lora.attach(model(),factors(),require_complete=False)


if __name__=='__main__': unittest.main()
