"""Tiny reference-oracle tests, no checkpoint download or full model allocation."""
import ast
import importlib.util
import math
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock
import unittest

import numpy as np
import torch
import torch.nn.functional as F
import mlx.core as mx
from mlx.utils import tree_flatten
from einops import rearrange

from .release_scope import RELEASE_030
from .. import krea2_reference_nodes as nodes
from ..krea2_native import reference as ref, grounding as vl
from ..krea2_native.transformer import Krea2Transformer
from ..krea2_native.sampling import image_positions, patchify, unpatchify
from .test_krea2_suite import CONFIG, as_float

PACKAGE=__package__.rsplit('.',1)[0]
ROOT=Path(os.environ.get('SDMLX_KREA_REFERENCE_ROOT',
    Path(__file__).resolve().parents[2]/'krea2_lab/external_refs'))


def source_functions(path, names, namespace=None):
    ns={'torch':torch,'F':F,'math':math,'rearrange':rearrange,**(namespace or {})}
    tree=ast.parse(path.read_text())
    selected=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    if len(selected)!=len(names): raise AssertionError('Missing upstream oracle symbol')
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),'exec'),ns)
    return SimpleNamespace(**ns)


class GeometryTests(TestCase):
    def test_fit_pixels_matches_upstream_including_one_pixel_boundary(self):
        oracle=source_functions(ROOT/'identity-edit-20261011/__init__.py',['_fit_encode_image','_fit_src'])
        for shape in ((1,753,1000,3),(1,754,1000,3),(1,96,64,4),(1,256,256,3)):
            image=torch.linspace(0,1,math.prod(shape)).reshape(shape)
            for mode in ('fit','crop (legacy)'):
                expected=oracle._fit_encode_image(image,SimpleNamespace(encode=lambda x:x),128,96,{},(1,),mode)
                actual=ref.fit_pixels(image,1024,768,mode)
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        latent=torch.arange(16*4*6).reshape(1,16,4,6).float()
        torch.testing.assert_close(ref.fit_latent(latent,8,4),oracle._fit_src(latent,8,4))

    def test_fractional_positions_and_masked_bias_match_upstream(self):
        oracle=source_functions(ROOT/'identity-edit-20261011/__init__.py',['_imgids_offset','_ref_attn_bias'])
        expected=oracle._imgids_offset(2,1,3,2,6,5,'cpu')
        np.testing.assert_array_equal(as_float(ref.reference_positions(2,1,3,2,(6,5))),expected.numpy())
        mask=torch.tensor([[[1.,0.],[0.,1.]]])
        expected=oracle._ref_attn_bias([.25,3.],mask,3,[6,4],8,[(3,2),(2,2)],'cpu',torch.float32)
        actual=ref.reference_bias(3,[(3,2),(2,2)],8,3.,.25,mask)
        np.testing.assert_allclose(as_float(actual),expected.numpy(),atol=1e-7)
        self.assertIsNone(ref.reference_bias(3,[(2,2)],8))

    def test_batch_semantics_are_intentionally_different(self):
        lat=mx.stack([mx.zeros((16,4,4)),mx.ones((16,4,4))])
        cycle,_,_=ref.pack_references([lat],3,mx.float32,cycle=True)
        first,_,_=ref.pack_references([lat],3,mx.float32,cycle=False)
        self.assertEqual(float(cycle[1,0,0]),1.)
        self.assertEqual(float(first[1,0,0]),0.)

    def test_odd_reference_padding_matches_each_author(self):
        x=torch.arange(16*3*5,dtype=torch.float32).reshape(1,16,3,5)
        for cycle,mode in ((True,'circular'),(False,'replicate')):
            tokens,_,_=ref.pack_references([mx.array(x.numpy())],1,mx.float32,cycle=cycle)
            expected=F.pad(x,(0,1,0,1),mode=mode)
            np.testing.assert_array_equal(as_float(unpatchify(tokens,2,3)),expected.numpy())


class GroundingTests(TestCase):
    def test_preprocessing_and_positions_match_comfy(self):
        oracle=source_functions(ROOT/'ComfyUI-current/comfy/text_encoders/qwen_vl.py',
            ['process_qwen2vl_images','qwen2vl_mrope_position_ids'])
        for h,w in ((45,71),(384,384),(75,191)):
            im=torch.linspace(0,1,2*h*w*3).reshape(2,h,w,3)
            expected,grid=oracle.process_qwen2vl_images(im,patch_size=16,image_mean=[.5]*3,image_std=[.5]*3)
            actual,g=vl.image_patches(im)
            np.testing.assert_allclose(actual,expected.numpy(),atol=1e-7)
            self.assertEqual(tuple(grid[0].tolist()),g)
        spans=[(5,6,(1,4,6)),(17,4,(1,4,4))]
        info=[{'type':'image','index':s,'size':c,'extra':{'grid':torch.tensor([g])}} for s,c,g in spans]
        expected=oracle.qwen2vl_mrope_position_ids(info,27,'cpu')
        np.testing.assert_array_equal(vl.mrope_positions(27,spans)[:,0],expected.numpy())

    def test_interleaved_mrope_matches_comfy(self):
        oracle=source_functions(ROOT/'ComfyUI-current/comfy/text_encoders/llama.py',['precompute_freqs_cis'])
        pos=vl.mrope_positions(18,[(4,6,(1,4,6))])
        cos,sin_half,negative_half=oracle.precompute_freqs_cis(128,torch.from_numpy(pos[:,0]),5e6,
            rope_dims=[24,20,20],device='cpu',interleaved_mrope=True)
        sin=torch.cat((sin_half,-negative_half),dim=-1)
        actual=vl.mrope_embeddings(mx.zeros((1,18,2560)),mx.array(pos))
        for a,b in zip(actual,(cos,sin)):
            np.testing.assert_allclose(as_float(a),b.numpy(),atol=2e-6)

    def test_template_order_dynamic_trim_and_no_grounded_truncation(self):
        from tokenizers import Tokenizer
        from ..krea2_assets import TOKENIZER
        tokenizer=Tokenizer.from_file(str(TOKENIZER))
        for mode in ('ostris','identity_edit'):
            ids,spans,trim=vl.grounded_tokens(tokenizer,'a red coat '*800,[(1,4,6),(1,4,4)],mode)
            self.assertEqual(trim,34); self.assertGreater(len(ids),512)
            self.assertEqual([s[1] for s in spans],[6,4])
            text=tokenizer.decode(ids.tolist(),skip_special_tokens=False)
            self.assertEqual('Picture 1:' in text,mode=='ostris')
            self.assertNotIn('<think>',text)
        _,_,trim=vl.grounded_tokens(tokenizer,'coat',[(1,4,4)],'identity_edit','Identify the person.')
        self.assertNotEqual(trim,34)
        raw=vl.PREFIX+vl.VISION_BLOCK+'coat'+vl.SUFFIX
        ids,spans,trim=vl.grounded_tokens(tokenizer,raw,[(1,4,4)],'identity_edit')
        self.assertEqual(len(spans),1)
        self.assertEqual(ids.tolist().count(151644),3)
        self.assertEqual(trim,34)

    def test_vision_tiny_against_comfy_torch(self):
        path=ROOT/'ComfyUI-current/comfy/text_encoders/qwen35.py'
        # Only vision classes are executed; no language model or model downloads.
        from comfy.text_encoders.llama import apply_rope
        from comfy.ldm.modules.attention import optimized_attention_for_device
        q35=source_functions(path,['Qwen35VisionPatchEmbed','Qwen35VisionMLP',
            'Qwen35VisionRotaryEmbedding','Qwen35VisionAttention','Qwen35VisionBlock',
            'Qwen35VisionPatchMerger','Qwen35VisionModel'],
            {'nn':torch.nn,'apply_rope':apply_rope,'optimized_attention_for_device':optimized_attention_for_device})
        q3=source_functions(ROOT/'ComfyUI-current/comfy/text_encoders/qwen3vl.py',
            ['Qwen3VLDeepstackMerger','Qwen3VLVisionModel'],
            {'nn':torch.nn,'Qwen35VisionModel':q35.Qwen35VisionModel})
        cfg=dict(hidden_size=16,num_heads=2,intermediate_size=32,depth=3,
                 patch_size=2,temporal_patch_size=2,in_channels=3,spatial_merge_size=2,
                 num_position_embeddings=16,out_hidden_size=12,deepstack_visual_indexes=[0,1,2])
        torch.manual_seed(7)
        model=q3.Qwen3VLVisionModel(cfg,device='cpu',dtype=torch.float32,ops=torch.nn)
        native=vl.make_vision(**cfg)
        weights=[]
        for key,value in model.state_dict().items():
            array=value.detach().numpy()
            if key=='patch_embed.proj.weight': array=array.transpose(0,2,3,4,1)
            weights.append((key,mx.array(array)))
        native.load_weights(weights,strict=False)
        x=torch.randn(24,24);grid=torch.tensor([[1,4,6]])
        with torch.no_grad(): expected,ds=model(x,grid)
        actual,ad=native(mx.array(x.numpy()),mx.array(grid.numpy()),return_deepstack=True)
        for a,b in zip([actual,*ad],[expected,*ds]):
            np.testing.assert_allclose(as_float(a),b.numpy(),rtol=3e-5,atol=3e-5)
        # Real loader/layout path, small complete visual checkpoint, no full 4B.
        arrays={}
        for key,value in model.state_dict().items():
            arrays['model.visual.'+key]=value.detach().numpy()
        source=SimpleNamespace(tensors=arrays,dense=lambda key:arrays[key])
        factory=vl.make_vision
        with mock.patch(f'{PACKAGE}.krea2_native.checkpoints.CheckpointSource',return_value=source), \
             mock.patch.object(vl,'make_vision',side_effect=lambda:factory(**cfg)):
            native=vl.load_vision('tiny-full-visual')
        inv_freq=model.rotary_pos_emb.inv_freq.clone()
        model=model.to(torch.bfloat16)
        model.rotary_pos_emb.inv_freq=inv_freq
        with torch.no_grad(): expected,ds=model(x.bfloat16(),grid)
        actual,ad=native(mx.array(x.numpy()).astype(mx.bfloat16),mx.array(grid.numpy()),return_deepstack=True)
        for a,b in zip([actual,*ad],[expected,*ds]):
            self.assertEqual(a.dtype,mx.bfloat16)
            # BF16 per-operation rounding differs across CPU Torch / MLX.
            np.testing.assert_allclose(as_float(a),b.float().numpy(),rtol=.025,atol=.015)

    def test_image_and_mode_participate_in_cache_identity(self):
        c=nodes.SDMLXKrea2EditGroundedEncode().encode({'type':'krea2'},'coat',torch.zeros((1,64,64,3)))[0]
        first=nodes.grounding_cache_key(c)
        c['krea_grounding']['images'][0][0,1,1,0]=1.
        self.assertNotEqual(first,nodes.grounding_cache_key(c))
        second=nodes.grounding_cache_key(c)
        c['krea_grounding']['system_prompt']='identity'
        self.assertNotEqual(second,nodes.grounding_cache_key(c))

    def test_deepstack_taps_and_prefix_trim_in_actual_grounded_loop(self):
        from tokenizers import Tokenizer
        from ..krea2_assets import TOKENIZER
        from ..krea2_native.contract import KREA2_TEXT_LAYERS
        tokenizer=Tokenizer.from_file(str(TOKENIZER))
        class Layer:
            def __call__(self,h,*args,**kw): return h+1,None
        def vision(patches,grid,return_deepstack):
            count=int(mx.prod(grid).item())//4
            return mx.ones((count,4))*10,[mx.ones((count,4))*i for i in (2,3,4)]
        c=SimpleNamespace(tokenizer=tokenizer,vision=vision,
            model=SimpleNamespace(embed_tokens=lambda ids:mx.zeros((*ids.shape,4)),layers=[Layer() for _ in range(35)]))
        image=torch.zeros((1,64,64,3))
        context,mask=vl.encode_grounded(c,'coat',[image],'identity_edit')
        ids,spans,trim=vl.grounded_tokens(tokenizer,'coat',[(1,4,4)],'identity_edit')
        start,count,_=spans[0]
        self.assertEqual(context.shape,(1,len(ids)-trim,12,4))
        for tap,layer in enumerate(KREA2_TEXT_LAYERS):
            self.assertEqual(float(context[0,start-trim,tap,0]),10+layer+(5 if layer==2 else 9))
            self.assertEqual(float(context[0,-1,tap,0]),float(layer))
        self.assertTrue(bool(mx.all(mask)))

    def test_missing_visual_weights_fail_before_allocating_visual_model(self):
        with mock.patch(f'{PACKAGE}.krea2_native.checkpoints.CheckpointSource',return_value=SimpleNamespace(tensors={'model.layers.0.weight':None})), \
             mock.patch.object(vl,'make_vision') as make:
            with self.assertRaisesRegex(ValueError,'complete Qwen3-VL'):
                vl.load_vision('text-only.safetensors')
            make.assert_not_called()


class ForwardTests(TestCase):
    def setUp(self):
        mx.random.seed(33)
        self.model=Krea2Transformer(CONFIG)
        self.context=mx.random.normal((1,3,3,32))
        self.fused=self.model.prepare_context(self.context)
        self.image=mx.random.normal((1,4,64))
        self.refs=mx.random.normal((1,6,64))
        self.pos=image_positions(1,3,2,2)
        self.rpos=ref.reference_positions(1,1,2,3)
        self.t=mx.array([.625])

    def test_cached_equals_masked_joint_isolated_at_two_timesteps(self):
        kv=ref.precompute_reference_kv(self.model,self.refs,self.rpos)
        for time in (.625,.125):
            t=mx.array([time]);live=mx.concatenate((self.fused,self.model.first(self.image)),axis=1)
            allvalue=mx.concatenate((live,self.model.first(self.refs)),axis=1)
            temb,vec=ref.time_vectors(self.model,t,allvalue.dtype)
            _,zero=ref.time_vectors(self.model,mx.zeros_like(t),allvalue.dtype)
            vector=mx.concatenate((mx.broadcast_to(vec,(1,7,384)),mx.broadcast_to(zero,(1,6,384))),axis=1)
            rope=self.model.prepare_rope(mx.concatenate((self.pos,self.rpos),axis=1))
            mask=np.ones((13,13),bool);mask[7:,:7]=False
            for block in self.model.blocks: allvalue=block(allvalue,vector,*rope,mx.array(mask)[None,None])
            expected=self.model.last(allvalue[:,3:7],temb)
            actual=ref.forward_reference(self.model,self.image,self.fused,t,self.pos,self.refs,self.rpos,mode='ostris_cached',kv=kv)
            np.testing.assert_allclose(as_float(actual),as_float(expected),rtol=2e-5,atol=2e-5)

    def test_both_joint_forwards_against_unmodified_comfy_extensions(self):
        import comfy
        from comfy.ldm.flux.layers import timestep_embedding
        from comfy.ldm.flux.math import apply_rope
        from comfy.ldm.modules.attention import optimized_attention_masked
        path=ROOT/'ComfyUI-current/comfy/ldm/krea2/model.py'
        spec=importlib.util.spec_from_file_location('_krea_ref_comfy',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        m=module.SingleStreamDiT(**{k:getattr(CONFIG,k) for k in CONFIG.__dataclass_fields__},
                                device='cpu',dtype=torch.float32,operations=torch.nn)
        m.load_state_dict({k:torch.from_numpy(as_float(v)) for k,v in tree_flatten(self.model.parameters())})
        env=dict(comfy=comfy,timestep_embedding=timestep_embedding,apply_rope=apply_rope,
                 optimized_attention_masked=optimized_attention_masked)
        edit=source_functions(ROOT/'identity-edit-20261011/__init__.py',
            ['_imgids','_imgids_offset','_to_4d','_fit_src','_ref_attn_bias','krea2_edit_forward'],env)
        ostris=source_functions(ROOT/'ostris-edit-20261011/nodes.py',
            ['_pack_refs','_block_ref_forward','_forward_with_refs','_attn_kv','_block_kv_forward',
             '_precompute_ref_kv','_forward_with_cached_refs'],env)
        x=torch.from_numpy(as_float(unpatchify(self.image,2,2)))
        r=torch.from_numpy(as_float(unpatchify(self.refs,2,3)))
        ctx=torch.from_numpy(as_float(self.context)).flatten(2);t=torch.from_numpy(as_float(self.t))
        with torch.no_grad():
            for mode in ('identity_edit','ostris_joint','ostris_cached'):
                if mode=='identity_edit':
                    expected=edit.krea2_edit_forward(m,x,t,ctx,r,{},ref_native=True)
                elif mode=='ostris_joint': expected=ostris._forward_with_refs(m,x,t,ctx,[r],{})
                else:
                    kv=ostris._precompute_ref_kv(m,x,t,[r],{})
                    expected=ostris._forward_with_cached_refs(m,x,t,ctx,kv,{})
                kv_native=ref.precompute_reference_kv(self.model,self.refs,self.rpos) if mode=='ostris_cached' else None
                actual=ref.forward_reference(self.model,self.image,self.fused,self.t,self.pos,self.refs,self.rpos,mode=mode,kv=kv_native)
                np.testing.assert_allclose(as_float(unpatchify(actual,2,2)),expected.numpy(),atol=3e-5,rtol=3e-5,err_msg=mode)
            # Two references, fractional FIT offset and a region boost together.
            second=self.refs[:,:2];r2=torch.from_numpy(as_float(unpatchify(second,1,2)))
            positions=mx.concatenate((ref.reference_positions(1,1,2,3,(2,2)),
                                      ref.reference_positions(1,2,1,2,(2,2))),axis=1)
            region=torch.tensor([[[1.,0.]]])
            expected=edit.krea2_edit_forward(m,x,t,ctx,[r,r2],{},ref_native=True,
                pos_mode='stride1',ref_boost=2.,ref_boost_a=.5,ref_boost_mask=region)
            bias=ref.reference_bias(3,[(2,3),(1,2)],4,2.,.5,region)
            actual=ref.forward_reference(self.model,self.image,self.fused,self.t,self.pos,
                mx.concatenate((self.refs,second),axis=1),positions,mode='identity_edit',bias=bias)
            np.testing.assert_allclose(as_float(unpatchify(actual,2,2)),expected.numpy(),atol=3e-5,rtol=3e-5)

    def test_joint_modes_are_not_accidentally_the_same(self):
        a=ref.forward_reference(self.model,self.image,self.fused,self.t,self.pos,self.refs,self.rpos,mode='identity_edit')
        b=ref.forward_reference(self.model,self.image,self.fused,self.t,self.pos,self.refs,self.rpos,mode='ostris_joint')
        self.assertGreater(float(mx.max(mx.abs(a-b))),1e-5)


class NodeTests(TestCase):
    def test_published_adapter_headers_fit_existing_loader_without_special_cases(self):
        from ..krea2_native.lora import inspect_adapter
        for path in (ROOT/'reid-20261011/adapter_header.json',ROOT/'identity-edit-20261011/adapter_header_v1_2.json'):
            data=json.loads(path.read_text());header=data['header']
            fake=SimpleNamespace(path=path,metadata=header.get('__metadata__',{}),
                tensors={k:v for k,v in header.items() if k!='__metadata__'},shape=lambda key:tuple(header[key]['shape']))
            with mock.patch(f'{PACKAGE}.krea2_native.lora.CheckpointSource',return_value=fake):
                plan=inspect_adapter(path)
                self.assertEqual(len(plan['pairs']),256)

    def test_sampler_reference_cache_schedule_invalidation_and_plain_path(self):
        from .. import krea2_nodes as suite
        from ..krea2_native import lora
        model=Krea2Transformer(CONFIG)
        context={'model_family':'krea2','context':mx.ones((1,3,3,32))*.01,'mask':mx.ones((1,3),dtype=mx.bool_)}
        latent={'samples':torch.zeros((1,16,4,4))}
        c={**context,'reference_latents':[{'samples':torch.ones((1,16,4,4))*.2}]}
        handle={'model_family':'krea2','checkpoint':{},'variant':'turbo','loras':[]}
        wrapper=SimpleNamespace(_entries=[{'target':'blocks.0.attn.wq','current':1.,'strength_model':1.,'schedule':{'x':1}}])
        with mock.patch(f'{PACKAGE}.krea2_native.loader.get_transformer',return_value=(model,[])), \
             mock.patch('comfy.model_management.unload_all_models'), \
             mock.patch.object(ref,'precompute_reference_kv',wraps=ref.precompute_reference_kv) as precompute:
            base=suite.sample(handle,None,context,None,latent,17,3,1.,'euler','simple',decode=False)[1]['samples']
            for cached in (True,False):
                patched=nodes.SDMLXKrea2OstrisEditModelPatch().patch(handle,cached)[0]
                # No reference -> exactly the original forward, despite a model patch.
                out=suite.sample(patched,None,context,None,latent,17,3,1.,'euler','simple',decode=False)[1]['samples']
                torch.testing.assert_close(out,base,rtol=0,atol=0)
                out=suite.sample(patched,None,c,context,latent,17,3,2.,'euler','simple',decode=False)[1]['samples']
                self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(precompute.call_count,1) # one conditional branch, once for all steps
            patched=nodes.SDMLXKrea2OstrisEditModelPatch().patch(handle,True)[0]
            with mock.patch(f'{PACKAGE}.krea2_native.loader.get_transformer',return_value=(model,[wrapper])), \
                 mock.patch(f'{PACKAGE}.nodes.schedule_effective_strength',side_effect=lambda s,p:1-p):
                suite.sample(patched,None,c,None,latent,17,3,1.,'euler','simple',decode=False)
            self.assertEqual(precompute.call_count,4) # rebuild at all three actual strengths
            edit=nodes.SDMLXKrea2EditModelPatch().patch(handle,c['reference_latents'][0],fit_mode='crop (legacy)')[0]
            out=suite.sample(edit,None,context,context,latent,17,3,2.,'euler','simple',decode=False)[1]['samples']
            self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(precompute.call_count,4) # Identity Edit must never use this cache

    @unittest.skipIf(RELEASE_030, "Development workflow collection; release examples covered in test_release_workflows")
    def test_ui_and_api_graphs_have_identical_wiring_and_author_recipe(self):
        root=Path(__file__).resolve().parents[1]/'resources/workflows/krea2'
        for kind in ('reid','identity_edit'):
            api=json.loads((root/f'sdmlx_krea2_{kind}_api.json').read_text())
            ui=json.loads((root/f'sdmlx_krea2_{kind}.json').read_text())
            byid={str(n['id']):n for n in ui['nodes']}
            links={l[0]:l for l in ui['links']}
            for number,entry in api.items():
                self.assertEqual(byid[number]['type'],entry['class_type'])
                for name,value in entry['inputs'].items():
                    if not isinstance(value,list):continue
                    slot=next(s for s in byid[number]['inputs'] if s['name']==name)
                    link=links[slot['link']]
                    self.assertEqual((str(link[1]),link[2]),tuple(value))
                    self.assertEqual(link[3],int(number))
            self.assertEqual(api['7']['inputs']['steps'],8 if kind=='reid' else 10)
            self.assertEqual(api['7']['inputs']['cfg'],1)
            if kind=='reid':
                self.assertTrue(api['13']['inputs']['kv_cache'])
                self.assertEqual(api['12']['inputs']['megapixels'],384**2/1024**2)
            else:
                self.assertEqual(api['13']['inputs']['ref_boost_a'],4.)
                self.assertTrue(api['13']['inputs']['boost_by_image'])
                self.assertNotIn('11',api)
                self.assertEqual(api['13']['inputs']['model'],['1',0])
                self.assertIn('identity_edit',api['13']['inputs']['lora_name'])
                self.assertNotIn('source_latent',api['13']['inputs'])
                self.assertEqual(api['13']['inputs']['target_latent'],['6',0])
                self.assertEqual(api['7']['inputs']['latent_image'],['13',1])

    def test_identity_target_passthrough_preserves_all_fields(self):
        from comfy_execution.graph_utils import ExecutionBlocker
        node=nodes.SDMLXKrea2EditModelPatch()
        base={'model_family':'krea2'}
        source={'samples':torch.ones((1,16,8,8))}
        target={'samples':torch.zeros((1,4,8,12)),'noise_mask':torch.ones((1,8,12)),
                'batch_index':[7],'custom_metadata':{'keep':True}}
        out,passed=node.patch(base,source,fit_mode='crop (legacy)',target_latent=target)
        self.assertIs(passed,target)
        self.assertIs(out['krea_reference']['latents'][0],source)
        self.assertNotIn('krea_reference',base)
        legacy,missing=node.patch(base,source,fit_mode='crop (legacy)')
        self.assertEqual(legacy['krea_reference']['mode'],'identity_edit')
        self.assertIsInstance(missing,ExecutionBlocker)
        self.assertIn('target_latent',missing.message)
        self.assertEqual(node.RETURN_TYPES,('sdmlx_model','LATENT'))
        self.assertEqual(node.RETURN_NAMES,('sdmlx_model','target_latent'))

    def test_defaults_schema_order_and_no_base_mutation(self):
        base={'model_family':'krea2','loras':[]}
        node=nodes.SDMLXKrea2OstrisEditModelPatch()
        out=node.patch(base,True)[0]
        self.assertNotIn('krea_reference',base)
        self.assertEqual(out['krea_reference']['mode'],'ostris_cached')
        self.assertFalse(node.INPUT_TYPES()['required']['kv_cache'][1]['default'])
        self.assertEqual(list(nodes.SDMLXKrea2EditModelPatch.INPUT_TYPES()['optional']),
            ['vae','source_image','source_image_b','target_latent','source_latent','source_latent_b',
             'ref_boost_a','ref_boost','ref_boost_mask','fit_mode','lora_name','boost_by_image','lora_strength'])
        strength=nodes.SDMLXKrea2EditModelPatch.INPUT_TYPES()['optional']['lora_strength'][1]
        self.assertEqual((strength['default'],strength['step']),(1.,.05))
        with self.assertRaises(ValueError):node.patch({'model_family':'qwen'})

    def test_identity_image_order_boosts_and_legacy_api(self):
        node=nodes.SDMLXKrea2EditModelPatch()
        base={'model_family':'krea2'}
        src={'samples':torch.zeros((1,16,8,8))}
        mask=torch.ones((1,8,8))
        options=dict(ref_boost_a=2.,ref_boost=5.,ref_boost_mask=mask,fit_mode='crop (legacy)')
        single=node.patch(base,src,boost_by_image=True,**options)[0]['krea_reference']
        self.assertEqual(single['ref_boost'],2.)
        self.assertIs(single['ref_boost_mask'],mask)
        pair=node.patch(base,src,src,boost_by_image=True,**options)[0]['krea_reference']
        self.assertEqual((pair['ref_boost_a'],pair['ref_boost']),(2.,5.))
        legacy=node.patch(base,src,**options)[0]['krea_reference']
        self.assertEqual(legacy['ref_boost'],5.)

    def test_identity_pixel_reference_no_dummy_latent_and_input_validation(self):
        node=nodes.SDMLXKrea2EditModelPatch()
        base={'model_family':'krea2'}
        image=torch.zeros((1,64,64,3))
        out=node.patch(base,vae={'type':'krea2'},source_image=image,boost_by_image=True)[0]
        self.assertEqual(out['krea_reference']['latents'],[])
        self.assertEqual(len(out['krea_reference']['images']),1)
        # Pixel route ignores even an invalid fallback, as documented.
        node.patch(base,{'samples':torch.zeros((1,4,8,8))},vae={},source_image=image)
        with self.assertRaisesRegex(ValueError,'VAE'):node.patch(base,source_image=image)
        with self.assertRaisesRegex(ValueError,'requires'):node.patch(base)

    def test_identity_target_only_wiring_equals_old_double_wiring_with_pixels(self):
        node=nodes.SDMLXKrea2EditModelPatch()
        base={'model_family':'krea2'}
        target={'samples':torch.zeros((1,16,8,12)),'batch_index':[5]}
        image=torch.ones((1,64,64,3))
        def encode(vae,images):
            return [{'samples':torch.ones((1,16,im.shape[1]//8,im.shape[2]//8))} for im in images]
        for second in (None,image*.5):
            options=dict(vae={'type':'krea2'},source_image=image,source_image_b=second,
                         target_latent=target,ref_boost_a=3.,ref_boost=2.,boost_by_image=True)
            with mock.patch.object(nodes,'encode_references',side_effect=encode):
                old,old_target=node.patch(base,source_latent=target,**options)
                new,new_target=node.patch(base,**options)
            self.assertIs(old_target,target)
            self.assertIs(new_target,target)
            a,b=old['krea_reference'],new['krea_reference']
            self.assertEqual(a['latents'],[])
            self.assertEqual(b['latents'],[])
            self.assertEqual(a['target_size'],b['target_size'])
            self.assertEqual((a['ref_boost_a'],a['ref_boost']),(b['ref_boost_a'],b['ref_boost']))
            self.assertEqual(len(a['primed']),len(b['primed']))
            for x,y in zip(a['primed'],b['primed']):
                torch.testing.assert_close(x['samples'],y['samples'],rtol=0,atol=0)
            self.assertEqual(len(b['primed']),1 if second is None else 2)
        # A canvas alone must not silently become a reference image.
        with self.assertRaisesRegex(ValueError,'requires'):
            node.patch(base,target_latent=target)

    def test_identity_integrated_adapter_reuses_standard_route_and_deduplicates(self):
        node=nodes.SDMLXKrea2EditModelPatch()
        src={'samples':torch.zeros((1,16,8,8))}
        base={'model_family':'krea2','checkpoint':{'shapes':{}},'loras':[]}
        entry={'path':'/adapter.safetensors','strength_model':1.}
        with mock.patch.object(nodes.folder_paths,'get_full_path_or_raise',return_value=entry['path']), \
             mock.patch.object(nodes,'append_lora',return_value={**base,'loras':[entry]}) as load:
            out=node.patch(base,src,lora_name='adapter.safetensors')[0]
            load.assert_called_once_with(base,entry['path'],1.,'adapter.safetensors')
            self.assertEqual(base['loras'],[])
            self.assertEqual(out['loras'],[entry])
            load.reset_mock()
            for strength in (0., .5, 1.5, -.5):
                node.patch(base,src,lora_name='adapter.safetensors',lora_strength=strength)
                load.assert_called_once_with(base,entry['path'],strength,'adapter.safetensors')
                load.reset_mock()
            for strength in (float('nan'),float('inf')):
                with self.assertRaisesRegex(ValueError,'finite'):
                    node.patch(base,src,lora_name='adapter.safetensors',lora_strength=strength)
            node.patch(out,src,lora_name='adapter.safetensors')
            load.assert_not_called()
            node.patch(base,src,lora_name=node.EXTERNAL_LORA)
            load.assert_not_called()
            with self.assertRaisesRegex(ValueError,'Select'):node.patch(base,src,lora_name=node.SELECT_LORA)

    def test_pixel_preencode_and_target_resize_before_sampling(self):
        base={'model_family':'krea2'}
        src={'samples':torch.zeros((1,16,8,8))}
        target={'samples':torch.zeros((1,4,8,12))}
        def encode(vae,images):
            return [{'samples':torch.zeros((1,16,im.shape[1]//8,im.shape[2]//8))} for im in images]
        with mock.patch.object(nodes,'encode_references',side_effect=encode) as enc:
            out=nodes.SDMLXKrea2EditModelPatch().patch(base,src,vae={'type':'krea2'},
                source_image=torch.ones((1,80,64,3)),target_latent=target)[0]
            self.assertEqual(enc.call_count,1)
            jobs=nodes.prepare_reference_sources(out,[{}],8,12)
            self.assertEqual(enc.call_count,1)
            self.assertTrue(jobs[0]['centered'])
            nodes.prepare_reference_sources(out,[{}],12,8)
            self.assertEqual(enc.call_count,2)

    def test_adapter_fingerprint_includes_nontext_strengths(self):
        wrapper=SimpleNamespace(_entries=[{'target':'blocks.0.attn.wq','current':1.}])
        before=ref.adapter_state([wrapper]);wrapper._entries[0]['current']=.5
        self.assertNotEqual(before,ref.adapter_state([wrapper]))


if __name__=='__main__': unittest.main()
