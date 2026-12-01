"""Small actual-array and reference tests; no model download/full allocation."""
from pathlib import Path
from functools import partial
from types import SimpleNamespace
from unittest import mock
import unittest
import tempfile
import json
import importlib.util
import sys
import os

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten
import numpy as np
import torch
from safetensors.torch import save_file

from .. import nodes, NODE_CLASS_MAPPINGS
from .. import krea2_assets as assets, krea2_nodes as suite
from ..krea2_native import checkpoints as cp, loader as native_loader
from ..krea2_native.transformer import Krea2Config, Krea2Transformer, pairwise_valid_mask
from ..krea2_native.lora import inspect_adapter, apply_adapters, update_schedules
from ..krea2_native.integrators import integrate
from ..krea2_native.sampling import image_positions, compact_conditioning

CONFIG=Krea2Config(features=64,tdim=16,txtdim=32,heads=4,kvheads=2,multiplier=1,
                  layers=2,channels=16,txtheads=2,txtkvheads=1,txtlayers=3)


def as_float(x):
    return np.array(x.astype(mx.float32)) if isinstance(x,mx.array) else x.float().numpy()


def fixture(directory, prefix='', diffusers=False, mutate=None, metadata=None):
    mx.random.seed(17)
    model=Krea2Transformer(CONFIG)
    weights=dict(tree_flatten(model.parameters()))
    aliases={}
    for k in weights:
        name=k
        if diffusers:
            for a,b in (('blocks.','transformer_blocks.'),('txtfusion.','text_fusion.'),
                ('first.','img_in.'),('tmlp.0.','time_embed.linear_1.'),
                ('tmlp.2.','time_embed.linear_2.'),('tproj.1.','time_mod_proj.'),
                ('txtmlp.0.scale','txt_in.norm.weight'),('txtmlp.1.','txt_in.linear_1.'),
                ('txtmlp.3.','txt_in.linear_2.'),('last.norm.scale','final_layer.norm.weight'),
                ('last.modulation.lin','final_layer.scale_shift_table'),('last.linear.','final_layer.linear.'),
                ('.attn.wq.','.attn.to_q.'),('.attn.wk.','.attn.to_k.'),
                ('.attn.wv.','.attn.to_v.'),('.attn.wo.','.attn.to_out.0.'),
                ('.attn.gate.','.attn.to_gate.'),('.mlp.','.ff.'),
                ('.prenorm.scale','.norm1.weight'),('.postnorm.scale','.norm2.weight'),
                ('.attn.qknorm.qnorm.scale','.attn.norm_q.weight'),
                ('.attn.qknorm.knorm.scale','.attn.norm_k.weight'),('.mod.lin','.scale_shift_table')):
                name=name.replace(a,b)
        value=torch.from_numpy(as_float(weights[k]).copy())
        if diffusers and k.endswith('.mod.lin'):value=value.reshape(6,-1)
        aliases[prefix+name]=value
    if mutate:mutate(aliases)
    path=Path(directory)/'arbitrary-community-name.safetensors'
    save_file(aliases,str(path),metadata=metadata or {})
    return path,weights


class CheckpointTests(unittest.TestCase):
    def test_comfy_wrapper_sigmas_are_not_transformer_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            path,_=fixture(tmp,mutate=lambda w:w.update({'model_sampling.sigmas':torch.linspace(0,1,10)}))
            self.assertEqual(len(cp.inspect_checkpoint(path,config=CONFIG)['mapping']),len(cp.transformer_shapes(CONFIG)))
            path,_=fixture(tmp,mutate=lambda w:w.update({'model_sampling.unknown':torch.ones(10)}))
            with self.assertRaisesRegex(ValueError,'Unknown Krea'):cp.inspect_checkpoint(path,config=CONFIG)

    def test_diffusers_shared_vae_detection_and_public_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'diffusers_vae.safetensors'
            save_file({k:torch.zeros(1) for k in ('decoder.conv_in.weight','decoder.conv_out.weight',
                'decoder.mid_block.attentions.0.to_qkv.weight','encoder.norm_out.gamma')},str(path))
            self.assertTrue(assets.vae_matches(path))
            with mock.patch.object(nodes,'sdmlx_vae_path',return_value=(str(path),'vae',path.name)):
                self.assertEqual(nodes.SDMLX_VAELoader().load_vae(path.name)[0]['type'],'krea2')

    def test_geometry_matches_actual_module(self):
        model=Krea2Transformer(CONFIG)
        shapes={k:v.shape for k,v in tree_flatten(model.parameters())}
        self.assertEqual(cp.transformer_shapes(CONFIG),shapes)
        self.assertEqual(len(cp.transformer_shapes()),430)

    def test_all_prefixes_and_diffusers_preserve_every_weight(self):
        with tempfile.TemporaryDirectory() as tmp:
            for prefix in ('','model.diffusion_model.','diffusion_model.','transformer.'):
                for diffusers in (False,True):
                    path,expected=fixture(tmp,prefix,diffusers)
                    descriptor=cp.inspect_checkpoint(path,config=CONFIG)
                    model=cp.load_transformer(descriptor,CONFIG)
                    self.assertEqual(descriptor['variant'],'custom')
                    for k,value in tree_flatten(model.parameters()):
                        np.testing.assert_array_equal(as_float(value),as_float(expected[k].astype(mx.bfloat16)))

    def test_raw_turbo_overrides_and_conflicts(self):
        self.assertEqual(cp.variant_from_metadata({}),'custom')
        self.assertEqual(cp.variant_from_metadata({'is_distilled':'false'}),'raw')
        self.assertEqual(cp.variant_from_metadata({'base_model':'krea/Krea-2-Turbo'}),'turbo')
        self.assertEqual(cp.variant_from_metadata({'variant':'raw'},'Krea 2 Turbo'),'turbo')
        with self.assertRaisesRegex(ValueError,'Contradictory'):
            cp.variant_from_metadata({'variant':'raw','is_distilled':'true'})

    def test_missing_duplicate_shape_unknown_and_other_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            mutations=[lambda w:w.pop('last.linear.weight'),
                       lambda w:w.update({'transformer.img_in.weight':w['first.weight'].clone()}),
                       lambda w:w.update({'first.weight':torch.zeros(2,2)}),
                       lambda w:w.update({'alien.weight':torch.zeros(2,2)})]
            for mutate in mutations:
                path,_=fixture(tmp,mutate=mutate)
                with self.assertRaises(ValueError):cp.inspect_checkpoint(path,config=CONFIG)
            for marker in ('double_blocks.0.img_attn.qkv.weight','transformer_blocks.0.img_mlp.proj.weight',
                           'model.diffusion_model.input_blocks.0.0.weight'):
                path=Path(tmp)/'krea2-name-does-not-prove-family.safetensors'
                save_file({marker:torch.zeros(2,2)},str(path))
                self.assertFalse(cp.looks_like_checkpoint(path))

    def test_mixed_affine_keeps_packed_payload_and_bits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path,weights=fixture(tmp)
            for name,bits in (('blocks.0.attn.wq',4),('blocks.1.mlp.up',8)):
                q,s,b=mx.quantize(weights.pop(name+'.weight'),group_size=32,bits=bits)
                weights.update({name+'.weight':q,name+'.scales':s,name+'.biases':b})
            mx.save_safetensors(str(path),weights)
            descriptor=cp.inspect_checkpoint(path,config=CONFIG)
            candidate=cp.load_transformer(descriptor,CONFIG)
            self.assertEqual(descriptor['affine']['blocks.0.attn.wq.weight']['bits'],4)
            self.assertEqual(descriptor['affine']['blocks.1.mlp.up.weight']['bits'],8)
            self.assertIsInstance(candidate.blocks[0].attn.wq,nn.QuantizedLinear)
            np.testing.assert_array_equal(np.array(candidate.blocks[0].attn.wq.weight),np.array(weights['blocks.0.attn.wq.weight']))
            np.testing.assert_array_equal(as_float(candidate.blocks[0].attn.wq.scales),as_float(weights['blocks.0.attn.wq.scales']))
            x=mx.ones((1,4,64),dtype=mx.bfloat16);context=mx.ones((1,3,3,32),dtype=mx.bfloat16)
            out=candidate(x,context,mx.array([.5],dtype=mx.bfloat16),image_positions(1,3,2,2),
                          mx.ones((1,7),dtype=mx.bool_),all_tokens_valid=True,pad_to_multiple=0)
            self.assertTrue(bool(mx.all(mx.isfinite(out)).item()))

    def test_native_affine_bit_widths_and_group_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bits in (2,3,4,5,6,8):
                for group in (32,64,128):
                    path,weights=fixture(tmp);stem='blocks.0.mlp.down'
                    q,s,b=mx.quantize(weights.pop(stem+'.weight'),bits=bits,group_size=group)
                    weights.update({stem+'.weight':q,stem+'.scales':s,stem+'.biases':b})
                    mx.save_safetensors(str(path),weights)
                    plan=cp.inspect_checkpoint(path,config=CONFIG)
                    model=cp.load_transformer(plan,CONFIG)
                    x=mx.ones((1,1,128),dtype=mx.bfloat16)
                    expected=mx.quantized_matmul(x,q,scales=s,biases=b,transpose=True,bits=bits,group_size=group)
                    np.testing.assert_array_equal(as_float(model.blocks[0].mlp.down(x)),as_float(expected))

    def test_fp8_and_int8_convrot_reconstruct_reference_weights(self):
        from ..qwen21_native.quantized_linear import SourceQuantizedLinear
        with tempfile.TemporaryDirectory() as tmp:
            for fmt in ('float8_e4m3fn','float8_e5m2','int8_tensorwise'):
                expected={}
                def mutate(w):
                    stem='blocks.0.attn.wq';shape=w[stem+'.weight'].shape
                    raw=(torch.arange(np.prod(shape)).reshape(shape)%31-15).to(torch.int8)
                    if fmt!='int8_tensorwise':raw=(raw.float()/8).to(torch.float8_e4m3fn if fmt=='float8_e4m3fn' else torch.float8_e5m2)
                    scale=torch.ones((shape[0],1))/16
                    config={'format':fmt,'convrot':fmt=='int8_tensorwise','convrot_groupsize':4}
                    w[stem+'.weight']=raw;w[stem+'.weight_scale']=scale
                    w[stem+'.comfy_quant']=torch.tensor(list(json.dumps(config).encode()),dtype=torch.uint8)
                    packed=raw.numpy() if fmt=='int8_tensorwise' else raw.view(torch.uint8).numpy()
                    expected['value']=SourceQuantizedLinear(mx.array(packed),mx.array(scale.numpy()),
                        {'format':fmt,'convrot':fmt=='int8_tensorwise','convrot_groupsize':4}).compute_weight()
                path,_=fixture(tmp,mutate=mutate)
                candidate=cp.load_transformer(cp.inspect_checkpoint(path,config=CONFIG),CONFIG)
                np.testing.assert_array_equal(as_float(candidate.blocks[0].attn.wq.weight),as_float(expected['value']))

    def test_nvfp4_and_mxfp8_weight_scale_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            for fmt in ('nvfp4','mxfp8'):
                def mutate(w):
                    stem='blocks.0.attn.wq';config={'format':fmt,'orig_shape':[64,64]}
                    if fmt=='nvfp4':
                        w[stem+'.weight']=torch.full((64,32),0x66,dtype=torch.uint8)
                        w[stem+'.weight_scale']=torch.full((512,),0x38,dtype=torch.uint8)
                        w[stem+'.weight_scale_2']=torch.tensor(1.)
                    else:
                        w[stem+'.weight']=torch.ones((64,64)).to(torch.float8_e4m3fn)
                        w[stem+'.weight_scale']=torch.full((512,),127,dtype=torch.uint8)
                    w[stem+'.comfy_quant']=torch.tensor(list(json.dumps(config).encode()),dtype=torch.uint8)
                path,_=fixture(tmp,mutate=mutate)
                model=cp.load_transformer(cp.inspect_checkpoint(path,config=CONFIG),CONFIG)
                np.testing.assert_array_equal(as_float(model.blocks[0].attn.wq.weight),np.full((64,64),4 if fmt=='nvfp4' else 1,dtype=np.float32))

    def test_gguf_f32_and_q8_decode_every_logical_weight(self):
        import gguf
        with tempfile.TemporaryDirectory() as tmp:
            _,weights=fixture(tmp)
            path=Path(tmp)/'unknown-community.gguf'
            writer=gguf.GGUFWriter(str(path),'krea2');reference={}
            for name,value in weights.items():
                array=as_float(value)
                if name=='blocks.0.attn.wq.weight':
                    quant=gguf.quants.quantize(array,gguf.GGMLQuantizationType.Q8_0)
                    writer.add_tensor(name,quant,raw_dtype=gguf.GGMLQuantizationType.Q8_0)
                    reference[name]=gguf.quants.dequantize(quant,gguf.GGMLQuantizationType.Q8_0)
                else:writer.add_tensor(name,array);reference[name]=array
            writer.write_header_to_file();writer.write_kv_data_to_file();writer.write_tensors_to_file();writer.close()
            model=cp.load_transformer(cp.inspect_checkpoint(path,config=CONFIG),CONFIG)
            projection = model.blocks[0].attn.wq
            self.assertIsInstance(projection, nn.QuantizedLinear)
            self.assertEqual(projection.bits, 8)
            self.assertEqual(projection(mx.ones((1, 64), dtype=mx.bfloat16)).dtype, mx.bfloat16)
            dense = mx.dequantize(projection.weight, projection.scales.astype(mx.float32),
                                  projection.biases.astype(mx.float32), group_size=32, bits=8)
            np.testing.assert_array_equal(as_float(dense), reference['blocks.0.attn.wq.weight'])
            for name,value in tree_flatten(model.parameters()):
                if not name.startswith('blocks.0.attn.wq.'):
                    np.testing.assert_array_equal(as_float(value),as_float(mx.array(reference[name]).astype(mx.bfloat16)))

            dense_model = Krea2Transformer(CONFIG)
            dense_model.load_weights([(k, mx.array(v, dtype=mx.bfloat16)) for k, v in reference.items()])
            args = (mx.ones((1, 4, 64), dtype=mx.bfloat16), mx.ones((1, 3, 3, 32), dtype=mx.bfloat16),
                    mx.array([0.5], dtype=mx.bfloat16), image_positions(1, 3, 2, 2), mx.ones((1, 7), dtype=mx.bool_))
            actual = model(*args, all_tokens_valid=True, pad_to_multiple=0)
            expected = dense_model(*args, all_tokens_valid=True, pad_to_multiple=0)
            np.testing.assert_allclose(as_float(actual), as_float(expected), rtol=0.02, atol=0.02)

    def test_file_replacement_invalidates_descriptor(self):
        with tempfile.TemporaryDirectory() as tmp:
            path,_=fixture(tmp);descriptor=cp.inspect_checkpoint(path,config=CONFIG)
            path.write_bytes(path.read_bytes())
            with self.assertRaisesRegex(ValueError,'replaced'):cp.load_transformer(descriptor,CONFIG)

    def test_resident_transformer_reloads_replaced_shard(self):
        self.addCleanup(native_loader.release_transformer)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / 'transformer'
            directory.mkdir()
            fixture(directory, mutate=lambda tensors: tensors.pop('first.bias'))
            shard = directory / 'bias.safetensors'
            save_file({'first.bias': torch.ones(CONFIG.features)}, str(shard))
            before = cp.inspect_checkpoint(root, config=CONFIG)
            zero = mx.zeros((1, CONFIG.channels * CONFIG.patch**2), dtype=mx.bfloat16)
            with mock.patch.object(native_loader, 'load_transformer', wraps=partial(cp.load_transformer, config=CONFIG)) as load:
                first, _ = native_loader.get_transformer(before)
                np.testing.assert_array_equal(as_float(first.first(zero)), 1)
                self.assertIs(native_loader.get_transformer(before)[0], first)

                replacement = directory / 'replacement.tmp'
                save_file({'first.bias': torch.full((CONFIG.features,), 2.)}, str(replacement))
                replacement.replace(shard)
                after = cp.inspect_checkpoint(root, config=CONFIG)
                self.assertEqual(before['identity'], after['identity'])
                self.assertNotEqual(before['files'], after['files'])
                with self.assertRaisesRegex(ValueError, 'shard'):
                    native_loader.get_transformer(before)

                second, _ = native_loader.get_transformer(after)
                self.assertIsNot(second, first)
                np.testing.assert_array_equal(as_float(second.first(zero)), 2)
                self.assertIs(native_loader.get_transformer(after)[0], second)
                self.assertEqual(load.call_count, 2)

    def test_shard_replacement_during_load_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / 'transformer'
            directory.mkdir()
            shard, _ = fixture(directory)
            replacement = directory / 'replacement.tmp'
            replacement.write_bytes(shard.read_bytes())
            descriptor = cp.inspect_checkpoint(root, config=CONFIG)

            def swap_once():
                if replacement.exists():
                    replacement.replace(shard)

            with self.assertRaisesRegex(ValueError, 'shard'):
                cp.load_transformer(descriptor, CONFIG, interrupt=swap_once)


class AdapterAndPreparationTests(unittest.TestCase):
    def test_aliases_alpha_stacking_quantized_base_and_schedules(self):
        with tempfile.TemporaryDirectory() as tmp:
            model=Krea2Transformer(CONFIG)
            nn.quantize(model,group_size=32,bits=8,class_predicate=lambda p,m:p=='blocks.0.attn.wq')
            base=model.blocks[0].attn.wq;x=mx.ones((1,2,64),dtype=mx.bfloat16)
            wbase=np.array(base.weight).copy();ybase=base(x)
            a=mx.ones((2,64),dtype=mx.bfloat16)/32;b=mx.ones((64,2),dtype=mx.bfloat16)/32
            entries=[]
            for i,stem in enumerate(('transformer.transformer_blocks.0.attn.to_q',
                                     'lora_unet_blocks_0_attn_wq')):
                path=Path(tmp)/f'adapter{i}.safetensors'
                mx.save_safetensors(str(path),{stem+'.lora_down.weight':a,stem+'.lora_up.weight':b,
                                             stem+'.alpha':mx.array(1.)})
                plan=inspect_adapter(path,cp.transformer_shapes(CONFIG))
                entries.append({'path':str(path),'identity':plan['identity'],'strength_model':1. if i==0 else -.5})
            wrappers=apply_adapters(model,entries)
            expected=ybase+.5*((x@a.T)@b.T)
            expected=expected-.25*((x@a.T)@b.T)
            np.testing.assert_array_equal(as_float(model.blocks[0].attn.wq(x)),as_float(expected))
            np.testing.assert_array_equal(np.array(model.blocks[0].attn.wq.base.weight),wbase)
            wrappers[0]._entries[0]['schedule']={'factor':0.}
            update_schedules(wrappers,.5,lambda s,p:s['factor'])
            expected=ybase-.25*((x@a.T)@b.T)
            np.testing.assert_array_equal(as_float(model.blocks[0].attn.wq(x)),as_float(expected))

    def test_bad_adapter_is_rejected_before_model_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            model=Krea2Transformer(CONFIG);base=model.blocks[0].attn.wq
            path=Path(tmp)/'bad.safetensors'
            mx.save_safetensors(str(path),{'blocks.0.attn.wq.lora_A.weight':mx.ones((2,64)),
                'blocks.0.attn.wq.lora_B.weight':mx.ones((64,2)),
                'blocks.1.attn.wq.lora_A.weight':mx.ones((2,65)),
                'blocks.1.attn.wq.lora_B.weight':mx.ones((64,2))})
            with self.assertRaisesRegex(ValueError,'shape mismatch'):apply_adapters(model,[{'path':str(path)}])
            self.assertIs(model.blocks[0].attn.wq,base)

    def test_prepared_text_and_rope_equal_original_forward(self):
        mx.random.seed(42);model=Krea2Transformer(CONFIG)
        x=mx.random.normal((1,4,64));context=mx.random.normal((1,5,3,32));t=mx.array([.625])
        mask=mx.array([[1,1,0,0,1]],dtype=mx.bool_)
        context,mask,allvalid=compact_conditioning(context,mask)
        pos=image_positions(1,context.shape[1],2,2)
        valid=mx.ones((1,context.shape[1]+4),dtype=mx.bool_)
        original=model(x,context,t,pos,valid,all_tokens_valid=True,pad_to_multiple=0)
        fused=model.prepare_context(context);rope=model.prepare_rope(pos)
        prepared=model(x,context,t,pos,valid,all_tokens_valid=True,pad_to_multiple=0,
                       prepared_context=fused,prepared_rope=rope)
        np.testing.assert_array_equal(as_float(original),as_float(prepared))

    def test_tiny_forward_against_official_pytorch_reference(self):
        path=Path(os.environ.get('SDMLX_KREA_OFFICIAL_REFERENCE',
            Path(__file__).resolve().parents[2]/'krea2_lab/external_refs/krea-2-official/mmdit.py'))
        original_compile=torch.compile;torch.compile=lambda fn=None,**k:fn if fn is not None else lambda f:f
        try:
            spec=importlib.util.spec_from_file_location('_krea_suite_official',path)
            module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
        finally:torch.compile=original_compile
        def attention(q,k,v,mask=None,scale=None,gqa=False):
            out=torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask,scale=scale,enable_gqa=gqa)
            return out.transpose(1,2).reshape(out.shape[0],out.shape[2],-1)
        module.attention=attention
        torch.manual_seed(17)
        reference=module.SingleStreamDiT(module.SingleMMDiTConfig(**CONFIG.__dict__)) if hasattr(CONFIG,'__dict__') else \
            module.SingleStreamDiT(module.SingleMMDiTConfig(**{k:getattr(CONFIG,k) for k in CONFIG.__dataclass_fields__}))
        reference=reference.eval().float();model=Krea2Transformer(CONFIG)
        model.load_weights([(k,mx.array(v.detach().numpy())) for k,v in reference.state_dict().items()],strict=True)
        rng=np.random.default_rng(23)
        x=rng.normal(size=(1,4,64)).astype(np.float32);context=rng.normal(size=(1,3,3,32)).astype(np.float32)
        t=np.array([.625],dtype=np.float32);pos=as_float(image_positions(1,3,2,2));valid=np.ones((1,7),dtype=bool)
        with torch.no_grad():expected=reference(torch.from_numpy(x),torch.from_numpy(context),torch.from_numpy(t),torch.from_numpy(pos),torch.from_numpy(valid)).numpy()
        actual=model(mx.array(x),mx.array(context),mx.array(t),mx.array(pos),mx.array(valid),all_tokens_valid=True,pad_to_multiple=0)
        np.testing.assert_allclose(as_float(actual),expected,atol=2e-5,rtol=2e-5)


class SamplingAndSuiteTests(unittest.TestCase):
    def test_vae_flattened_gamma_preserves_rmsnorm_values_not_arbitrary_shapes(self):
        from ..krea2_native.vae import _compatible_vae_shape
        from sdmlx_qwen_native.models.qwen.model.qwen_vae.qwen_image_rms_norm import QwenImageRMSNorm
        for images,shape in ((True,(1,4,2,2)),(False,(1,4,1,2,2))):
            norm=QwenImageRMSNorm(4,images=images)
            expected_shape=norm.weight.shape
            norm.weight=mx.arange(4,dtype=mx.float32).reshape(expected_shape)+1
            x=mx.arange(16,dtype=mx.float32).reshape(shape)*.03
            expected=norm(x);norm.weight=norm.weight.reshape(4)
            np.testing.assert_array_equal(as_float(norm(x)),as_float(expected))
            self.assertTrue(_compatible_vae_shape('decoder.norm_out.weight',(4,),expected_shape))
            self.assertFalse(_compatible_vae_shape('decoder.conv_in.weight',(4,),expected_shape))
            self.assertFalse(_compatible_vae_shape('decoder.norm_out.weight',(8,),expected_shape))

    def test_vae_loader_krea_aio_dispatch_preserves_qwen_handle_route(self):
        with mock.patch.object(nodes,'sdmlx_vae_path',return_value=('selected-aio.safetensors','vae','selected-aio.safetensors')), \
             mock.patch.object(assets,'looks_like_checkpoint',return_value=True), \
             mock.patch.object(assets,'vae_matches',return_value=True):
            handle=nodes.SDMLX_VAELoader().load_vae('selected-aio.safetensors')[0]
            self.assertEqual(handle['type'],'krea2')
        self.assertEqual(nodes.sdmlx_runtime_family({'type':'qwen-image-edit'}),'qwen')
    def test_suite_cache_clear_releases_krea_and_low_memory_cleanup(self):
        from ..krea2_native import loader
        loader._transformer=Krea2Transformer(CONFIG);loader._transformer_key=('toy',)
        suite._CONDITIONING_CACHE['toy']=(mx.ones((1,1,3,32)),mx.ones((1,1),dtype=mx.bool_))
        removed,freed=nodes.clear_sdmlx_model_cache()
        self.assertGreaterEqual(removed['unet'],1)
        self.assertGreater(freed,0)
        self.assertIsNone(loader._transformer)
        self.assertFalse(suite._CONDITIONING_CACHE)
        with mock.patch.object(suite,'_sample_impl',return_value=(None,{})), \
             mock.patch.dict(nodes.MEMORY_CACHE_POLICY,{'mode':'low_memory'}), \
             mock.patch.object(loader,'clear_components') as clear:
            suite.sample()
            clear.assert_called_once()
    def test_complete_package_owns_source_and_survives_original_removal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path,_=fixture(tmp)
            def inspect(p,selection='auto'):return cp.inspect_checkpoint(p,selection,CONFIG)
            with mock.patch.object(assets,'clip_matches',return_value=True), \
                 mock.patch.object(assets,'vae_matches',return_value=True), \
                 mock.patch.object(assets,'inspect_checkpoint',side_effect=inspect):
                model,clip,vae=assets.prepare_checkpoint(path,Path(tmp)/'SDMLX','Krea 2 Turbo')
                package=Path(model['model_path']);manifest=json.loads((package/'manifest.json').read_text())
                self.assertEqual(package.name,path.stem+'.sdmlx')
                reused=assets.prepare_checkpoint(path,Path(tmp)/'SDMLX','Krea 2 Turbo')[0]
                self.assertEqual(reused['model_path'],str(package))
                raw=assets.prepare_checkpoint(path,Path(tmp)/'SDMLX','Krea 2 Raw')[0]
                self.assertEqual(Path(raw['model_path']).name,path.stem+'-2.sdmlx')
                # One AIO payload may serve three component readers without three copies.
                self.assertEqual(len(set(manifest['components'].values())),1)
                payload=package/manifest['components']['transformer']
                self.assertNotEqual(payload.stat().st_ino,path.stat().st_ino)
                self.assertEqual(payload.stat().st_nlink,1)
                path.unlink();loaded=assets.load_package(package)
                self.assertEqual(loaded[0]['variant'],'turbo')
                payload.write_bytes(payload.read_bytes()+b'changed')
                with self.assertRaisesRegex(ValueError,'changed'):assets.load_package(package)

    def test_package_component_identity_tracks_nested_shard_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);nested=root/'transformer';nested.mkdir()
            shard=nested/'model.safetensors';shard.write_bytes(b'one')
            before=assets._component_identity(root)
            shard.write_bytes(b'changed shard')
            self.assertNotEqual(assets._component_identity(root),before)

    def test_pipeline_directory_is_distilled_metadata_and_shard_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);transformer=root/'transformer';transformer.mkdir()
            path,_=fixture(transformer)
            (root/'model_index.json').write_text(json.dumps({'is_distilled':False}))
            descriptor=cp.inspect_checkpoint(root,config=CONFIG)
            self.assertEqual(descriptor['variant'],'raw')
            path.write_bytes(path.read_bytes())
            with self.assertRaisesRegex(ValueError,'shard'):cp.load_transformer(descriptor,CONFIG)

    def test_encoder_prefixes_and_tokenizer_contract(self):
        from ..krea2_native.text_encoder import _normalize_key,tokenize_prompts,PREFIX,SUFFIX
        from tokenizers import Tokenizer
        tokenizer=Tokenizer.from_file(str(assets.TOKENIZER))
        self.assertEqual(len(tokenizer.encode(PREFIX).ids),34)
        self.assertEqual(len(tokenizer.encode(SUFFIX).ids),5)
        ids,valid=tokenize_prompts(tokenizer,tokenizer.token_to_id('<|endoftext|>'),['','a gold watch','äö 日本語'])
        self.assertEqual(ids.shape,(3,546))
        self.assertTrue(np.all(valid[:,-5:]))
        self.assertEqual(_normalize_key('text_encoders.qwen3vl_4b.transformer.model.language_model.layers.0.self_attn.q_proj.weight'),
                         'layers.0.self_attn.q_proj.weight')

    def test_conditioning_cache_reuses_identity_and_reloads_replaced_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'clip.safetensors';path.write_bytes(b'placeholder')
            token=Path(tmp)/'tokenizer.json';token.write_bytes(b'tokenizer-placeholder')
            c={'text':'prompt','clip':{}}
            encoder=mock.Mock(return_value=(mx.ones((1,3,3,32)),mx.array([[1,0,1]],dtype=mx.bool_)))
            suite._CONDITIONING_CACHE.clear()
            with mock.patch.object(suite,'resolve_clip',return_value=(str(path),str(token))), \
                 mock.patch.object(native_loader,'get_text_encoder',return_value=encoder) as loader, \
                 mock.patch.object(native_loader,'release_transformer') as release, \
                 mock.patch.object(native_loader,'release_vae'):
                suite.encoded_conditioning(c,lambda:None);suite.encoded_conditioning(c,lambda:None)
                self.assertEqual(loader.call_count,1);self.assertEqual(release.call_count,1)
                path.write_bytes(b'replaced-content')
                suite.encoded_conditioning(c,lambda:None)
                self.assertEqual(loader.call_count,2)
            suite._CONDITIONING_CACHE.clear()

    def test_standard_advanced_existing_nodes_route_and_graph_schemas(self):
        model={'model_family':'krea2'};vae={'type':'krea2'};condition={'model_family':'krea2'}
        latent={'samples':torch.zeros((1,4,8,8))}
        with mock.patch.object(suite,'sample',return_value=('image','latent')) as sample:
            out=nodes.SDMLX_KSampler().sample(model,vae,condition,condition,latent,42,8,1.,'euler','simple',
                False,1.,'None',1.,'off',False)
            self.assertEqual(out,('image','latent'))
            self.assertEqual(sample.call_args.kwargs['decode'],True)
            out=nodes.SDMLX_KSamplerAdvanced().sample(model,vae,condition,condition,latent,False,42,8,1.,
                'heun','simple',False,1,4,'None',1.,'off','enable',False)
            self.assertEqual(out,('image','latent'))
            self.assertFalse(sample.call_args.kwargs['add_noise'])
            self.assertTrue(sample.call_args.kwargs['return_with_leftover_noise'])
        import folder_paths
        spec=importlib.util.spec_from_file_location('_krea2_comfy_schema',Path(folder_paths.__file__).parent/'nodes.py')
        comfy_nodes=importlib.util.module_from_spec(spec);spec.loader.exec_module(comfy_nodes)
        registry={**comfy_nodes.NODE_CLASS_MAPPINGS,**NODE_CLASS_MAPPINGS}
        with mock.patch.dict(sys.modules,{'nodes':comfy_nodes}):
            from comfy_extras.nodes_sd3 import EmptySD3LatentImage
            from comfy_extras.nodes_post_processing import ImageScaleToTotalPixels
        registry.update(EmptySD3LatentImage=EmptySD3LatentImage,ImageScaleToTotalPixels=ImageScaleToTotalPixels)
        workflow_root=Path(__file__).resolve().parents[1]/'resources/workflows/krea2'
        for filename in workflow_root.glob('*_api.json'):
            graph=json.loads(filename.read_text())
            for node in graph.values():
                cls=registry[node['class_type']];schema=cls.INPUT_TYPES()
                self.assertTrue(set(schema.get('required',{}))<=set(node['inputs']),filename.name)
                for key,value in node['inputs'].items():
                    if isinstance(value,list):
                        source=registry[graph[value[0]]['class_type']]
                        expected={**schema.get('required',{}),**schema.get('optional',{})}[key][0]
                        self.assertIn(source.RETURN_TYPES[value[1]],expected.split(','))

    def test_flow_integrators_match_installed_comfy_with_identical_noise(self):
        from comfy.k_diffusion import sampling
        from comfy.model_sampling import CONST
        shape=(1,2,3);initial=np.arange(6,dtype=np.float32).reshape(shape)/6
        sigmas=torch.tensor([1.,.7,.3,0.]);noise=np.full(shape,.2,dtype=np.float32)
        class Model:
            def __init__(self):self.inner_model=SimpleNamespace(model_patcher=SimpleNamespace(get_model_object=lambda k:CONST()))
            def __call__(self,x,t,**kw):return x-t.reshape(-1,1,1)*(.2*x+.1*t.reshape(-1,1,1))
        for sampler in ('euler','heun','dpmpp_2m','euler_ancestral','lcm'):
            name='sample_euler_ancestral_RF' if sampler=='euler_ancestral' else 'sample_'+sampler
            kwargs={'disable':True}
            if sampler in ('euler_ancestral','lcm'):kwargs['noise_sampler']=lambda a,b:torch.from_numpy(noise)
            expected=getattr(sampling,name)(Model(),torch.from_numpy(initial),sigmas,**kwargs).numpy()
            actual=integrate(lambda x,t,i:.2*x+.1*t,mx.array(initial),sigmas.tolist(),sampler,
                             lambda i:mx.array(noise))
            np.testing.assert_allclose(as_float(actual),expected,atol=2e-7,rtol=2e-6,err_msg=sampler)

    def test_all_existing_schedulers_and_raw_size_shift(self):
        from comfy.model_sampling import ModelSamplingFlux
        from comfy.samplers import calculate_sigmas
        for scheduler in nodes.SCHEDULERS:
            actual,mu=suite.sampling_sigmas({'variant':'turbo'},512,768,8,scheduler)
            ms=ModelSamplingFlux();ms.set_parameters(shift=1.15)
            np.testing.assert_array_equal(actual,calculate_sigmas(ms,scheduler,8).numpy())
        self.assertNotEqual(suite.sampling_sigmas({'variant':'raw'},512,512,8,'simple')[1],
                            suite.sampling_sigmas({'variant':'raw'},1024,1024,8,'simple')[1])

    def test_family_boundaries_shared_vae_and_schema(self):
        model={'model_family':'krea2'};cond={'model_family':'krea2'}
        self.assertEqual(nodes.sdmlx_runtime_family(model),'krea2')
        with self.assertRaisesRegex(RuntimeError,'contradictory'):
            nodes.sdmlx_runtime_family({'model_family':'krea2','type':'sdxl'})
        for vae in ({'type':'krea2'},{'type':'qwen-image-edit'}):
            self.assertEqual(nodes.require_sdmlx_runtime_pairing('test',model,allowed={'krea2'},vae=vae,positive=cond),'krea2')
        with self.assertRaises(RuntimeError):nodes.require_sdmlx_runtime_pairing('test',model,allowed={'krea2'},vae={'type':'flux'})
        with self.assertRaises(RuntimeError):nodes.require_sdmlx_runtime_pairing('test',model,allowed={'sdxl','qwen'})
        self.assertIn('krea2',nodes.SDMLX_CLIPLoader.INPUT_TYPES()['required']['type'][0])
        loader_schema=nodes.SDMLX_LoaderUniversal.INPUT_TYPES()
        self.assertNotIn('source_contract',loader_schema['required'])
        self.assertTrue(set(assets.SOURCE_CONTRACTS)<=set(loader_schema['optional']['source_contract'][0]))
        from ..krea2_reference_nodes import NODE_CLASS_MAPPINGS as reference_nodes
        self.assertEqual({k for k in NODE_CLASS_MAPPINGS if 'Krea' in k},set(reference_nodes))

    def test_tiny_suite_forward_cfg_partial_img2img_mask_and_negative_fastpath(self):
        model=Krea2Transformer(CONFIG)
        cond={'model_family':'krea2','context':mx.ones((1,3,3,32))*.01,
              'mask':mx.ones((1,3),dtype=mx.bool_)}
        handle={'model_family':'krea2','checkpoint':{},'variant':'turbo','loras':[]}
        initial=torch.ones((1,16,8,8))*.125
        with mock.patch.object(native_loader,'get_transformer',return_value=(model,[])), \
             mock.patch('comfy.model_management.unload_all_models'):
            for cfg in (1.,4.5,-1.):
                _,out=suite.sample(handle,None,cond,cond,{'samples':initial},42,3,cfg,'euler','simple',.5,decode=False)
                self.assertEqual(out['samples'].shape,initial.shape)
                self.assertTrue(torch.isfinite(out['samples']).all())
            batched={**cond,'context':mx.ones((2,3,3,32))*.01,
                     'mask':mx.array([[1,0,1],[0,1,1]],dtype=mx.bool_)}
            _,out=suite.sample(handle,None,batched,batched,{'samples':initial.repeat(2,1,1,1)},
                               42,3,4.5,'euler','simple',decode=False)
            self.assertEqual(out['samples'].shape,(2,16,8,8))
            self.assertTrue(torch.isfinite(out['samples']).all())
            self.assertFalse(torch.equal(out['samples'][0],out['samples'][1]))
            _,out=suite.sample(handle,None,cond,None,{'samples':initial,'noise_mask':torch.zeros((1,8,8))},
                               42,3,1.,'heun','simple',decode=False)
            np.testing.assert_array_equal(out['samples'].numpy(),initial.numpy())
            _,out=suite.sample(handle,None,cond,None,{'samples':initial},42,3,1.,'euler','simple',
                               add_noise=False,start_at_step=1,end_at_step=2,return_with_leftover_noise=True,decode=False)
            self.assertEqual(out['model_family'],'krea2')
        # Empty Comfy canvas dimensions can exceed the old arbitrary Lab cap.
        self.assertEqual(suite.canvas_latent({'samples':torch.zeros((1,4,8,300))}).shape,(1,16,8,300))
        with self.assertRaisesRegex(ValueError,'SDXL'):suite.canvas_latent({'samples':torch.ones((1,4,8,8))})


if __name__=='__main__':unittest.main()

class KreaSharedComponentsTests(unittest.TestCase):
    def test_shared_files_are_referenced_and_original_checkpoint_can_be_deleted(self):
        from .. import shared_component_reference as refs
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            checkpoint,_=fixture(tmp)
            text_root=root/'text_encoders';text_root.mkdir()
            vae_root=root/'vae';vae_root.mkdir()
            text=text_root/'encoder.safetensors';text.write_bytes(b'text')
            vae=vae_root/'qwen-vae.safetensors';vae.write_bytes(b'vae')
            def inspect(p,selection='auto'):return cp.inspect_checkpoint(p,selection,CONFIG)
            def roots(category):return [text_root.resolve()] if category=='text_encoders' else [vae_root.resolve()]
            with mock.patch.object(assets,'clip_matches',return_value=True), \
                 mock.patch.object(assets,'vae_matches',return_value=True), \
                 mock.patch.object(assets,'inspect_checkpoint',side_effect=inspect), \
                 mock.patch.object(refs,'roots',side_effect=roots), \
                 mock.patch.object(assets,'handles_from_checkpoint',side_effect=lambda p,s:
                     (assets.model_handle(p,s),assets.clip_handle(text),assets.vae_handle(vae))):
                model,clip,vae_handle=assets.prepare_checkpoint(checkpoint,root/'SDMLX','Krea 2 Turbo')
                package=Path(model['model_path'])
                manifest=json.loads((package/'manifest.json').read_text())
                self.assertEqual(manifest['package_format'],assets.SHARED_FORMAT)
                self.assertEqual(clip['path'],str(text.resolve()))
                self.assertEqual(vae_handle['path'],str(vae.resolve()))
                self.assertFalse((package/'text_encoder').exists())
                self.assertFalse((package/'vae').exists())
                icon=package/'Icon\r'; icon.write_bytes(b'finder icon')
                assets.load_package(package)
                icon.unlink(); icon.symlink_to(text)
                with self.assertRaisesRegex(ValueError,'inventory mismatch'):
                    assets.load_package(package)
                icon.unlink()
                checkpoint.unlink()
                self.assertEqual(assets.load_package(package)[1]['path'],str(text.resolve()))
                text.write_bytes(b'different')
                with self.assertRaisesRegex(ValueError,'changed'):
                    assets.load_package(package)
