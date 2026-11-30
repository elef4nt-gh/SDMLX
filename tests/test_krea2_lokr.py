"""Linear LoKr oracle checks; tiny tensors and real files, no full checkpoints."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
import mlx.core as mx
from mlx import nn
from comfy.weight_adapter.lokr import LoKrAdapter
from ..krea2_native.lora import inspect_adapter, apply_adapters, update_schedules
from ..krea2_native.checkpoints import transformer_shapes
from ..krea2_native.transformer import Krea2Transformer
from .test_krea2_suite import CONFIG, as_float


def factors(mode):
    rng=np.random.default_rng(19)
    def a(shape):return mx.array(rng.normal(0,.1,shape).astype(np.float32))
    result={}
    for n,shape,rank in ((1,(4,8),2),(2,(16,8),3)):
        stem=f'lokr_w{n}'
        if n in mode:result.update({stem+'_a':a((shape[0],rank)),stem+'_b':a((rank,shape[1]))})
        else:result[stem]=a(shape)
    return result


class LoKrTests(unittest.TestCase):
    def test_all_factor_forms_match_comfy_weight_oracle(self):
        for mode in ((),(1,),(2,),(1,2)):
            for alpha in (None,5.):
                with self.subTest(mode=mode,alpha=alpha), tempfile.TemporaryDirectory() as tmp:
                    model=Krea2Transformer(CONFIG);base=model.blocks[0].attn.wq
                    raw=factors(mode);prefix='diffusion_model.blocks.0.attn.wq'
                    data={prefix+'.'+k:v for k,v in raw.items()}
                    if alpha is not None:data[prefix+'.alpha']=mx.array(alpha)
                    path=Path(tmp)/'community.safetensors';mx.save_safetensors(str(path),data)
                    torch_data={k:torch.from_numpy(as_float(v)) for k,v in data.items()}
                    oracle=LoKrAdapter.load(prefix,torch_data,alpha,None)
                    delta=oracle.calculate_weight(torch.zeros((64,64)),prefix,-.75,1.,None,lambda x:x)
                    x=mx.array(np.random.default_rng(4).normal(size=(2,3,64)).astype(np.float32))
                    expected=as_float(base(x))+torch.nn.functional.linear(torch.from_numpy(as_float(x)),delta).numpy()
                    wrappers=apply_adapters(model,[{'path':str(path),'strength_model':-.75}])
                    self.assertEqual(wrappers[0]._entries[0]['kind'],'lokr')
                    np.testing.assert_allclose(as_float(model.blocks[0].attn.wq(x)),expected,atol=2e-6,rtol=2e-5)

    def test_quantized_base_mixed_stack_schedules_and_bf16(self):
        with tempfile.TemporaryDirectory() as tmp:
            model=Krea2Transformer(CONFIG)
            nn.quantize(model,group_size=32,bits=8,class_predicate=lambda p,m:p=='blocks.0.attn.wq')
            base=model.blocks[0].attn.wq
            original=[np.array(getattr(base,k)).copy() for k in ('weight','scales','biases')]
            x=mx.ones((1,3,64),dtype=mx.bfloat16)*.25;y=base(x)
            a=mx.ones((2,64),dtype=mx.bfloat16)/64;b=mx.ones((64,2),dtype=mx.bfloat16)/64
            lp=Path(tmp)/'lora.safetensors';kp=Path(tmp)/'lokr.safetensors'
            mx.save_safetensors(str(lp),{'blocks.0.attn.wq.lora_A.weight':a,'blocks.0.attn.wq.lora_B.weight':b})
            data=factors(())
            mx.save_safetensors(str(kp),{'lora_unet_blocks_0_attn_wq.'+k:v for k,v in data.items()})
            entries=[{'path':str(lp),'strength_model':.5}, {'path':str(kp),'strength_model':-.25,'schedule':{'x':1}}]
            wrappers=apply_adapters(model,entries)
            expected=y+(.5*((x@a.T)@b.T)).astype(y.dtype)
            delta=mx.array(np.kron(as_float(data['lokr_w1']),as_float(data['lokr_w2']))).astype(mx.bfloat16)
            np.testing.assert_allclose(as_float(model.blocks[0].attn.wq(x)),as_float(expected-.25*(x@delta.T)),atol=.003,rtol=.03)
            update_schedules(wrappers,1.,lambda s,p:0.)
            np.testing.assert_array_equal(as_float(model.blocks[0].attn.wq(x)),as_float(expected))
            for key,before in zip(('weight','scales','biases'),original):
                np.testing.assert_array_equal(np.array(getattr(base,key)),before)

    def test_malformed_rejected_before_mutation(self):
        cases=[{'lokr_w1':mx.ones((4,8))},
               {'lokr_w1':mx.ones((4,8)),'lokr_w2':mx.ones((15,8))},
               {**factors(()),'lokr_w1_a':mx.ones((4,2))},
               {**factors(()),'lokr_t2':mx.ones((2,2,1,1))},
               {**factors(()),'dora_scale':mx.ones((64,))},
               {**factors(()),'lora_A.weight':mx.ones((2,64))},
               {**factors(()),'alpha':mx.ones((2,))},
               {**factors(()),'lokr_w2':mx.full((16,8),float('nan'))}]
        for data in cases:
            with self.subTest(keys=list(data)),tempfile.TemporaryDirectory() as tmp:
                model=Krea2Transformer(CONFIG);base=model.blocks[0].attn.wq
                path=Path(tmp)/'bad.safetensors'
                mx.save_safetensors(str(path),{'blocks.0.attn.wq.'+k:v for k,v in data.items()})
                with self.assertRaises(ValueError):apply_adapters(model,[{'path':str(path)}])
                self.assertIs(model.blocks[0].attn.wq,base)

    def test_text_schedule_and_file_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            model=Krea2Transformer(CONFIG);path=Path(tmp)/'text.safetensors'
            mx.save_safetensors(str(path),{'txtmlp.1.lokr_w1':mx.ones((1,1)),
                'txtmlp.1.lokr_w2':mx.ones(model.txtmlp[1].weight.shape)*.01})
            plan=inspect_adapter(path,transformer_shapes(CONFIG))
            entry={'path':str(path),'identity':plan['identity'],'strength_model':1.,'schedule':{'x':1}}
            wrappers=apply_adapters(model,[entry])
            self.assertTrue(update_schedules(wrappers,.5,lambda s,p:.5))
            self.assertFalse(update_schedules(wrappers,.5,lambda s,p:.5))
            path.touch()
            with self.assertRaisesRegex(ValueError,'replaced'):apply_adapters(model,[entry])
