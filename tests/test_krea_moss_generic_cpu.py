"""Native Comfy family-boundary tests with tiny CPU tensors, no model weights."""
import ast
import importlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import mlx.core as mx
import numpy as np
import torch

mx.set_default_device(mx.cpu)
torch.set_default_device('cpu')
torch.set_num_threads(1)
SUITE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SUITE))
from native_samplers.host import prepare_plan


def module(name,**values):
    result=types.ModuleType(name);result.__path__=[]
    result.__dict__.update(values)
    return result


def extract(path,names,namespace):
    tree=ast.parse(path.read_text())
    tree.body=[n for n in tree.body if getattr(n,'name',None) in names]
    exec(compile(tree,str(path),'exec'),namespace)
    return namespace


def native_modules():
    record=json.loads((SUITE/'tests/fixtures/native_samplers_comfy.json').read_text())
    names=('comfy','comfy.model_sampling','comfy.k_diffusion','comfy.k_diffusion.sampling','comfy.samplers',
           'comfy.model_management','comfy.utils')
    modules={name:module(name) for name in names}
    for name in names:
        if '.' in name:
            parent,child=name.rsplit('.',1);setattr(modules[parent],child,modules[name])
    common={'torch':torch,'math':math,'comfy':modules['comfy'],'detail':lambda *a:None,
        'trange':lambda n,disable=None:range(n),
        'utils':types.SimpleNamespace(append_dims=lambda x,n:x.reshape(x.shape+(1,)*(n-x.ndim)))}
    for name,path in (('comfy.model_sampling','comfy/model_sampling.py'),
                      ('comfy.k_diffusion.sampling','comfy/k_diffusion/sampling.py'),
                      ('comfy.samplers','comfy/samplers.py')):
        modules[name].__dict__.update(common)
        exec(compile(record['files'][path]['definitions'],path,'exec'),modules[name].__dict__)
    modules['comfy.model_management'].__dict__.update(get_torch_device=lambda:torch.device('cpu'),
        unload_all_models=lambda:None,throw_exception_if_processing_interrupted=lambda:None)
    modules['comfy.utils'].ProgressBar=lambda total:types.SimpleNamespace(update_absolute=lambda *a:None)
    return modules


def value(x):return np.array(x.astype(mx.float32))


class FamilyBoundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules=native_modules()
        cls.ms=cls.modules['comfy.model_sampling']
        cls.native=cls.modules['comfy.k_diffusion.sampling']
        cls.samplers=cls.modules['comfy.samplers']

    def krea(self,sampler,*,start=0,end=4,leftover=False,add_noise=True,mask=False,cfg=1.,source=None):
        prefix='_krea_generic_cpu'
        shape=(1,16,4,4)
        raw=np.array([1.,.75,.5,.25,0.],np.float32)
        selected=raw[start:end+1].copy()
        if not leftover:selected[-1]=0
        class Flow(self.ms.ModelSamplingFlux,self.ms.CONST):pass
        flow=Flow();flow.set_parameters(shift=1.15)
        initial=torch.full(shape,.25) if source is None else source
        noise=torch.arange(np.prod(shape),dtype=torch.float32).reshape(shape)/256
        noise=noise if add_noise else torch.zeros_like(noise)
        mask_tensor=torch.ones((1,1,4,4));mask_tensor[:,:,:,2:]=0
        model_inputs=[];native_inputs=[];outputs=[];schedule_calls=[]
        # Import only the real tensor packing helpers and integrator, never Suite __init__.
        packages={prefix:module(prefix),prefix+'.krea2_native':module(prefix+'.krea2_native')}
        packages[prefix].__path__=[str(SUITE)]
        packages[prefix+'.krea2_native'].__path__=[str(SUITE/'krea2_native')]
        packages[prefix+'.native_samplers']=importlib.import_module('native_samplers')
        packages[prefix+'.native_samplers.host']=importlib.import_module('native_samplers.host')
        packages[prefix+'.native_samplers.mlx']=importlib.import_module('native_samplers.mlx')
        with mock.patch.dict(sys.modules,self.modules|packages):
            packing=importlib.import_module(prefix+'.krea2_native.sampling')
            integration=importlib.import_module(prefix+'.krea2_native.integrators')
            class Transformer:
                def prepare_context(self,context,mask):return context
                def prepare_rope(self,positions):return (mx.zeros((1,)),mx.zeros((1,)))
                def __call__(self,x,context,t,*a,**kw):
                    self_dtype=x.dtype
                    if self_dtype!=mx.bfloat16:raise AssertionError('Krea network input changed precision')
                    model_inputs.append(value(x))
                    return mx.full(x.shape,.123 if float(context[0,0,0])>0 else -.321,dtype=mx.bfloat16)
            transformer=Transformer()
            modules={prefix+'.nodes':module('nodes',MEMORY_CACHE_POLICY={'mode':'normal'},
                        schedule_effective_strength=lambda *a:1.),
                prefix+'.krea2_native.loader':module('loader',get_text_encoder=None,
                    release_text_encoder=lambda:None,get_transformer=lambda *a:(transformer,[]),
                    release_transformer=lambda:None,release_vae=lambda:None,get_vae=None),
                prefix+'.krea2_native.vae':module('vae',decode_latent=None),
                prefix+'.krea2_native.diagnostics':module('diagnostics',PhaseProfile=None,enabled=lambda n:False,
                    REFERENCE_KV_CACHE=types.SimpleNamespace(clear=lambda:None),reference_fingerprint=None),
                prefix+'.krea2_reference_nodes':module('references',prepare_reference_sources=lambda m,c,h,w:[None]*len(c),
                    pack_job=lambda *a:None),
                prefix+'.krea2_native.reference':module('reference',reference_bias=None,forward_reference=None,
                    precompute_reference_kv=None,adapter_state=None,prepare_reference_rope=None)}
            def integrate(*a,**kw):
                result=integration.integrate(*a,**kw);outputs.append(value(result));return result
            scope={'__package__':prefix,'mx':mx,'np':np,'torch':torch,'math':math,'os':os,'FAMILY':'krea2',
                'canvas_latent':lambda latent:mx.array(latent['samples'].numpy()).astype(mx.bfloat16),
                'sampling_sigmas':lambda *a:(tuple(float(s) for s in raw),1.15),'as_mlx':lambda x:mx.array(np.asarray(x)),
                'compact_conditioning':lambda c,m:(c,m,True),'image_positions':packing.image_positions,
                'patchify':packing.patchify,'unpatchify':packing.unpatchify,
                'seeded_noise':lambda *a:mx.array(torch.arange(np.prod(shape)).reshape(shape).float().numpy()/256).astype(mx.bfloat16),
                'update_schedules':lambda w,f,s:(schedule_calls.append(f) or False),
                'pairwise_valid_mask':None,'integrate':integrate}
            extract(SUITE/'krea2_nodes.py',{'_sample_impl'},scope)
            positive={'model_family':'krea2','context':np.ones((1,2,1),np.float32),'mask':np.ones((1,2),bool)}
            negative={**positive,'context':-positive['context']}
            latent={'samples':initial}
            if mask:latent['noise_mask']=mask_tensor[:,0]
            with mock.patch.dict(sys.modules,modules):
                image,out=scope['_sample_impl']({'model_family':'krea2','checkpoint':{},'variant':'turbo'},None,
                    positive,negative,latent,43,4,cfg,sampler,'simple',start_at_step=start,end_at_step=end,
                    return_with_leftover_noise=leftover,add_noise=add_noise,decode=False)
            self.assertIsNone(image)
            self.assertEqual(schedule_calls,[(start+i)/3 for i in range(end-start)])
            class Wrapper:
                def __init__(self):
                    self.inner_model=types.SimpleNamespace(model_sampling=flow,
                        scale_latent_inpaint=lambda x,sigma,noise,latent_image,**kw:flow.noise_scaling(sigma,noise,latent_image))
                    self.model_patcher=types.SimpleNamespace(get_model_object=lambda name:flow,model=object())
                    self.cfg=cfg
                def __call__(self,x,sigma,**kw):
                    native_inputs.append(x.to(torch.bfloat16).float().numpy())
                    positive=flow.calculate_denoised(sigma,torch.full_like(x,.123).to(torch.bfloat16).float(),x)
                    negative=flow.calculate_denoised(sigma,torch.full_like(x,-.321).to(torch.bfloat16).float(),x)
                    return negative if cfg==0 else positive if cfg==1 else negative+(positive-negative)*cfg
            function=getattr(self.native,'sample_'+sampler)
            expected=self.samplers.KSAMPLER(function).sample(Wrapper(),torch.from_numpy(selected),
                {'seed':43},None,noise,initial,mask_tensor if mask else None,disable_pbar=True)
            # Before the public BF16 output conversion, compare the integrator to
            # native KSAMPLER (which owns mask wrapping and inverse scaling).
            got=packing.unpatchify(mx.array(outputs[0]),2,2)
            if selected[-1]>0:got=got/(1-float(selected[-1]))
            np.testing.assert_allclose(value(got),expected.numpy(),atol=3e-6,rtol=3e-6)
            np.testing.assert_allclose(out['samples'].numpy(),expected.to(torch.bfloat16).float().numpy(),atol=.008,rtol=0)
            # Full flow evaluation order including mask input and CFG branches.
            expected_inputs=[value(packing.patchify(mx.array(x))) for x in native_inputs]
            if cfg not in (0.,1.):expected_inputs=[x for x in expected_inputs for _ in (0,1)]
            for got,wanted in zip(model_inputs,expected_inputs):np.testing.assert_array_equal(got,wanted)
            return out['samples']

    def test_krea_full_and_cfg_keep_network_bf16(self):
        for sampler in ('er_sde','res_multistep'):
            for cfg in (0.,1.,2.7):
                with self.subTest(sampler=sampler,cfg=cfg):self.krea(sampler,cfg=cfg)

    def test_krea_native_masks_match_comfy_x0_wrapper(self):
        for sampler in ('er_sde','res_multistep'):
            with self.subTest(sampler=sampler):self.krea(sampler,mask=True)

    def test_krea_advanced_positive_terminal_and_no_noise_scaling(self):
        for sampler in ('er_sde','res_multistep'):
            for add_noise in (False,True):
                with self.subTest(sampler=sampler,add_noise=add_noise):
                    self.krea(sampler,start=1,end=3,leftover=True,add_noise=add_noise,mask=True)

    def test_krea_chained_advanced_applies_inverse_once_per_segment(self):
        for sampler in ('er_sde','res_multistep'):
            with self.subTest(sampler=sampler):
                source=self.krea(sampler,end=2,leftover=True,mask=True)
                self.krea(sampler,start=2,add_noise=False,mask=True,source=source)

    def test_moss_res_keeps_native_cfg_preview_and_step_inputs(self):
        name='_moss_generic_cpu';package=module(name);package.__path__=[str(SUITE/'moss_native')]
        with mock.patch.dict(sys.modules,self.modules|{name:package}):
            sampling=importlib.import_module(name+'.sampling')
            class Flow(self.ms.ModelSamplingDiscreteFlow,self.ms.CONST):pass
            flow=Flow(types.SimpleNamespace(sampling_settings={'shift':5.,'multiplier':1.}))
            raw=np.array([1.,.8,.5,.2,0.],np.float32)
            plan=prepare_plan('res_multistep',raw,flow,device='cpu')
            for cfg in (0.,1.,2.5,1.+5e-10):
                with self.subTest(cfg=cfg):
                    initial=np.arange(128,dtype=np.float32).reshape(1,128,1,1)/128
                    native_in=[];actual_in=[];previews=[];progress=[]
                    def denoiser(x,sigma,**kw):
                        native_in.append(x.clone().numpy())
                        pos=flow.calculate_denoised(sigma,torch.full_like(x,.125),x)
                        neg=torch.zeros_like(pos) if math.isclose(cfg,1.) else flow.calculate_denoised(sigma,torch.full_like(x,-.25),x)
                        return neg+(pos-neg)*cfg
                    denoiser.inner_model=types.SimpleNamespace(model_patcher=types.SimpleNamespace(get_model_object=lambda name:flow))
                    expected=self.native.sample_res_multistep(denoiser,torch.from_numpy(initial.copy()),torch.from_numpy(raw),disable=True)
                    def model(x,t,context,mask,**kw):
                        if context=='positive':actual_in.append(value(x))
                        return mx.full(x.shape,.125 if context=='positive' else -.25,dtype=mx.bfloat16)
                    result=sampling.sample(model,mx.array(initial),('positive',None),None if math.isclose(cfg,1.) else ('negative',None),
                        sampling.Recipe(steps=4,cfg=cfg),curve=raw,execution_contract='comfy-moss-t2i-v1',
                        sampler_name='res_multistep',res_multistep_coefficients=plan['coefficients'],
                        timestep_features=np.zeros((4,1,256),np.float32),positive_rotary=object(),negative_rotary=object(),
                        preview_callback=lambda i,n,x:previews.append(value(x)),callback=lambda i,n:progress.append((i,n)))
                    np.testing.assert_allclose(value(result),expected.numpy(),atol=3e-6,rtol=3e-6)
                    for got,wanted in zip(actual_in,native_in):np.testing.assert_allclose(got,wanted,atol=3e-6,rtol=3e-6)
                    self.assertEqual(len(previews),4);self.assertEqual(progress,[(i,4) for i in range(1,5)])

    def test_moss_res_parent_worker_transport_needs_no_noise_file(self):
        prefix='_moss_res_route';native=module('_moss_res_core');native.__path__=[str(SUITE/'moss_native')]
        shape=(1,128,1,1);curve=np.array([1.,.7,.2,0.],np.float32)
        class Flow(self.ms.ModelSamplingDiscreteFlow,self.ms.CONST):pass
        flow=Flow(types.SimpleNamespace(sampling_settings={'shift':5.,'multiplier':1.}))
        with mock.patch.dict(sys.modules,self.modules|{'_moss_res_core':native}):
            sampling=importlib.import_module('_moss_res_core.sampling')
            inputs=importlib.import_module('_moss_res_core.comfy_inputs')
            plan=prepare_plan('res_multistep',curve,flow,device='cpu')
            transported={}
            def run(request,arrays,interrupt,progress,**options):
                self.assertEqual(options,{})
                self.assertEqual(request['sampler_name'],'res_multistep')
                np.testing.assert_array_equal(arrays['res_multistep_coefficients'],plan['coefficients'])
                self.assertNotIn('er_sde_coefficients',arrays)
                transported.update(request=request,arrays=arrays)
                return {'latent':np.zeros(shape,np.float32)}
            modules={prefix:module(prefix,__path__=[str(SUITE)]),prefix+'.moss_native':module(prefix+'.moss_native'),
                prefix+'.moss_native.sampling':sampling,prefix+'.moss_native.comfy_inputs':inputs,
                prefix+'.nodes':module('nodes',MEMORY_CACHE_POLICY={'mode':'normal'}),
                prefix+'.moss_native.backend':module('backend',run=run),
                prefix+'.moss_native.lora':module('lora',inspect_adapter=mock.Mock(),merge_comfy_adapters=mock.Mock()),
                prefix+'.moss_native.model':module('model',load_transformer=mock.Mock(return_value=object()))}
            scope={'__package__':prefix,'math':math,'np':np,'mx':mx,'torch':torch,'FAMILY':'moss-image',
                'verify':mock.Mock(),'resolve_vae':mock.Mock(),'canvas_shape':lambda l:shape,
                'seeded_noise':lambda *a:mx.zeros(shape),
                'encode_conditions':lambda *a:[(mx.zeros((1,2,3)),np.ones((1,2),bool))],
                'release_memory':mock.Mock(),'vae_execute':mock.Mock()}
            extract(SUITE/'moss_nodes.py',{'as_mlx','sample'},scope)
            with mock.patch.dict(sys.modules,modules),mock.patch.object(inputs,'model_precision',return_value='bf16'), \
                 mock.patch.object(inputs,'sampling_curve',return_value=curve), \
                 mock.patch.object(inputs,'prepare_sampler',return_value=plan), \
                 mock.patch.object(inputs,'derived_inputs',return_value=({'timestep_features':np.zeros((3,1,256),np.float32),
                        'positive_rotary_sin_cos':np.zeros((1,4,128),np.float32)},'float16')):
                scope['sample']({'path':'unopened-model'},{},{},{},{'samples':mx.zeros((1,4,2,2))},42,3,1.,'res_multistep','simple',decode=False)
            def sample(*args,**kwargs):
                self.assertEqual(kwargs['sampler_name'],'res_multistep')
                self.assertNotIn('er_sde_noise',kwargs)
                np.testing.assert_array_equal(kwargs['res_multistep_coefficients'],plan['coefficients'])
                return mx.zeros(shape)
            worker_scope={'__package__':prefix+'.moss_native','Path':Path,'np':np,'mx':mx,'json':json,'math':math,'os':os,
                'version':lambda name:{'mlx':'0.32.2','mlx-vlm':'0.7.4','transformers':'5.14.0'}[name]}
            extract(SUITE/'moss_native/worker.py',{'main'},worker_scope)
            with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules,modules), \
                 mock.patch.object(sampling,'sample',side_effect=sample) as called:
                root=Path(directory)
                (root/'request.json').write_text(json.dumps(transported['request']))
                np.savez(root/'input.npz',**transported['arrays'])
                worker_scope['main'](root)
                called.assert_called_once()
                self.assertTrue((root/'result.npz').is_file())


if __name__=='__main__':unittest.main(verbosity=2)
