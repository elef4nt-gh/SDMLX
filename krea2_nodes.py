"""Krea 2 through existing Suite sockets; reference-only nodes live separately."""
import math
import os
import numpy as np
import torch
import mlx.core as mx
from collections import OrderedDict

from .krea2_assets import FAMILY, resolve_clip, resolve_vae
from .krea2_native.sampling import (compact_conditioning,seeded_noise,patchify,unpatchify,image_positions)
from .krea2_native.transformer import pairwise_valid_mask
from .krea2_native.integrators import integrate
from .krea2_native.lora import inspect_adapter,update_schedules

_CONDITIONING_CACHE=OrderedDict()


def encoded_conditioning(condition, interrupt):
    from .krea2_native.checkpoints import identity
    from .krea2_native.text_encoder import _source_files
    from .krea2_native.loader import get_text_encoder,release_transformer,release_vae
    path,tokenizer=resolve_clip(condition['clip'])
    from .krea2_reference_nodes import grounding_cache_key
    grounding=condition.get('krea_grounding')
    key=(tuple(identity(p) for p in _source_files(path)),identity(tokenizer),condition['text'],grounding_cache_key(condition))
    if key in _CONDITIONING_CACHE:
        _CONDITIONING_CACHE.move_to_end(key)
        return _CONDITIONING_CACHE[key]
    release_transformer();release_vae();interrupt()
    encoder=get_text_encoder(path,tokenizer)
    if grounding:
        context,mask=encoder.grounded(condition['text'],grounding['images'],grounding['mode'],
                                     grounding.get('system_prompt',''),interrupt)
    else:context,mask=encoder([condition['text']])
    context,mask,_=compact_conditioning(context,mask)
    mx.eval(context,mask)
    _CONDITIONING_CACHE[key]=(context,mask)
    while len(_CONDITIONING_CACHE)>16:_CONDITIONING_CACHE.popitem(last=False)
    while len(_CONDITIONING_CACHE)>1 and sum(c.nbytes+m.nbytes for c,m in _CONDITIONING_CACHE.values())>512*1024**2:
        _CONDITIONING_CACHE.popitem(last=False)
    return context,mask


def text_conditioning(clip,text):
    if not isinstance(clip,dict) or clip.get('type')!=FAMILY:
        raise ValueError('Krea 2 conditioning needs type=krea2')
    return {'model_family':FAMILY,'type':FAMILY,'text':str(text),'clip':dict(clip),'deferred':True}


def append_lora(model,path,strength,name=None,schedule=None):
    if model.get('model_family')!=FAMILY:raise ValueError('Krea LoRA needs a Krea model')
    strength=float(strength)
    if not math.isfinite(strength):raise ValueError('LoRA strength must be finite')
    if strength==0:return model
    plan=inspect_adapter(path,model['checkpoint']['shapes'])
    entry={'path':plan['path'],'identity':plan['identity'],'name':name or str(path),
           'strength_model':strength}
    if schedule is not None:entry['schedule']=dict(schedule)
    return {**model,'loras':[*model.get('loras',[]),entry]}


def sampling_sigmas(model,width,height,steps,scheduler,denoise=1.):
    from comfy.model_sampling import ModelSamplingFlux
    from .native_samplers.schedules import schedule
    if not 0<float(denoise)<=1:raise ValueError('denoise must be in (0,1]')
    if int(steps)<=0:raise ValueError('steps must be positive')
    if model.get('variant')=='raw':
        tokens=(width//16)*(height//16)
        mu=.5+(tokens-256)*(.65/(6400-256))
    else:mu=1.15
    mu=float(model.get('krea_mu',mu))
    sampling=ModelSamplingFlux()
    sampling.set_parameters(shift=mu)
    total=int(steps/float(denoise)) if float(denoise)<.9999 else int(steps)
    values=schedule(sampling,scheduler,total)[-(int(steps)+1):]
    return tuple(float(s) for s in values),mu


def as_mlx(value):
    if isinstance(value,mx.array):return value
    if isinstance(value,torch.Tensor):value=value.detach().cpu().float().numpy()
    return mx.array(np.asarray(value))


def canvas_latent(latent):
    value=as_mlx(latent['samples'])
    if value.ndim!=4:raise ValueError('Krea needs a BCHW latent canvas')
    if latent.get('model_family') not in (None,FAMILY,'qwen','qwen-image-edit'):
        raise ValueError('Krea received a latent from a different family')
    batch,channels,h,w=value.shape
    if batch<1 or h<1 or w<1:raise ValueError('Empty Krea canvas')
    if channels==4:
        if bool(mx.any(value!=0).item()):raise ValueError('A nonempty SDXL image latent is not a Krea latent')
        return mx.zeros((batch,16,(h+1)//2*2,(w+1)//2*2),dtype=mx.bfloat16)
    if channels!=16 or h%2 or w%2:raise ValueError('Krea image latents need 16 channels and an even spatial grid')
    return value.astype(mx.bfloat16)


def _sample_impl(model,vae,positive,negative,latent,seed,steps,cfg,sampler_name,scheduler,
           denoise=1.,force_no_cfg=False,*,add_noise=True,start_at_step=0,end_at_step=None,
           return_with_leftover_noise=False,decode=True,speed_patch=None,spectrum='off'):
    import comfy.utils
    import comfy.model_management as mm
    from .krea2_native.loader import (get_text_encoder,release_text_encoder,get_transformer,
                                     release_transformer,release_vae,get_vae)
    from .krea2_native.vae import decode_latent
    from .nodes import schedule_effective_strength
    if speed_patch not in (None,'','none','None','off'):
        raise ValueError('Krea speed adapters use SDMLX LoRA Loader; this speed-patch selection belongs to another family')
    if spectrum not in ('off',False,None):
        raise ValueError('Krea has no validated Spectrum residual-cache contract')
    cfg=1. if force_no_cfg else float(cfg)
    if not math.isfinite(cfg):raise ValueError('CFG must be finite')
    if model.get('model_family')!=FAMILY:raise ValueError('Krea needs a Krea model')
    if not isinstance(positive,dict) or positive.get('model_family')!=FAMILY:
        raise ValueError('Krea needs Krea positive conditioning')
    if cfg!=1. and (not isinstance(negative,dict) or negative.get('model_family')!=FAMILY):
        raise ValueError('Krea CFG needs Krea negative conditioning')
    interrupt=mm.throw_exception_if_processing_interrupted
    initial=canvas_latent(latent);batch,_,h,w=initial.shape
    width,height=w*8,h*8
    out={**latent,'samples':initial,'model_family':FAMILY,'type':FAMILY}
    if float(denoise)==0.:
        image=vae_execute(vae,out) if decode else None
        return image,out
    sigmas,mu=sampling_sigmas(model,width,height,int(steps),scheduler,denoise)
    end=min(int(steps),int(end_at_step if end_at_step is not None else steps))
    start=max(0,int(start_at_step))
    sigmas=list(sigmas[start:end+1]) if end>start else []
    if sigmas and not return_with_leftover_noise:sigmas[-1]=0.
    if len(sigmas)<2:return (vae_execute(vae,out) if decode else None),out
    if seed<0 or seed+batch>2**64:raise ValueError('Per-image seeds exceed the 64-bit seed domain')
    mm.unload_all_models();interrupt()
    from .krea2_native.diagnostics import (PhaseProfile,enabled,REFERENCE_KV_CACHE,
                                           reference_fingerprint)
    from .nodes import MEMORY_CACHE_POLICY
    reuse_refs=enabled('SDMLX_KREA_REID_CACHE') and MEMORY_CACHE_POLICY.get('mode')!='low_memory'
    if not reuse_refs:REFERENCE_KV_CACHE.clear()
    prepare_refs=os.environ.get('SDMLX_KREA_REFERENCE_PREPARE','1')!='0'
    profile=PhaseProfile({'seed':int(seed),'width':width,'height':height,'batch':batch,
        'steps':int(steps),'cfg':cfg,'sampler':sampler_name,'scheduler':scheduler,
        'sigmas':sigmas,'denoise':float(denoise),'add_noise':add_noise,
        'start_at_step':start,'end_at_step':end,'decode':decode,
        'checkpoint':model.get('checkpoint',{}).get('path'),
        'checkpoint_identity':model.get('checkpoint',{}).get('identity'),
        'loras':model.get('loras',()),'reference_prepare':prepare_refs,
        'reid_cross_run_cache':reuse_refs,'memory_policy':MEMORY_CACHE_POLICY.get('mode'),
        'remote_display':'not captured','quality_reference':'not captured',
        'cache_state':'see cache hits; OS file cache not captured'}) if enabled('SDMLX_KREA_PROFILE') else None
    # Release the previous DiT before an encoder load; retain it on a warm
    # cached-conditioning execution below. No full model+encoder overlap.
    pairs=[]
    try:
        conditions=[positive] if cfg==1. else [negative] if cfg==0. else [positive,negative]
        for c in conditions:
            if c.get('deferred'):
                pair=encoded_conditioning(c,interrupt)
            else:pair=(as_mlx(c['context']),as_mlx(c['mask']).astype(mx.bool_))
            pairs.append(pair)
    finally:release_text_encoder()
    if profile:profile.mark('conditioning')
    # Resolve references before DiT load; never pull a VAE into the denoising loop.
    from .krea2_reference_nodes import prepare_reference_sources,pack_job
    from .krea2_native.reference import (reference_bias,forward_reference,
                                        precompute_reference_kv,adapter_state,prepare_reference_rope)
    reference_jobs=prepare_reference_sources(model,conditions,h,w)
    if profile:profile.mark('reference_encode')
    transformer,wrappers=get_transformer(model['checkpoint'],model.get('loras',()),interrupt)
    if profile:profile.mark('transformer_load_lora')
    persistent_refs=reuse_refs and not any(e.get('schedule') for wr in wrappers for e in wr._entries)
    grid_h,grid_w=h//2,w//2
    prepared=[]
    for (context,mask),job in zip(pairs,reference_jobs):
        if context.shape[0]==1 and batch>1:
            context=mx.broadcast_to(context,(batch,)+context.shape[1:]);mask=mx.broadcast_to(mask,(batch,)+mask.shape[1:])
        if context.shape[0]!=batch:raise ValueError('Krea conditioning batch mismatch')
        context,mask,allvalid=compact_conditioning(context,mask)
        context=context.astype(mx.bfloat16)
        pos=image_positions(batch,context.shape[1],grid_h,grid_w)
        valid=mx.concatenate([mask,mx.ones((batch,grid_h*grid_w),dtype=mx.bool_)],axis=1)
        ref=pack_job(job,batch,context.dtype,(grid_h,grid_w))
        if ref is not None and not allvalid:
            raise ValueError('Krea reference conditioning requires compact shared valid text tokens')
        bias=reference_bias(context.shape[1],ref['grids'],grid_h*grid_w,
            ref.get('ref_boost',1.),ref.get('ref_boost_a',1.),ref.get('ref_boost_mask'),context.dtype
            ) if ref is not None and ref['mode']=='identity_edit' else None
        rope=prepare_reference_rope(transformer,pos,ref['positions'],context.shape[1],ref['mode']) \
            if ref is not None and prepare_refs else transformer.prepare_rope(pos)
        if ref is not None:
            ref['persistent_key']=reference_fingerprint(ref['tokens'],ref['positions']) \
                if persistent_refs and ref['mode']=='ostris_cached' else None
        prepared.append({'context':context,'mask':mask,'valid':valid,'pos':pos,'allvalid':allvalid,
                         'rope':rope,'fused':None,'reference':ref,'bias':bias})
    source=patchify(initial)
    noise=patchify(seeded_noise(batch,16,h,w,int(seed),mx.bfloat16))
    image=(sigmas[0]*noise+(1-sigmas[0])*source) if add_noise else source
    native_plan=None
    native_draw=None
    if sampler_name in ('er_sde','res_multistep'):
        from comfy.model_sampling import ModelSamplingFlux,CONST
        from .native_samplers.host import prepare_plan,noise_sampler
        class KreaFlow(ModelSamplingFlux,CONST):
            pass
        model_sampling=KreaFlow()
        model_sampling.set_parameters(shift=mu)
        # Initial noise scaling precedes ER-SDE's SNR offset in Comfy.
        source=source.astype(mx.float32)
        noise=noise.astype(mx.float32) if add_noise else mx.zeros_like(source)
        image=float(sigmas[0])*noise+(1-float(sigmas[0]))*source
        native_plan=prepare_plan(sampler_name,sigmas,model_sampling)
        sigmas=native_plan['sigmas']
        if sampler_name=='er_sde':
            native_draw=noise_sampler((batch,16,h,w),int(seed))
    mask=None
    if 'noise_mask' in latent:
        mask_tensor=latent['noise_mask']
        mask_tensor=torch.as_tensor(np.asarray(as_mlx(mask_tensor).astype(mx.float32)))
        if mask_tensor.ndim==2:mask_tensor=mask_tensor[None]
        mask_tensor=mask_tensor.reshape((-1,1,*mask_tensor.shape[-2:]))
        mask_tensor=torch.nn.functional.interpolate(mask_tensor,size=(h,w),mode='bilinear',align_corners=False)
        mask=as_mlx(mask_tensor).astype(mx.bfloat16)
        mask=mx.broadcast_to(mask,(batch,16,h,w));mask=patchify(mx.clip(mask,0,1))
    progress=comfy.utils.ProgressBar(len(sigmas)-1)
    cache_hits=0;cache_builds=0
    def velocity(x,sigma,index,*,return_denoised=False):
        nonlocal cache_hits,cache_builds
        sigma=float(sigma)
        interrupt()
        changed=update_schedules(wrappers,(start+index)/max(int(steps)-1,1),schedule_effective_strength)
        if mask is not None:x=x*mask+(sigma*noise+(1-sigma)*source)*(1-mask)
        model_input=x
        if native_plan is not None:x=x.astype(mx.bfloat16)
        result=[]
        for p in prepared:
            if p['fused'] is None or changed:
                p['fused']=transformer.prepare_context(p['context'],None if p['allvalid'] else pairwise_valid_mask(p['mask']))
                mx.eval(p['fused'],*p['rope'])
            t=mx.full((batch,),sigma,dtype=mx.bfloat16)
            ref=p['reference']
            if ref is None:
                result.append(transformer(x,p['context'],t,
                    p['pos'],p['valid'],all_tokens_valid=p['allvalid'],pad_to_multiple=0,
                    prepared_context=p['fused'],prepared_rope=p['rope']))
            else:
                state=adapter_state(wrappers)
                if ref['mode']=='ostris_cached' and (ref['kv'] is None or ref['adapter_state']!=state):
                    ref['kv']=None
                    key=(ref['persistent_key'],state)
                    if ref['persistent_key'] is not None:
                        ref['kv']=REFERENCE_KV_CACHE.get(transformer,key)
                    if ref['kv'] is None:
                        ref['kv']=precompute_reference_kv(transformer,ref['tokens'],ref['positions'],interrupt)
                        cache_builds+=1
                        if ref['persistent_key'] is not None:REFERENCE_KV_CACHE.put(transformer,key,ref['kv'])
                    else:cache_hits+=1
                    ref['adapter_state']=state
                result.append(forward_reference(transformer,x,p['fused'],t,p['pos'],
                    ref['tokens'],ref['positions'],mode=ref['mode'],kv=ref['kv'],bias=p['bias'],interrupt=interrupt,
                    prepared_rope=p['rope'] if prepare_refs else None))
        if return_denoised:
            # New native integrators receive guided FP32 x0, preserving Comfy's
            # per-branch stores while the network and old samplers stay BF16.
            denoised=[]
            for prediction in result:
                scaled=prediction.astype(mx.float32)*sigma
                mx.eval(scaled)
                estimate=model_input-scaled
                mx.eval(estimate)
                denoised.append(estimate)
            if cfg in (0.,1.):value=denoised[0]
            else:
                delta=(denoised[0]-denoised[1])*cfg
                mx.eval(delta)
                value=denoised[1]+delta
                mx.eval(value)
            if mask is not None:value=value*mask+source*(1-mask)
            return value
        v=result[0] if cfg in (0.,1.) else result[1]+cfg*(result[0]-result[1])
        if mask is not None and native_plan is None:v=v*mask+(noise-source)*(1-mask)
        return v
    def native_denoised(x,sigma,index):
        return velocity(x,sigma,index,return_denoised=True)
    def step_noise(i):
        if native_draw is not None:
            return patchify(mx.array(native_draw(sigmas[i],sigmas[i+1]),dtype=mx.float32))
        stochastic_seed=(int(seed) ^ ((i+1)*0x9E3779B97F4A7C15))%(2**64-batch)
        return patchify(seeded_noise(batch,16,h,w,stochastic_seed,mx.bfloat16))
    def on_step(step,total):
        if profile:profile.step()
        progress.update_absolute(step,total)
    if profile:
        profile.contract['text_tokens']=[p['context'].shape[1] for p in prepared]
        profile.contract['reference_tokens']=[p['reference']['tokens'].shape[1] if p['reference'] else 0 for p in prepared]
        profile.mark('prepare');profile.start_steps()
    image=integrate(velocity,image,sigmas,sampler_name,step_noise,on_step,interrupt,
                    **({'native_plan':native_plan,'native_denoised':native_denoised} if native_plan is not None else {}))
    if profile:profile.mark('sampling')
    if mask is not None and native_plan is None:
        preserved=sigmas[-1]*noise+(1-sigmas[-1])*source
        image=image*mask+preserved*(1-mask)
    if native_plan is not None and sigmas[-1]>0:
        image=image/(1-float(sigmas[-1]))
    samples=unpatchify(image,grid_h,grid_w).astype(mx.bfloat16)
    mx.eval(samples)
    if not bool(mx.all(mx.isfinite(samples)).item()):raise FloatingPointError('Krea produced nonfinite latents')
    out['samples']=torch.from_numpy(np.array(samples.astype(mx.float32)))
    if profile:profile.mark('latent_output')
    image=vae_execute(vae,out) if decode else None
    if profile:
        profile.mark('vae_decode')
        profile.contract.update(reference_cache_hits=cache_hits,reference_cache_builds=cache_builds,
                                retained_reference_bytes=REFERENCE_KV_CACHE.nbytes)
        profile.report()
    return image,out


def sample(*args,**kwargs):
    from .nodes import MEMORY_CACHE_POLICY,release_mlx_cache_memory_after_sampling
    from .krea2_native.loader import clear_components
    complete=False
    try:
        out=_sample_impl(*args,**kwargs)
        complete=True
        return out
    finally:
        if not complete or MEMORY_CACHE_POLICY.get('mode')=='low_memory':
            clear_components();_CONDITIONING_CACHE.clear()
        release_mlx_cache_memory_after_sampling()


def vae_execute(handle,value,encode=False):
    import comfy.model_management as mm
    from .krea2_native.loader import get_vae
    from .krea2_native.vae import decode_latent
    from sdmlx_qwen_native.models.common.vae.vae_util import VAEUtil
    path=resolve_vae(handle);mm.throw_exception_if_processing_interrupted()
    vae=get_vae(path)
    if encode:
        pixels=as_mlx(value)[...,:3]
        if pixels.ndim!=4 or pixels.shape[-1]!=3:raise ValueError('Krea VAE expects BHWC RGB images')
        height,width=pixels.shape[1:3]
        pad_h=(-height)%16;pad_w=(-width)%16
        if pad_h or pad_w:pixels=mx.pad(pixels,((0,0),(0,pad_h),(0,pad_w),(0,0)),mode='edge')
        pixels=pixels.transpose(0,3,1,2).astype(mx.bfloat16)
        result=VAEUtil.encode(vae,pixels*2.-1.)
        mx.eval(result)
        if not bool(mx.all(mx.isfinite(result)).item()):raise FloatingPointError('Krea VAE produced nonfinite latents')
        out={'samples':torch.from_numpy(np.array(result.astype(mx.float32))),
             'model_family':FAMILY,'type':FAMILY}
        if pad_h or pad_w:out['sdmlx_decode_crop']=(0,0,width,height)
        return out
    if value.get('model_family') not in (None,FAMILY):raise ValueError('Krea VAE received another latent family')
    samples=as_mlx(value['samples'])
    if samples.ndim!=4 or samples.shape[1]!=16:raise ValueError('Krea VAE needs a 16-channel BCHW latent')
    image=decode_latent(vae,samples)
    if not bool(mx.all(mx.isfinite(image)).item()):raise FloatingPointError('Krea VAE produced nonfinite pixels')
    if value.get('sdmlx_decode_crop'):
        left,top,width,height=value['sdmlx_decode_crop'];image=image[:,top:top+height,left:left+width,:]
    return torch.from_numpy(np.array(image.astype(mx.float32)))
