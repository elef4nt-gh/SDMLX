"""Suite MLX mirrors of the Ostris and Identity Edit reference nodes.

Suite handles and author math, with the user-approved Identity Edit layout.
See licenses/krea2-reference-NOTICE.txt for source attribution.
"""
import hashlib
import logging
import math
import os
import folder_paths
import torch
import torch.nn.functional as F

from .krea2_nodes import text_conditioning, vae_execute, canvas_latent, as_mlx, append_lora
from .krea2_native.reference import fit_area, fit_pixels, fit_latent, pack_references


def require_model(model):
    if not isinstance(model,dict) or model.get('model_family') != 'krea2':
        raise ValueError('Krea reference patches require a Krea 2 SDMLX model')


def rgb(image):
    image = torch.as_tensor(image).detach().cpu()
    if image.ndim != 4 or image.shape[0] < 1 or image.shape[-1] < 3:
        raise ValueError('Krea references require a nonempty BHWC RGB IMAGE')
    return image[...,:3].float().contiguous()


def grounding_cache_key(condition):
    grounding = condition.get('krea_grounding')
    if grounding is None:
        return None
    images = []
    for image in grounding['images']:
        value = rgb(image)[:1].contiguous()
        images.append((tuple(value.shape),hashlib.sha256(value.numpy().tobytes()).hexdigest()))
    return grounding['mode'],grounding.get('system_prompt',''),tuple(images)


def encode_references(vae, images):
    import comfy.model_management as mm
    from .krea2_native.loader import release_transformer, release_text_encoder, release_vae
    mm.unload_all_models()
    release_transformer(); release_text_encoder()
    try:
        return [vae_execute(vae,image,encode=True) for image in images]
    finally:
        release_vae()


def normalized_latent(latent):
    if latent.get('model_family') not in (None,'krea2','qwen','qwen-image-edit'):
        raise ValueError('Krea references need Qwen Image/Krea latents')
    value = latent['samples']
    if value.ndim == 5 and value.shape[2] == 1:
        value = value[:,:,0]
    if value.ndim != 4 or value.shape[1] != 16:
        raise ValueError('Krea reference requires a normalized 16-channel image latent')
    return torch.as_tensor(value).detach().cpu()


def pixel_references(plan, height, width):
    return encode_references(plan['vae'],[fit_pixels(image,height*8,width*8,plan['fit_mode'])
                                           for image in plan['images']])


def prepare_reference_sources(model, conditions, height, width):
    """VAE work finishes before the diffusion model is loaded, even without target_latent."""
    plan = model.get('krea_reference')
    if plan is None:
        return [None]*len(conditions)
    if plan['mode'] == 'identity_edit':
        native = bool(plan.get('images'))
        if native:
            refs = plan.get('primed') if plan.get('target_size') == (height,width) else None
            if refs is None: refs = pixel_references(plan,height,width)
            values = [normalized_latent(r) for r in refs]
        else:
            values = [fit_latent(normalized_latent(r),height,width) for r in plan['latents']]
        job = {**plan,'values':values,'centered':native and plan['fit_mode']=='fit'}
        return [job]*len(conditions)
    return [{**plan,'values':[normalized_latent(r) for r in c.get('reference_latents',())],
             'centered':False} if c.get('reference_latents') else None for c in conditions]


def pack_job(job, batch, dtype, grid):
    if job is None: return None
    tokens,pos,grids = pack_references([as_mlx(v) for v in job['values']],batch,dtype,
        target_grid=grid if job['centered'] else None,cycle=job['mode'].startswith('ostris'))
    return {**job,'tokens':tokens,'positions':pos,'grids':grids,'kv':None,'adapter_state':None}


class SDMLXTextEncodeKrea2OstrisEdit:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'clip':('mlx_clip',),'prompt':('STRING',{'multiline':True,'dynamicPrompts':True})},
                'optional':{'vae':('mlx_vae',),'image1':('IMAGE',),'image2':('IMAGE',),'image3':('IMAGE',)}}
    RETURN_TYPES = ('mlx_conditioning',)
    FUNCTION = 'encode'
    CATEGORY = 'SDMLX/Conditioning'
    DESCRIPTION = 'Ostris reference encoding. ReID: one prepared portrait, 384² pixel budget, K/V cache enabled on the model patch.'

    def encode(self, clip, prompt, vae=None, image1=None, image2=None, image3=None):
        condition = text_conditioning(clip,prompt)
        images = [rgb(im) for im in (image1,image2,image3) if im is not None]
        if images:
            condition['krea_grounding'] = {'mode':'ostris','images':[fit_area(im,384**2) for im in images]}
            if vae is not None:
                condition['reference_latents'] = encode_references(vae,[fit_area(im,1024**2,16) for im in images])
        return (condition,)


class SDMLXKrea2OstrisEditModelPatch:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'model':('sdmlx_model',),'kv_cache':('BOOLEAN',{'default':False})}}
    RETURN_TYPES = ('sdmlx_model',)
    FUNCTION = 'patch'
    CATEGORY = 'SDMLX/Conditioning'
    DESCRIPTION = 'Ostris clean-reference path. ReID requires kv_cache ON (isolated references at t=0). Load the adapter with SDMLX LoRA Loader.'

    def patch(self, model, kv_cache=False):
        require_model(model)
        return ({**model,'krea_reference':{'mode':'ostris_cached' if kv_cache else 'ostris_joint'}},)


class SDMLXKrea2EditGroundedEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'clip':('mlx_clip',),'prompt':('STRING',{'multiline':True,'default':''})},
                'optional':{'image':('IMAGE',),'image_b':('IMAGE',),
                    'grounding_px':('INT',{'default':768,'min':0,'max':4096,'step':64}),
                    'system_prompt':('STRING',{'multiline':True,'default':''})}}
    RETURN_TYPES = ('mlx_conditioning',)
    FUNCTION = 'encode'
    CATEGORY = 'SDMLX/Conditioning'
    DESCRIPTION = 'Identity Edit image-grounded instruction; pair with the Identity Edit source patch, not Ostris/ReID.'

    def encode(self, clip, prompt, image=None, image_b=None, grounding_px=768, system_prompt=''):
        condition = text_conditioning(clip,prompt)
        if image is not None:
            images=[]
            for im in (image,image_b):
                if im is None: continue
                im = rgb(im); h,w=im.shape[1:3]
                if grounding_px and max(h,w)>grounding_px:
                    scale=grounding_px/max(h,w)
                    im=F.interpolate(im.movedim(-1,1),(round(h*scale),round(w*scale)),mode='area').movedim(1,-1)
                images.append(im)
            condition['krea_grounding']={'mode':'identity_edit','images':images,'system_prompt':system_prompt}
        return (condition,)


class SDMLXKrea2EditModelPatch:
    EXTERNAL_LORA = 'External loader (existing workflows)'
    SELECT_LORA = 'Select Identity Edit LoRA'

    @classmethod
    def INPUT_TYPES(cls):
        strength = ('FLOAT',{'default':1.,'min':0.,'max':1000.,'step':.01,'round':.001})
        names = folder_paths.get_filename_list('loras')
        default = next((name for name in names if os.path.basename(name) ==
                        'krea2_identity_edit_v1_2.safetensors'), cls.SELECT_LORA)
        return {'required':{'model':('sdmlx_model',)},
                'optional':{'vae':('mlx_vae',),'source_image':('IMAGE',),'source_image_b':('IMAGE',),
                    'target_latent':('LATENT',{'tooltip':'Output canvas or starting latent. Passed unchanged to target_latent output for the sampler; not a reference image.'}),
                    'source_latent':('LATENT',),'source_latent_b':('LATENT',),
                    'ref_boost_a':strength,'ref_boost':strength,
                    'ref_boost_mask':('MASK',{'tooltip':'Spatial boost mask for Image 2 with two references; with only one reference, masks Image 1 (author behavior).'}),
                    'fit_mode':(['fit','crop (legacy)'],{'default':'fit'}),
                    'lora_name':([cls.SELECT_LORA,cls.EXTERNAL_LORA,*names],{'default':default,
                        'tooltip':'Select an Identity Edit adapter (full/r128/r64). Uses the normal Krea LoRA path. No download.'}),
                    # Serialized compatibility marker, hidden by the frontend.
                    # Missing in old API requests => author's last-reference semantics.
                    'boost_by_image':('BOOLEAN',{'default':True}),
                    # Append after the compatibility marker: saved widget positions stay stable.
                    'lora_strength':('FLOAT',{'default':1.,'min':-4.,'max':4.,'step':.05,
                        'tooltip':'Adapter weight, separate from image boosts. 1 = original, 0 = no added adapter. External/already loaded adapters retain their upstream strength.'})}}
    RETURN_TYPES = ('sdmlx_model','LATENT')
    RETURN_NAMES = ('sdmlx_model','target_latent')
    FUNCTION = 'patch'
    CATEGORY = 'SDMLX/Conditioning'
    DESCRIPTION = 'Identity Edit v1.2. Select its LoRA here; no separate loader needed. Use Image 1/2 + VAE or Latent Image 1/2. Pass target_latent to the sampler. Image 1/2 boosts follow image order.'

    def patch(self, model, source_latent=None, source_latent_b=None, ref_boost=1.,ref_boost_a=1.,
              ref_boost_mask=None,vae=None,source_image=None,source_image_b=None,fit_mode='fit',target_latent=None,
              lora_name=None,boost_by_image=False,lora_strength=1.):
        require_model(model)
        if fit_mode not in ('fit','crop (legacy)'): raise ValueError('Unknown Identity Edit fit_mode')
        if any(not math.isfinite(float(v)) or v<0 for v in (ref_boost,ref_boost_a)):
            raise ValueError('Reference boosts must be finite and non-negative')
        if not math.isfinite(float(lora_strength)):
            raise ValueError('Identity LoRA strength must be finite')
        if lora_name == self.SELECT_LORA:
            raise ValueError('Select an Identity Edit LoRA in the Source Patch node.')
        if lora_name and lora_name != self.EXTERNAL_LORA:
            path = folder_paths.get_full_path_or_raise('loras',lora_name)
            existing = [item for item in model.get('loras',())
                        if item.get('path') and os.path.realpath(item['path']) == os.path.realpath(path)]
            if existing:
                logging.warning('[SDMLX Krea Edit] Selected adapter already loaded upstream; preserving its strength/schedule, not adding it twice.')
            else:
                model = append_lora(model,path,float(lora_strength),lora_name)
        native = vae is not None and source_image is not None
        latents=[] if native else [r for r in (source_latent,source_latent_b) if r is not None]
        if not native:
            if source_image is not None or source_image_b is not None:
                raise ValueError('Image references require Image 1 and a connected VAE. Otherwise use Latent Image 1/2 only.')
            if source_latent is None:
                raise ValueError('Identity Edit requires Image 1 + VAE or Latent Image 1.')
            for latent in latents: normalized_latent(latent)
        reference_count = (1 + (source_image_b is not None)) if native else len(latents)
        if boost_by_image and reference_count == 1:
            ref_boost = ref_boost_a
        plan={'mode':'identity_edit','latents':latents,'fit_mode':fit_mode,
              'ref_boost':float(ref_boost),'ref_boost_a':float(ref_boost_a),'ref_boost_mask':ref_boost_mask}
        if native:
            plan['vae']=dict(vae)
            plan['images']=[rgb(source_image)]+([rgb(source_image_b)] if source_image_b is not None else [])
            if target_latent is not None:
                h,w=canvas_latent(target_latent).shape[-2:]
                plan['primed']=pixel_references(plan,h,w); plan['target_size']=(h,w)
        elif fit_mode=='fit':
            logging.warning('[SDMLX Krea Edit] fit needs vae + source_image; using the upstream latent crop path.')
        if target_latent is None:
            # Old model-only workflows remain valid. Only consumers of the new
            # output are blocked; a source/reference latent is never substituted.
            from comfy_execution.graph_utils import ExecutionBlocker
            target_output=ExecutionBlocker('Identity Edit: connect target_latent before using its LATENT output.')
        else:
            target_output=target_latent
        return ({**model,'krea_reference':plan},target_output)


NODE_CLASS_MAPPINGS={cls.__name__:cls for cls in (SDMLXTextEncodeKrea2OstrisEdit,
    SDMLXKrea2OstrisEditModelPatch,SDMLXKrea2EditGroundedEncode,SDMLXKrea2EditModelPatch)}
NODE_DISPLAY_NAME_MAPPINGS={
    'SDMLXTextEncodeKrea2OstrisEdit':'🍏 SDMLX Krea 2 Ostris Edit — Text Encode',
    'SDMLXKrea2OstrisEditModelPatch':'🍏 SDMLX Krea 2 Ostris Edit — Model Patch',
    'SDMLXKrea2EditGroundedEncode':'🍏 SDMLX Krea 2 Identity Edit — Grounded Encode',
    'SDMLXKrea2EditModelPatch':'🍏 SDMLX Krea 2 Identity Edit — Source Patch',
}
