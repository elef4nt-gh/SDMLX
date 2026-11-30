"""MOSS text-to-image and masked sampling through the standard Suite sockets."""
import gc
import math
import numpy as np
import torch
import mlx.core as mx

from .moss_assets import FAMILY, verify, resolve_vae


def text_conditioning(clip, text):
    verify(clip, 'clip')
    if not isinstance(text, str):
        raise ValueError('MOSS prompt must be text')
    return {'type': FAMILY, 'model_family': FAMILY, 'text': text,
            'clip': dict(clip), 'deferred': True}


def append_lora(model, path, strength, name=None, schedule=None):
    from .moss_native.lora import inspect_adapter
    verify(model, 'model')
    strength = float(strength)
    if not math.isfinite(strength):
        raise ValueError('MOSS LoRA strength must be finite')
    if strength == 0.:
        return model
    if schedule is not None:
        raise ValueError('MOSS LoRA Scheduler is not supported; use a constant strength')
    plan = inspect_adapter(path)
    entry = {'path': plan['path'], 'identity': plan['identity'],
             'name': name or str(path), 'strength_model': strength}
    return {**model, 'loras': [*model.get('loras', []), entry]}


def as_mlx(value):
    if isinstance(value, mx.array):
        return value
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().float().numpy()
    return mx.array(np.asarray(value), dtype=mx.float32)


def canvas_shape(latent):
    if not isinstance(latent, dict) or 'samples' not in latent:
        raise ValueError('MOSS needs a latent canvas with samples')
    if 'noise_mask' in latent and latent['noise_mask'] is None:
        raise ValueError('MOSS noise_mask must be a mask tensor')
    if latent.get('model_family') not in (None, FAMILY) or latent.get('type') not in (None, FAMILY):
        raise ValueError('MOSS received another latent family')
    value = as_mlx(latent['samples'])
    if value.ndim != 4 or min(value.shape) < 1 or value.shape[1] not in (4, 128):
        raise ValueError('MOSS needs a BCHW canvas with 4 empty or 128 packed channels')
    if value.shape[1] == 4 and bool(mx.any(value != 0).item()):
        raise ValueError('MOSS needs an empty legacy canvas or packed 128-channel image latent')
    batch, channels, h, w = value.shape
    if channels == 4:
        if h % 2 or w % 2:
            raise ValueError('MOSS width and height must be multiples of 16')
        h //= 2; w //= 2
    return batch, 128, h, w


def seeded_noise(shape, seed, batch_indices=None):
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError('MOSS seed must be an unsigned 64-bit integer')
    from comfy.sample import prepare_noise_inner
    if batch_indices is not None:
        indices = np.asarray(batch_indices)
        if (indices.shape != (shape[0],) or indices.dtype.kind not in 'iu'
                or (indices < 0).any()):
            raise ValueError('Invalid MOSS latent batch indices')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    canvas = torch.empty(shape, dtype=torch.float32, device='cpu')
    return mx.array(prepare_noise_inner(canvas, generator, batch_indices).numpy())


def release_memory():
    gc.collect()
    mx.synchronize()
    mx.clear_cache()


def encode_conditions(conditions, batch, interrupt):
    from .moss_native.text_runtime import encode
    # Group compatible CLIP handles, so positive/negative share one encoder load.
    groups = []
    for index, c in enumerate(conditions):
        if (not isinstance(c, dict) or c.get('model_family') != FAMILY or not c.get('deferred')
                or set(c)-{'type', 'model_family', 'text', 'clip', 'deferred', 'zero_out', 'moss_reference'}):
            raise ValueError('MOSS needs normal MOSS CLIP Text Encode conditioning; extra conditioning features are unsupported')
        verify(c['clip'], 'clip')
        group = next((g for g in groups if g[0] == c['clip']), None)
        if group is None:
            group = (c['clip'], []); groups.append(group)
        group[1].append((index, c))
    outputs = [None]*len(conditions)
    for clip, group in groups:
        pairs = encode(clip, [c['text'] for _, c in group], interrupt)
        for (index, c), (context, mask) in zip(group, pairs):
            context = mx.array(context, dtype=mx.float32)
            if c.get('zero_out'):
                context = mx.zeros_like(context)
            if batch > 1:
                context = mx.broadcast_to(context, (batch,)+context.shape[1:])
                mask = np.broadcast_to(mask, (batch,)+mask.shape[1:])
            outputs[index] = (context, mask)
    return outputs


def sample(model, vae, positive, negative, latent, seed, steps, cfg,
           sampler_name, scheduler, denoise=1., force_no_cfg=False,
           *, speed_patch=None, patch_strength=1., spectrum='off', decode=True, preview=False):
    from .moss_native.sampling import Recipe
    from .moss_native.comfy_inputs import EXECUTION_CONTRACT, derived_inputs, sampling_curve, model_precision
    from .moss_native.lora import inspect_adapter
    from .moss_native.backend import run
    import comfy.model_management as mm
    import comfy.utils
    from .nodes import MEMORY_CACHE_POLICY
    verify(model, 'model')
    resolve_vae(vae)
    precision = model_precision(model['path'])
    denoise = float(denoise)
    if not 0 <= denoise <= 1:
        raise ValueError('MOSS denoise must be between 0 and 1')
    shape = canvas_shape(latent)
    packed = as_mlx(latent['samples'])
    source = packed if packed.shape[1] == 128 else None
    if source is None and ('noise_mask' in latent or denoise < 1):
        source = mx.zeros(shape, dtype=mx.float32)
    if source is not None and not bool(mx.all(mx.isfinite(source)).item()):
        raise ValueError('MOSS needs finite image latents')
    if denoise == 0:
        out = {**latent, 'type': FAMILY, 'model_family': FAMILY,
               'samples': torch.from_numpy(np.array(source))}
        return (vae_execute(vae, out) if decode else None), out
    if spectrum not in ('off', None, False):
        raise ValueError('Spectrum is unsupported for MOSS')
    from .moss_speed_patch import LABEL, apply_speed_patch
    model = apply_speed_patch(model, speed_patch, patch_strength)
    cfg = 1. if force_no_cfg else float(cfg)
    recipe = Recipe(steps=int(steps), cfg=cfg)
    total = recipe.steps if denoise > .9999 else int(recipe.steps / denoise)
    if speed_patch == LABEL and scheduler == 'MOSSImageScheduler' and total == 4:
        curve = np.array([1., .91, .717, .024, 0.], dtype=np.float32)
    else:
        curve = sampling_curve(scheduler, total)
    curve = curve[-(recipe.steps + 1):]
    start_sigma = np.float32(curve[0])
    er_sde_coefficients = None
    res_multistep_coefficients = None
    if sampler_name == 'er_sde':
        from .moss_native.comfy_inputs import prepare_er_sde, write_er_sde_noise
        curve, er_sde_coefficients = prepare_er_sde(curve)
    elif sampler_name == 'res_multistep':
        from .moss_native.comfy_inputs import prepare_sampler
        plan = prepare_sampler(sampler_name, curve)
        curve, res_multistep_coefficients = plan['sigmas'], plan['coefficients']
    initial = seeded_noise(shape, seed, latent.get('batch_index'))
    # Validate all selected adapters before launching the expensive encoder.
    for entry in model.get('loras', ()):
        if inspect_adapter(entry['path'])['identity'] != entry['identity']:
            raise ValueError('MOSS LoRA changed; reload LoRA Loader')
    interrupt = mm.throw_exception_if_processing_interrupted
    try:
        mm.unload_all_models(); interrupt()
        conditions = encode_conditions([positive] if math.isclose(cfg, 1.) else [positive, negative], shape[0], interrupt)
        interrupt(); verify(model, 'model')
        arrays = {'noise': np.array(initial.astype(mx.float32)), 'curve': curve}
        if source is not None:
            arrays['source'] = np.array(source)
            arrays['initial_sigma'] = start_sigma
        if 'noise_mask' in latent:
            from comfy.utils import reshape_mask
            mask = torch.as_tensor(latent['noise_mask'], dtype=torch.float32, device='cpu')
            mask = reshape_mask(mask, (shape[0], 1, *shape[2:]))
            if not torch.isfinite(mask).all():
                raise ValueError('MOSS noise mask must be finite')
            arrays['noise_mask'] = mask.numpy()
            if model.get('differential_mask'):
                from .moss_native.comfy_inputs import differential_thresholds
                arrays['mask_thresholds'] = differential_thresholds(curve, start_sigma)
                arrays['mask_strength'] = np.float32(model['differential_mask_strength'])
        if er_sde_coefficients is not None:
            arrays['er_sde_coefficients'] = er_sde_coefficients
        if res_multistep_coefficients is not None:
            arrays['res_multistep_coefficients'] = res_multistep_coefficients
        for label, (context, mask) in zip(('positive', 'negative'), conditions):
            arrays[label] = np.array(context.astype(mx.float32))
            arrays[label+'_mask'] = mask
        derived, temporary_dtype = derived_inputs(curve, shape,
            {label: int(arrays[label].shape[1]) for label in ('positive', 'negative') if label in arrays})
        for label, cond in zip(('positive', 'negative'), (positive, negative)):
            if label not in arrays or 'moss_reference' not in cond:
                continue
            if 'moss_anypaint_cache' not in model:
                raise ValueError('Connect the MOSS AnyPaint Model Patch for registered reference conditioning')
            from .moss_native.comfy_inputs import reference_rotary
            ref = cond['moss_reference']
            arrays[label+'_reference'] = ref.detach().float().cpu().numpy()
            arrays[label+'_reference_rope'] = reference_rotary(shape[-2:], ref.shape[-2:], arrays[label].shape[1])
        arrays.update(derived)
        progress = comfy.utils.ProgressBar(len(arrays['curve'])-1)
        options = {}
        request = {'action': 'sample', 'path': model['path'], 'steps': recipe.steps,
                   'cfg': cfg, 'loras': model.get('loras', []),
                   'sampler_name': sampler_name,
                   'precision': precision,
                   'execution_contract': EXECUTION_CONTRACT,
                   'lora_temporary_dtype': temporary_dtype}
        if 'moss_anypaint_cache' in model:
            request['cache_reference'] = model['moss_anypaint_cache']
        if sampler_name in ('er_sde', 'euler_ancestral', 'lcm'):
            from .moss_native.comfy_inputs import write_er_sde_noise
            options['prepare_inputs'] = lambda root: write_er_sde_noise(root, shape, seed, curve, interrupt)
        update = progress.update_absolute
        if preview:
            from .moss_native.preview import PreviewBridge
            from latent_preview import MAX_PREVIEW_RESOLUTION
            bridge = PreviewBridge(progress, MAX_PREVIEW_RESOLUTION)
            request.update(preview=True, preview_size=bridge.max_resolution)
            options['preview'] = bridge.capture
            update = bridge.update
        outputs = run(request, arrays, interrupt, update, **options)
        verify(model, 'model')
        for entry in model.get('loras', ()):
            if inspect_adapter(entry['path'])['identity'] != entry['identity']:
                raise ValueError('MOSS LoRA changed during sampling')
        result = outputs['latent']
        if result.shape != shape or result.dtype != np.float32 or not np.isfinite(result).all():
            raise ValueError('Invalid MOSS sampling output')
        out = {**latent, 'type': FAMILY, 'model_family': FAMILY,
               'samples': torch.from_numpy(result), 'width': shape[3]*16, 'height': shape[2]*16}
        del conditions, arrays, outputs, initial
        release_memory()
        image = vae_execute(vae, out) if decode else None
        return image, out
    finally:
        if MEMORY_CACHE_POLICY.get('mode') == 'low_memory':
            from .moss_native.text_runtime import clear_cache
            clear_cache()
        release_memory()


def hires_fix(model, vae, positive, negative, image, width, height, resize_method,
              seed, steps, cfg, sampler_name, scheduler, denoise, force_no_cfg,
              speed_patch, patch_strength, preview, *, tile_size, overlap):
    from comfy.utils import common_upscale
    pixels = common_upscale(image.movedim(-1, 1), width, height, resize_method, 'disabled').movedim(1, -1)
    source = vae_execute(vae, pixels, encode=True)
    _, latent = sample(model, vae, positive, negative, source, seed, steps, cfg,
                       sampler_name, scheduler, denoise, force_no_cfg, decode=False,
                       speed_patch=speed_patch, patch_strength=patch_strength, preview=preview)
    return vae_execute(vae, latent, tile_size=tile_size, overlap=overlap), latent


def vae_execute(handle, value, encode=False, *, tile_size=None, overlap=0):
    if encode and (value is None or not hasattr(value, 'shape') or len(value.shape) != 4):
        raise ValueError('MOSS VAE Encode needs a BHWC image')
    from .moss_native.backend import run
    import comfy.model_management as mm
    path = resolve_vae(handle)
    if encode:
        pixels = as_mlx(value)
        batch, h, w, channels = pixels.shape
        if channels < 3 or min(h,w) < 16 or batch < 1 or not bool(mx.all(mx.isfinite(pixels)).item()):
            raise ValueError('MOSS VAE Encode needs finite RGB images at least 16 pixels wide and high')
        y, x = h % 16 // 2, w % 16 // 2
        pixels = pixels[:, y:y+h//16*16, x:x+w//16*16, :3]
        try:
            result = run({'action':'encode', 'path':path}, {'pixels':np.array(pixels)},
                         mm.throw_exception_if_processing_interrupted)['latent']
            if result.shape != (batch,128,h//16,w//16) or result.dtype != np.float32 or not np.isfinite(result).all():
                raise ValueError('Invalid MOSS VAE Encode output')
            resolve_vae(handle)
            return {'type':FAMILY, 'model_family':FAMILY, 'samples':torch.from_numpy(result)}
        finally:
            release_memory()
    if value.get('model_family') != FAMILY or value.get('type') != FAMILY:
        raise ValueError('MOSS VAE needs a MOSS normalized packed latent')
    samples = as_mlx(value['samples'])
    if samples.ndim != 4 or samples.shape[1] != 128 or not bool(mx.all(mx.isfinite(samples)).item()):
        raise ValueError('MOSS VAE needs finite BCHW 128-channel packed latents')
    try:
        request = {'action': 'decode', 'path': path}
        if tile_size is not None:
            request.update(tile_size=tile_size, overlap=overlap)
        outputs = run(request,
                      {'latent': np.array(samples.astype(mx.float32))},
                      mm.throw_exception_if_processing_interrupted)
        resolve_vae(handle)
        image = outputs['image']
        expected = (samples.shape[0], samples.shape[2]*16, samples.shape[3]*16, 3)
        if (image.shape != expected or image.dtype != np.float32 or not np.isfinite(image).all()
                or image.min() < 0 or image.max() > 1):
            raise ValueError('Invalid MOSS VAE output')
        return torch.from_numpy(image)
    finally:
        release_memory()


def detail_crop(model, vae, positive, negative, pixels, mask, render_w, render_h,
                work_w, work_h, resize_method, soft_mask, soft_mask_strength,
                denoise, seed, steps, cfg, sampler_name, scheduler, force_no_cfg,
                speed_patch, spectrum, preview, *, patch_strength=1.):
    """Use the normal packed MOSS VAE and masked sampler on the Detailer's crop."""
    from .nodes import (pad_inpaint_pixels_and_mask, resize_image_tensor,
                        sdmlx_tensor_gaussian_blur_mask)

    render = resize_image_tensor(pixels, render_w, render_h, resize_method)
    if soft_mask:
        mask = sdmlx_tensor_gaussian_blur_mask(mask.movedim(1, -1), soft_mask, 10.).movedim(-1, 1)
        model = {**model, 'differential_mask': True, 'differential_mask_strength': soft_mask_strength}
    mask = torch.nn.functional.interpolate(mask, size=(render_h, render_w), mode='bilinear', align_corners=False)
    padded, mask, (left, top, width, height) = pad_inpaint_pixels_and_mask(
        render, mask, target_width=work_w, target_height=work_h)
    latent = vae_execute(vae, padded, encode=True)
    latent['noise_mask'] = mask
    result, _ = sample(model, vae, positive, negative, latent, seed, steps, cfg,
                       sampler_name, scheduler, denoise, force_no_cfg,
                       speed_patch=speed_patch, patch_strength=patch_strength, spectrum=spectrum, preview=preview)
    crop = result[:, top:top+height, left:left+width]
    return resize_image_tensor(crop, pixels.shape[2], pixels.shape[1], resize_method)


class MOSSRegionalLoraLoader:
    CATEGORY = 'SDMLX/Loaders'
    FUNCTION = 'apply'
    RETURN_TYPES = ('sdmlx_model',)
    RETURN_NAMES = ('sdmlx_model',)
    DESCRIPTION = ('Assign a character LoRA to a box from Create Bounding Boxes. '
                   'Chain loaders for additional characters. Lower box numbers take priority where boxes overlap.')

    @classmethod
    def INPUT_TYPES(cls):
        from .nodes import lora_file_options_with_none
        return {'required': {
            'sdmlx_model': ('sdmlx_model',),
            'elements': ('ARRAY',),
            'box_number': ('INT', {'default': 1, 'min': 1, 'max': 2147483647}),
            'lora_name': (lora_file_options_with_none(),),
            'strength_model': ('FLOAT', {'default': 1., 'min': -20., 'max': 20., 'step': .01}),
            'feather': ('FLOAT', {'default': .1, 'min': 0., 'max': .3, 'step': .01,
                                  'tooltip': 'Soft edge as a fraction of the shorter box side.'}),
            'skirt': ('FLOAT', {'default': 0., 'min': 0., 'max': .25, 'step': .01,
                                'tooltip': 'Expand the box by a fraction of the shorter canvas side.'}),
        }}

    def apply(self, sdmlx_model, elements, box_number, lora_name, strength_model, feather, skirt):
        from .moss_native.regional import region_spec
        from .nodes import resolve_lora_path_or_raise
        if not lora_name or strength_model == 0:
            return (sdmlx_model,)
        region = region_spec(elements, box_number, feather, skirt)
        path = resolve_lora_path_or_raise(lora_name)
        model = append_lora(sdmlx_model, path, strength_model, lora_name)
        model['loras'][-1]['region'] = region
        return (model,)
