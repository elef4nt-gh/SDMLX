"""Z-Image split checkpoint support for the standard Suite nodes."""
import math
from pathlib import Path

from .moss_native.contract import header, identity

FAMILY = "z-image"


def looks_like_checkpoint(path):
    try:
        values = header(path)
        return (values.get('cap_embedder.1.weight', {}).get('shape') == [3840, 2560]
                and 'noise_refiner.0.attention.k_norm.weight' in values)
    except (OSError, TypeError, ValueError, KeyError):
        return False


def model_handle(path):
    spec = header(path)
    expected = {'x_embedder.weight': [3840, 64], 'x_embedder.bias': [3840],
                'cap_pad_token': [1, 3840], 'x_pad_token': [1, 3840],
                'cap_embedder.0.weight': [2560], 'cap_embedder.1.weight': [3840, 2560],
                'cap_embedder.1.bias': [3840]}
    for name, rows, cols in [('t_embedder.mlp.0', 1024, 256), ('t_embedder.mlp.2', 256, 1024),
                             ('final_layer.adaLN_modulation.1', 3840, 256), ('final_layer.linear', 64, 3840)]:
        expected[name + '.weight'] = [rows, cols]
        expected[name + '.bias'] = [rows]
    for group, count in [('layers', 30), ('noise_refiner', 2), ('context_refiner', 2)]:
        block = {'attention.qkv.weight': [11520, 3840], 'attention.out.weight': [3840, 3840],
                 'attention.q_norm.weight': [128], 'attention.k_norm.weight': [128],
                 'feed_forward.w1.weight': [10240, 3840], 'feed_forward.w2.weight': [3840, 10240],
                 'feed_forward.w3.weight': [10240, 3840]}
        for norm in ('attention_norm1', 'attention_norm2', 'ffn_norm1', 'ffn_norm2'):
            block[norm + '.weight'] = [3840]
        if group != 'context_refiner':
            block.update({'adaLN_modulation.0.weight': [15360, 256], 'adaLN_modulation.0.bias': [15360]})
        for i in range(count):
            expected.update({f'{group}.{i}.{key}': shape for key, shape in block.items()})
    if set(spec) != set(expected) or any(spec[k]['shape'] != v or spec[k]['dtype'] != 'BF16'
                                         for k, v in expected.items()):
        raise ValueError('Z-Image requires the complete dense Comfy BF16 transformer')
    return {'type': FAMILY, 'model_family': FAMILY, 'identity': identity(path), 'path': str(path), 'loras': ()}


def clip_handle(path):
    values = header(path)
    if (values.get('model.embed_tokens.weight', {}).get('shape') != [151936, 2560]
            or values.get('model.layers.35.self_attn.q_proj.weight', {}).get('shape') != [4096, 2560]):
        raise ValueError('Z-Image needs the Qwen3-4B text encoder')
    return {'type': FAMILY, 'path': str(path), 'identity': identity(path)}


def components(path):
    import folder_paths
    from .nodes import SDMLX_VAELoader
    def lookup(category, filename):
        if folder_paths.get_full_path(category, filename):
            return filename
        matches = [name for name in folder_paths.get_filename_list(category) if Path(name).name == filename]
        if len(matches) != 1:
            raise ValueError(f'Z-Image needs {filename} in {category}. For custom selections use the component loaders.')
        return matches[0]
    clip = lookup('text_encoders', 'qwen_3_4b.safetensors')
    vae = lookup('vae', 'ae.safetensors')
    return model_handle(path), clip_handle(folder_paths.get_full_path('text_encoders', clip)), SDMLX_VAELoader().load_vae(vae)[0]


def append_lora(model, path, strength, name=None, schedule=None):
    if not math.isfinite(strength) or schedule is not None:
        raise ValueError('Z-Image supports finite constant LoRA strengths')
    if strength == 0:
        return model
    return {**model, 'loras': (*model['loras'], (identity(path), strength))}


def load_weights(model):
    import mlx.core as mx
    import numpy as np
    import torch
    import comfy.lora
    import comfy.utils
    if identity(model['path']) != model['identity']:
        raise ValueError('Z-Image weights changed. Reload the model.')
    weights = mx.load(model['path'])
    if not model['loras']:
        return weights
    translations = {k: k for k in weights}
    translations.update(comfy.utils.z_image_to_diffusers({'n_layers': 30, 'dim': 3840}))
    keys = {}
    for source, target in translations.items():
        destination = target[0] if isinstance(target, tuple) else target
        if destination not in weights or not source.endswith('.weight'):
            continue
        base = source.removesuffix('.weight')
        for alias in (base, 'diffusion_model.' + base, 'transformer.' + base,
                      'lycoris_' + base.replace('.', '_'), 'lora_unet_' + base.replace('.', '_')):
            keys[alias] = target
    patches = {}
    for stamp, strength in model['loras']:
        if identity(stamp[0]) != stamp:
            raise ValueError('Z-Image LoRA changed. Reload the adapter.')
        state = comfy.utils.load_torch_file(stamp[0], safe_load=True)
        loaded = comfy.lora.load_lora(state, keys)
        if not loaded:
            raise ValueError(f'No Z-Image transformer targets in {Path(stamp[0]).name}')
        consumed = set()
        for target, patch in loaded.items():
            key, offset = target if isinstance(target, tuple) else (target, None)
            if getattr(patch, 'name', None) != 'lora' or key not in weights:
                raise ValueError(f'Unsupported Z-Image adapter type or tensor: {key}')
            up, down, alpha, mid, dora, reshape = patch.weights
            shape = weights[key].shape
            rows = offset[2] if offset is not None else shape[0]
            if (len(shape) != 2 or up.ndim != 2 or down.ndim != 2 or down.shape[0] < 1
                    or tuple(up.shape) != (rows, down.shape[0]) or down.shape[1] != shape[1]
                    or any(v is not None for v in (mid, dora, reshape))
                    or (alpha is not None and not math.isfinite(alpha))):
                raise ValueError(f'Incompatible Z-Image low-rank matrices for {key}')
            consumed.update(patch.loaded_keys)
            patches.setdefault(key, []).append((strength, patch, 1., offset, None))
        if missing := set(state) - consumed:
            raise ValueError(f'Unrecognized Z-Image LoRA tensor: {min(missing)}')
    for key, entries in patches.items():
        original = torch.from_numpy(np.array(weights[key].astype(mx.float32)))
        patched = comfy.lora.calculate_weight(entries, original, key)
        weights[key] = mx.array(patched.numpy()).astype(weights[key].dtype)
        mx.eval(weights[key])
    return weights


def encode(clip, text):
    import comfy.sd
    import folder_paths
    if identity(clip['path']) != clip['identity']:
        raise ValueError('Z-Image encoder changed. Reload the encoder.')
    runtime = comfy.sd.load_clip(ckpt_paths=[clip['path']], clip_type=comfy.sd.CLIPType.LUMINA2,
                                 embedding_directory=folder_paths.get_folder_paths('embeddings'))
    context, _ = runtime.encode_from_tokens(runtime.tokenize(text), return_pooled=True)
    return {'type': FAMILY, 'model_family': FAMILY, 'text': text, 'cond': context.detach().cpu()}


def sample(model, vae, positive, negative, latent, seed, steps, cfg, sampler_name, scheduler,
           denoise, *, decode, preview):
    import mlx.core as mx
    import numpy as np
    import torch
    import comfy.latent_formats
    import comfy.model_management as mm
    import comfy.model_sampling
    import comfy.sample
    import comfy.utils
    from .native_samplers.host import prepare_plan
    from .native_samplers.mlx import Stepper
    from .native_samplers.schedules import schedule
    from .zimage_transformer import Transformer
    from .flux_nodes import decode_flux_latent_with_vae

    if sampler_name not in ('res_multistep', 'euler') or scheduler != 'simple':
        raise ValueError('Z-Image supports res_multistep/simple and euler/simple')
    if 'noise_mask' in latent:
        raise ValueError('Z-Image masked sampling is unsupported')
    if not 0 <= denoise <= 1 or not math.isfinite(cfg) or steps < 1:
        raise ValueError('Invalid Z-Image sampling parameters')
    for entry in (positive, negative):
        if entry.get('type') != FAMILY or 'cond' not in entry or set(entry) - {'cond', 'type', 'model_family', 'text'}:
            raise ValueError('Z-Image needs standard Qwen3-4B conditioning')
    canvas = torch.as_tensor(latent['samples']).detach().cpu().float()
    if canvas.ndim != 4 or min(canvas.shape) < 1 or any(v % 2 for v in canvas.shape[2:]):
        raise ValueError('Z-Image requires BCHW latents and image dimensions divisible by 16')
    if canvas.shape[1] == 4 and not torch.count_nonzero(canvas):
        canvas = canvas.new_zeros((canvas.shape[0], 16, *canvas.shape[2:]))
    if canvas.shape[1] != 16 or latent.get('model_family') not in (None, FAMILY, 'flux1'):
        raise ValueError('Z-Image requires a 16-channel FLUX.1 VAE latent or an empty canvas')
    fmt = comfy.latent_formats.Flux()
    raw = canvas
    if denoise:
        class Flow(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
            pass
        flow = Flow()
        flow.set_parameters(shift=3., multiplier=1.)
        curve = schedule(flow, scheduler, int(steps / denoise))[-steps-1:]
        noise = comfy.sample.prepare_noise(canvas, seed, latent.get('batch_index'))
        source = fmt.process_in(canvas) if torch.count_nonzero(canvas) else canvas
        x = mx.array(flow.noise_scaling(torch.tensor(curve[0]), noise, source).numpy())
        solver = Stepper(prepare_plan(sampler_name, curve, flow)) if sampler_name == 'res_multistep' else None
        pos = mx.array(positive['cond'].float().numpy())
        neg = mx.array(negative['cond'].float().numpy()) if cfg != 1. else None
        interrupt = mm.throw_exception_if_processing_interrupted
        mm.unload_all_models()
        interrupt()
        progress = comfy.utils.ProgressBar(steps)
        previewer = None
        if preview:
            from latent_preview import Latent2RGBPreviewer
            previewer = Latent2RGBPreviewer(fmt.latent_rgb_factors, fmt.latent_rgb_factors_bias)
        try:
            network = Transformer(load_weights(model))
            for index, sigma in enumerate(curve[:-1]):
                interrupt()
                v = network.velocity(x, sigma, pos, interrupt)
                if neg is not None:
                    uncond = network.velocity(x, sigma, neg, interrupt)
                    v = uncond + cfg * (v - uncond)
                clean = x - float(sigma) * v
                x = solver.step(index, x, clean) if solver else x + float(curve[index+1] - sigma) * v
                mx.eval(x)
                frame = previewer.decode_latent_to_preview_image('JPEG', torch.from_numpy(np.array(clean[:1]))) if previewer else None
                progress.update_absolute(index + 1, steps, frame)
            raw = fmt.process_out(torch.from_numpy(np.array(x)))
            if not torch.isfinite(raw).all():
                raise ValueError('Z-Image produced nonfinite samples')
        finally:
            network = None
            mx.clear_cache()
    out = {**latent, 'model_family': FAMILY, 'samples': raw}
    return (decode_flux_latent_with_vae(out, vae) if decode else None), out
