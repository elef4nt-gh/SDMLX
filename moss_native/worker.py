"""Suite-owned component worker, independent of Comfy imports and Lab install."""
from pathlib import Path
from importlib.metadata import version
import json
import math
import os
import sys
import numpy as np
import mlx.core as mx


def main(root):
    if any(version(name) != expected for name, expected in
           (('mlx', '0.32.2'), ('mlx-vlm', '0.7.4'), ('transformers', '5.14.0'))):
        raise RuntimeError('MOSS requires the pinned Suite Qwen runtime (MLX0.32.2/VLM0.7.4/HF5.14.0)')
    root = Path(root)
    request = json.loads((root/'request.json').read_text())
    with np.load(root/'input.npz', allow_pickle=False) as data:
        inputs = {k: data[k].copy() for k in data.files}
    action = request['action']
    from .comfy_inputs import EXECUTION_CONTRACT
    if action in ('text', 'sample') and request.get('execution_contract') != EXECUTION_CONTRACT:
        raise ValueError('MOSS worker requires the native Comfy execution contract')
    if action == 'generate':
        from .generation import generate
        outputs = {'text': np.asarray(generate(request, inputs))}
    elif action == 'text':
        from .text import load_text
        encoder = load_text(request['path'], request['tokenizer'], precision='fp32', execution_contract='comfy')
        outputs = {}
        for i, prompt in enumerate(request['prompts']):
            context, mask = encoder.encode(prompt)
            outputs[f'context_{i}'] = np.array(context.astype(mx.float32))
            outputs[f'mask_{i}'] = mask
    elif action == 'sample':
        from .model import load_transformer
        from .lora import merge_comfy_adapters
        from .sampling import Recipe, sample
        sampler_name = request.get('sampler_name', 'euler')
        sampling_options = {'sampler_name': sampler_name}
        if sampler_name == 'er_sde':
            sampling_options['er_sde_coefficients'] = inputs['er_sde_coefficients']
        if sampler_name in ('er_sde', 'euler_ancestral', 'lcm'):
            sampling_options['er_sde_noise'] = np.load(root/'er_sde_noise.npy',
                                                       mmap_mode='r', allow_pickle=False)
        elif sampler_name == 'res_multistep':
            sampling_options['res_multistep_coefficients'] = inputs['res_multistep_coefficients']
        model = load_transformer(request['path'], precision=request['precision'])
        entries = request['loras']
        for entry in entries:
            entry['identity'] = tuple(entry['identity'])
        global_entries = [entry for entry in entries if 'region' not in entry]
        merge_comfy_adapters(model, global_entries, temporary_dtype=request['lora_temporary_dtype'])
        regional_entries = [entry for entry in entries if 'region' in entry]
        if regional_entries:
            from .regional import attach_regional
            model = attach_regional(model, regional_entries, inputs['noise'].shape[-2:])
        def pair(prefix):
            return mx.array(inputs[prefix], dtype=mx.float32), inputs[prefix+'_mask']
        def progress(step, total):
            (root/'progress.tmp').write_text(json.dumps({'step': step, 'total': total}))
            os.replace(root/'progress.tmp', root/'progress.json')
        options = {}
        if request.get('preview', False):
            from .preview import PreviewWriter
            preview = PreviewWriter(root, request.get('preview_size', 512))
            options['preview_callback'] = preview.capture
        for key in ('initial_sigma', 'mask_strength'):
            if key in inputs:
                options[key] = float(inputs[key])
        for key in ('source', 'noise_mask', 'mask_thresholds'):
            if key in inputs:
                options[key] = mx.array(inputs[key])
        if any(label+'_reference' in inputs for label in ('positive', 'negative')):
            cache = {}
            def reference_provider(label):
                if label+'_reference' not in inputs:
                    return None
                if label in cache:
                    return cache[label]
                result = model.reference_keys_values(mx.array(inputs[label+'_reference']),
                                                     mx.array(inputs[label+'_reference_rope']))
                if request['cache_reference']:
                    cache[label] = result
                return result
            options['reference_provider'] = reference_provider
        result = sample(model, mx.array(inputs['noise']), pair('positive'),
            pair('negative') if not math.isclose(request['cfg'], 1.) else None,
            Recipe(steps=request['steps'], cfg=request['cfg']), callback=progress,
            curve=inputs['curve'], execution_contract=EXECUTION_CONTRACT,
            timestep_features=inputs['timestep_features'],
            positive_rotary=inputs['positive_rotary_sin_cos'],
            negative_rotary=inputs.get('negative_rotary_sin_cos'), **sampling_options, **options)
        outputs = {'latent': np.array(result.astype(mx.float32))}
    elif action == 'encode':
        from .vae import load_vae
        model = load_vae(request['path'], encode=True)
        outputs = {'latent': np.array(model(mx.array(inputs['pixels'])))}
    elif action == 'decode':
        from .vae import load_vae
        model = load_vae(request['path'])
        packed = mx.array(inputs['latent'])
        if 'tile_size' in request:
            from .vae import decode_packed_tiled
            decoded = decode_packed_tiled(model, packed, request['tile_size'], request['overlap'])
        else:
            decoded = model.decode_packed(packed)
        image = mx.clip(decoded.transpose(0, 2, 3, 1)/2.+.5, 0, 1)
        outputs = {'image': np.array(image.astype(mx.float32))}
    else:
        raise ValueError('Unknown MOSS component phase')
    np.savez(root/'result.npz', **outputs)


if __name__ == '__main__':
    main(sys.argv[1])
