"""MOSS Image route for the shared SDMLX Generate Prompt node."""
from .moss_assets import verify
from .moss_native.contract import ASSETS


def enhance(clip, prompt, max_length, sampling, image, thinking, use_template, system):
    import comfy.model_management as mm
    from .moss_native.backend import run
    from .qwen21_prompt import prepare_reference_images
    from .qwen21_prompt_session import release

    verify(clip, 'clip')
    arrays = {}
    media = ''
    if image is not None:
        arrays['pixels'], arrays['grids'] = prepare_reference_images(image)
        media = '<|vision_start|><|image_pad|><|vision_end|>' * len(arrays['grids'])
    if prompt.startswith('<|im_start|>'):
        formatted = prompt
    else:
        if use_template and not system:
            system = (ASSETS / 'prompt_enhancer.txt').read_text(encoding='utf-8')
        prefix = f'<|im_start|>system\n{system}<|im_end|>\n' if use_template else ''
        tail = '<think>\n' if thinking else '<think>\n\n</think>\n\n'
        formatted = f'{prefix}<|im_start|>user\n{media}{prompt}<|im_end|>\n<|im_start|>assistant\n{tail}'
    release()
    mm.unload_all_models()
    result = run({'action': 'generate', 'path': clip['path'], 'tokenizer': clip['tokenizer'],
                  'formatted': formatted, 'max_tokens': max_length, 'sampling': sampling},
                 arrays, mm.throw_exception_if_processing_interrupted)
    verify(clip, 'clip')
    generated = result['text'].item()
    reasoning, separator, caption = generated.partition('</think>')
    if separator or formatted.rstrip().endswith('<think>') or generated.lstrip().startswith('<think>'):
        return caption.strip(), reasoning.replace('<think>', '', 1).strip()
    return generated.strip(), ''
