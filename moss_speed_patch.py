"""Author-calibrated global Comfy LoRA for MOSS Image SFT."""
from pathlib import Path

LABEL = 'MOSS Image SFT / Lvladikov Distill (4-step)'
COMFY_FILE = 'moss_sft_4step_rank_64_lora_comfyui.safetensors'
PLAIN_FILE = 'moss_sft_4step_rank_64_lora.safetensors'


def apply_speed_patch(model, selection, strength):
    if selection in (None, '', 'none', 'None', 'off'):
        return model
    if selection != LABEL:
        raise ValueError(f'MOSS Image does not recognize the selected speed patch: {selection}')
    def is_global_copy(entry):
        return 'region' not in entry and Path(entry['path']).name in (COMFY_FILE, PLAIN_FILE)

    if strength == 0:
        return {**model, 'loras': [e for e in model.get('loras', ()) if not is_global_copy(e)]}
    import folder_paths
    from .moss_nodes import append_lora
    from .nodes import resolve_lora_path_or_raise

    preferred = 'moss turbo/' + COMFY_FILE
    names = folder_paths.get_filename_list('loras')
    if preferred in names:
        name = preferred
    else:
        matches = [name for name in names if Path(name).name == COMFY_FILE]
        if len(matches) != 1:
            raise ValueError(f'MOSS speed patch needs {preferred} under models/loras '
                             f'(found {len(matches)} matching files elsewhere).')
        name = matches[0]
    path = resolve_lora_path_or_raise(name)
    # A graph may already contain this global distillation adapter. The
    # sampler's strength owns that slot when the profile is explicitly selected.
    patched = append_lora(model, path, strength, name)
    entry = patched['loras'][-1]
    ordered = []
    inserted = False
    for old in model.get('loras', ()):
        if is_global_copy(old):
            if not inserted:
                ordered.append(entry)
                inserted = True
        else:
            ordered.append(old)
    if not inserted:
        ordered.append(entry)
    return {**patched, 'loras': ordered}
