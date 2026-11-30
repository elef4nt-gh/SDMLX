"""File-backed Wan Lab expert adapters. Does not promote a Suite sampler route."""
import math
from pathlib import Path


def append_lora(model, path, strength, name=None, schedule=None):
    if schedule is not None:
        raise ValueError('Wan Lab LoRAs apply for the whole expert pass; LoRA Scheduler is unsupported')
    if (model.get('model_family') != 'wan22-lab'
            or model.get('role') not in ('high', 'low', 'both')
            or not model.get('root') or model.get('wan_handle_version') != 1):
        raise ValueError('Invalid Wan Lab expert handle')
    strength = float(strength)
    if not math.isfinite(strength):
        raise ValueError('Wan LoRA strength must be finite')
    if strength == 0:
        return model
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    # Complete adapter target/shape validation belongs to the Lab worker, before
    # patching. Never allocate transformer weights in the Comfy parent process.
    item = {'path': str(path), 'role': model['role'], 'strength': strength,
            'name': name or path.name}
    return {**model, 'loras': [*model.get('loras', []), item]}
