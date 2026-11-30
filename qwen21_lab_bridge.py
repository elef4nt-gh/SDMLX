"""Experimental model-stack bridge; Qwen21 execution remains in its Lab."""
import math


def append_qwen21_lab_lora(model, path, strength, name=None):
    if model.get("model_family") != "qwen21-lab" or \
            model.get("family") != "qwen-image-2.1-lab" or not model.get("source"):
        raise ValueError("SDMLX LoRA Loader: invalid Qwen21 Lab model handle")
    strength = float(strength)
    if not math.isfinite(strength):
        raise ValueError("SDMLX LoRA Loader: LoRA strength must be finite")
    if strength == 0.:
        return model
    try:
        from qwen21_lab.turbo import inspect_adapter
    except ImportError as exc:
        raise RuntimeError("Qwen21 Lab must be installed for the experimental SDMLX LoRA bridge") from exc
    descriptor = inspect_adapter(path)
    entry = {"name": name or str(path), "path": descriptor["path"],
             "strength_model": strength, "sha256": descriptor["sha256"]}
    return {**model, "loras": [*model.get("loras", []), entry]}
