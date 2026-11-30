"""Carry the resolved sampler text with its cached output, up to the PNG writer."""
from functools import wraps
import sys


POSITIVE_PROMPT_KEY = "sdmlx_positive_prompt"


def image_with_prompt(image, text):
    if image is None or not isinstance(text, str):
        return image
    import torch
    if not isinstance(image, torch.Tensor):
        return image
    # Separate Python handle for this branch, sharing the same pixel storage.
    tagged = image.detach()
    setattr(tagged, POSITIVE_PROMPT_KEY, text)
    return tagged


def sampler_outputs(result, positive):
    text = positive.get("text", positive.get("prompt")) if isinstance(positive, dict) else None
    if not isinstance(text, str):
        return result
    image, latent = result
    return image_with_prompt(image, text), {**latent, POSITIVE_PROMPT_KEY: text}


def register_save_image():
    # During normal custom-node loading Comfy has already registered its core nodes.
    writer = getattr(sys.modules.get("nodes"), "SaveImage", None)
    if writer is None or getattr(writer.save_images, "_sdmlx_positive_prompt", False):
        return
    original = writer.save_images

    @wraps(original)
    def save_images(self, images, *args, **kwargs):
        text = getattr(images, POSITIVE_PROMPT_KEY, None)
        if type(self) is writer and isinstance(text, str):
            # Native positional arguments after images are prefix, prompt, extra_pnginfo.
            if len(args) >= 3:
                extra = {**(args[2] or {}), POSITIVE_PROMPT_KEY: text}
                args = (*args[:2], extra, *args[3:])
            else:
                kwargs["extra_pnginfo"] = {**(kwargs.get("extra_pnginfo") or {}), POSITIVE_PROMPT_KEY: text}
        return original(self, images, *args, **kwargs)

    save_images._sdmlx_positive_prompt = True
    writer.save_images = save_images
