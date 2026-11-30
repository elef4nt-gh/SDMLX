"""Qwen Image 2.1 on Suite sockets, independent of the optional Lab install."""
from pathlib import Path
import math

import numpy as np
import torch
import mlx.core as mx
import comfy.model_management
import comfy.utils
from comfy_api.latest import io

from .qwen21_assets import FAMILY
from .qwen21_native import residency


def require_component(handle, component):
    if not isinstance(handle, dict) or handle.get("type") != FAMILY or \
            handle.get("component") != component or not handle.get("source"):
        raise ValueError(f"Qwen21 requires a Qwen Image 2.1 {component} component")
    if component == "clip" and Path(handle["source"]).is_file():
        from .qwen21_native.single_file import identity
        if handle.get("cache_key") != (FAMILY, "single-file", *identity(handle["source"])):
            raise ValueError("Qwen21 text encoder changed since selection; load it again")
    return handle["source"]


def text_conditioning(clip, text):
    require_component(clip, "clip")
    return {"model_family": FAMILY, "family": FAMILY, "prompt": text,
            "clip": dict(clip), "deferred": True}


def condition(clip, prompt, negative_prompt, vae=None, resolution=1024, images=None,
              *, skip_negative=False):
    from .qwen21_native.edit import prepare_images, encode_conditioning
    root = require_component(clip, "clip")
    vae_root = require_component(vae, "vae") if vae is not None else None
    if type(resolution) is not int or not 0 <= resolution <= 4096 or resolution % 32:
        raise ValueError("Qwen21 reference resolution must be 0..4096 in steps of 32")
    images = images or {}
    if len(images) > 16 or any(k not in {f"image_{i}" for i in range(1, 17)} for k in images):
        raise ValueError("Qwen21 expects ordered image_1..image_16 slots")
    rgb, rgba, width, height = prepare_images(images, resolution)
    comfy.model_management.unload_all_models()
    prompts = [prompt] if skip_negative else [prompt, negative_prompt]
    conditions = encode_conditioning(root, prompts, rgb, rgba,
        vae is not None, comfy.model_management.throw_exception_if_processing_interrupted,
        vae_root=vae_root)
    for c in conditions:
        c["model_family"] = FAMILY
    if skip_negative:
        conditions.append({**conditions[0], "prompt": negative_prompt, "hidden": None,
                           "_qwen21_negative_skipped_cfg1": True})
    latent = {"samples": torch.zeros((1, 64, height // 16, width // 16)),
              "model_family": FAMILY}
    return *conditions, latent


class SDMLXQwen21Conditioning(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="SDMLXQwen21Conditioning",
            display_name="🍏 SDMLX Text Encode Qwen Image 2.1", category="SDMLX/Conditioning",
            inputs=[io.Custom("mlx_clip").Input("clip"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.String.Input("negative_prompt", multiline=True, dynamic_prompts=True),
                io.Custom("mlx_vae").Input("vae", optional=True),
                io.Int.Input("resolution", default=1024, min=0, max=4096, step=32),
                io.Autogrow.Input("images", template=io.Autogrow.TemplateNames(
                    io.Image.Input("image"), names=[f"image_{i}" for i in range(1, 17)], min=0))],
            outputs=[io.Custom("mlx_conditioning").Output(display_name="positive"),
                     io.Custom("mlx_conditioning").Output(display_name="negative"),
                     io.Latent.Output(display_name="latent")])

    @classmethod
    def execute(cls, clip, prompt, negative_prompt, vae=None, resolution=1024, images=None):
        return io.NodeOutput(*condition(clip, prompt, negative_prompt, vae, resolution, images))


class SDMLXQwen21Inpaint:
    """Carry the scene, mask and Qwen-specific options to the Detailer."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "mask": ("MASK",),
                             "realign": ("BOOLEAN", {"default": True})},
                "optional": {"reference_image_1": ("IMAGE",), "reference_image_2": ("IMAGE",),
                             "reference_mask_1": ("MASK",), "reference_mask_2": ("MASK",)},
                "hidden": {"unique_id": "UNIQUE_ID", "prompt": "PROMPT"}}

    RETURN_TYPES = ("IMAGE", "MASK", "sdmlx_qwen21_inpaint")
    RETURN_NAMES = ("image", "mask", "qwen_setup")
    FUNCTION = "prepare"
    CATEGORY = "SDMLX/Inpaint"

    def prepare(self, image, mask, realign=True, reference_image_1=None,
                reference_image_2=None, unique_id=None, prompt=None,
                reference_mask_1=None, reference_mask_2=None):
        from .nodes import restore_paired_mask_editor_source
        image, _ = restore_paired_mask_editor_source(image, prompt, unique_id)
        references, masks = [], []
        for number, (ref, ref_mask) in enumerate(((reference_image_1, reference_mask_1),
                                                   (reference_image_2, reference_mask_2)), start=1):
            if ref is None:
                if ref_mask is not None:
                    raise ValueError(f"Qwen21 Inpaint: reference_mask_{number} requires reference_image_{number}")
                continue
            if ref_mask is not None:
                ref, _ = restore_paired_mask_editor_source(
                    ref, prompt, unique_id, image_input_name=f"reference_image_{number}",
                    mask_input_name=f"reference_mask_{number}")
            references.append(ref)
            masks.append(ref_mask)
        setup = {"family": FAMILY, "realign": bool(realign), "references": references}
        if any(ref_mask is not None for ref_mask in masks):
            setup["reference_masks"] = masks
        return image, mask, setup


def prepare_detailer_references(setup):
    """Independently constrain extra images; never change crop/mask geometry."""
    if setup is None:
        return {}
    if not isinstance(setup, dict) or setup.get("family") != FAMILY:
        raise ValueError("Qwen21 Detailer requires a Qwen 2.1 inpaint setup")
    references = setup.get("references")
    if not isinstance(references, (list, tuple)) or len(references) > 2:
        raise ValueError("Qwen21 Detailer expects at most two reference images")
    masks = setup.get("reference_masks", [None] * len(references))
    if not isinstance(masks, (list, tuple)) or len(masks) != len(references):
        raise ValueError("Qwen21 Detailer reference masks must match reference images")
    result = {}
    for index, (image, ref_mask) in enumerate(zip(references, masks), start=3):
        if not torch.is_tensor(image) or image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] not in (3, 4):
            raise ValueError("Qwen21 Detailer reference must be one RGB or RGBA image")
        image = image.detach().cpu().float()
        if min(image.shape[1:3]) < 1 or not bool(torch.isfinite(image).all()):
            raise ValueError("Qwen21 Detailer reference must be non-empty and finite")
        height, width = image.shape[1:3]
        if ref_mask is not None:
            if not torch.is_tensor(ref_mask):
                raise ValueError("Qwen21 reference mask must be a MASK tensor")
            ref_mask = ref_mask.detach().cpu().float()
            if ref_mask.ndim == 2:
                ref_mask = ref_mask.unsqueeze(0)
            if (ref_mask.ndim != 3 or ref_mask.shape[0] != 1 or
                    min(ref_mask.shape[1:]) < 1 or not bool(torch.isfinite(ref_mask).all())):
                raise ValueError("Qwen21 reference mask must be one non-empty, finite MASK tensor")
            ref_mask = ref_mask.clamp(0., 1.)
            active = ref_mask[0] > (1. / 255.)
            if bool(active.any()):
                if tuple(ref_mask.shape) != (1, height, width):
                    raise ValueError("Qwen21 reference mask must match its reference image")
                ys = torch.nonzero(active.any(dim=1), as_tuple=True)[0]
                xs = torch.nonzero(active.any(dim=0), as_tuple=True)[0]
                y0, y1 = int(ys[0]), int(ys[-1]) + 1
                x0, x1 = int(xs[0]), int(xs[-1]) + 1
                pad_x, pad_y = math.ceil((x1 - x0) * .1), math.ceil((y1 - y0) * .1)
                x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
                x1, y1 = min(width, x1 + pad_x), min(height, y1 + pad_y)
                image = image[:, y0:y1, x0:x1, :]
                alpha = ref_mask[:, y0:y1, x0:x1, None]
                if image.shape[-1] == 4:
                    alpha = alpha * image[..., 3:4].clamp(0., 1.)
                image = (image[..., :3].clamp(0., 1.) * alpha + (1. - alpha)).contiguous()
                height, width = image.shape[1:3]
        if max(height, width) > 1024:
            scale = 1024 / max(height, width)
            image = torch.nn.functional.interpolate(
                image.movedim(-1, 1), size=(max(1, round(height * scale)),
                                          max(1, round(width * scale))),
                mode="bicubic", align_corners=False, antialias=True,
            ).movedim(1, -1).clamp(0., 1.).contiguous()
        result[f"image_{index}"] = image
    return result


def append_lora(model, path, strength, name=None):
    from .qwen21_native.turbo import inspect_adapter
    if model.get("model_family") != FAMILY:
        raise ValueError("Qwen21 LoRA requires a Qwen21 model")
    strength = float(strength)
    if not math.isfinite(strength):
        raise ValueError("LoRA strength must be finite")
    if strength == 0.:
        return model
    descriptor = inspect_adapter(path)
    entry = {"path": descriptor["path"], "name": name or str(path),
             "sha256": descriptor["sha256"], "strength_model": strength}
    return {**model, "loras": [*model.get("loras", []), entry]}


def sample(model, vae, positive, negative, latent, seed, steps, cfg,
           sampler_name, scheduler, denoise, force_no_cfg=False,
           speed_patch=None, patch_strength=1., preview=False, sigmas=None):
    from .qwen21_native.runtime import generate
    from .qwen21_native.contract import validate_canvas
    require_component(vae, "vae")
    if float(denoise) != 1.:
        raise ValueError("Qwen Image 2.1 Suite: reference editing requires denoise=1.0")
    if "noise_mask" in latent:
        raise ValueError("Qwen21 reference editing is not masked latent inpainting")
    shape = latent["samples"].shape
    if len(shape) != 4 or shape[0] != 1 or shape[1] not in (4, 64):
        raise ValueError("Qwen21 expects one NCHW canvas latent (4 or 64 channels)")
    if latent.get("model_family", FAMILY) != FAMILY:
        raise ValueError("Qwen21 received a latent from a different model family")
    if shape[1] == 4:
        if bool(torch.count_nonzero(latent["samples"]).item()):
            raise ValueError("Qwen21 accepts an empty four-channel canvas, not an SDXL image latent")
        # Comfy fix_empty_latent_channels rounds the EmptyLatentImage spatial
        # dimensions from ratio8 to this model's ratio16 (including ties-to-even).
        width, height = round(shape[3] / 2) * 16, round(shape[2] / 2) * 16
    else:
        width, height = int(shape[3] * 16), int(shape[2] * 16)
    validate_canvas(width, height)
    cfg = 1. if force_no_cfg else float(cfg)
    if cfg != 1. and negative.get('_qwen21_negative_skipped_cfg1'):
        raise ValueError('Qwen21 negative conditioning was skipped for CFG=1 and cannot be used with CFG>1')
    from .qwen21_speed_patches import runtime_options
    if sigmas is not None:
        from .qwen21_sigmas import read_sigmas
        from .qwen21_speed_patches import PROFILES
        sigmas = read_sigmas(sigmas)
        if speed_patch in PROFILES and PROFILES[speed_patch][2] is not None:
            raise ValueError("Qwen21: external sigmas cannot be combined with a fixed Speed Patch profile; select its standard profile or None")
        steps = len(sigmas) - 1
    speed_options = runtime_options(speed_patch, steps, cfg, negative["prompt"],
        patch_strength, model,
        references=max((len(c.get("reference_latents", ())) for c in (positive, negative)), default=0),
        interrupt=comfy.model_management.throw_exception_if_processing_interrupted)
    conditions = [positive, negative]
    if any(c.get("deferred") for c in conditions):
        if not all(c.get("deferred") for c in conditions):
            raise ValueError("Qwen21: do not mix text-only and reference-image conditioning")
        if positive["clip"] != negative["clip"]:
            raise ValueError("Qwen21 positive/negative must use the same selected text encoder")
        options = {'skip_negative': True} if cfg == 1. else {}
        conditions = list(condition(positive["clip"], positive["prompt"], negative["prompt"], **options)[:2])
    comfy.model_management.unload_all_models()
    progress = comfy.utils.ProgressBar(steps)
    progress_callback = progress.update_absolute
    preview_options = {}
    if preview:
        from .qwen21_preview import Qwen21Preview
        from latent_preview import MAX_PREVIEW_RESOLUTION
        bridge = Qwen21Preview(progress, steps, MAX_PREVIEW_RESOLUTION)
        progress_callback = bridge.update
        preview_options["preview_callback"] = bridge.capture
    if scheduler != "simple":
        speed_options["scheduler_route"] = scheduler
    if sigmas is not None:
        speed_options["external_sigmas"] = sigmas
    rgba, samples = generate(model["source"], positive["prompt"], negative["prompt"],
        seed, width, height, steps, cfg, conditioning=conditions, sampler_name=sampler_name,
        prefix_cache=model.get("prefix_cache", True),
        normal_loras=speed_options.pop("normal_loras", model.get("loras", ())),
        transformer_checkpoint=model["transformer_checkpoint"],
        decode_root=vae["source"],
        **speed_options,
        **preview_options,
        interrupt=comfy.model_management.throw_exception_if_processing_interrupted,
        progress=progress_callback)
    return torch.from_numpy(rgba), {"samples": torch.from_numpy(samples),
        "model_family": FAMILY, "type": FAMILY}


def detail_inpaint(
    mlx_model, mlx_vae, positive, negative, image, mask,
    crop, guide_size, guide_size_for, max_size, resize_method,
    soft_mask, soft_mask_strength, crop_blend, denoise, seed,
    steps, cfg, sampler_name, scheduler, force_no_cfg, speed_patch,
    patch_strength, spectrum_acceleration, max_megapixels, preview,
    speed_patch_input=None, spectrum_acceleration_advanced=None,
    unique_id=None, prompt=None, qwen_realign=False, qwen_setup=None,
):
    """Reference-edit a prepared crop, then paste only through its input mask."""
    from .nodes import (
        restore_paired_mask_editor_source, mask_to_chw, normalize_nonempty_mask,
        mask_bounds, crop_bbox_by_factor, align_bbox_size_to_multiple,
        detailer_guide_render_size, round_up_to_multiple, resize_image_tensor,
        composite_inpaint_detailer_crop, speed_patch_override,
    )

    if float(denoise) != 1.:
        raise ValueError("Qwen21 Detailer: reference editing requires denoise=1.0")
    if int(soft_mask) != 0 or float(soft_mask_strength) != 1.:
        raise ValueError("Qwen21 Detailer: SDXL differential masking is unsupported; "
                         "use soft_mask=0 and soft_mask_strength=1.0. "
                         "Use crop_blend for final composite feathering.")
    if spectrum_acceleration not in ("off", False, None) or spectrum_acceleration_advanced is not None:
        raise ValueError("Qwen21 Detailer: Spectrum is unsupported; select off")
    for label, c in (("positive", positive), ("negative", negative)):
        if not isinstance(c, dict) or not c.get("deferred") or not isinstance(c.get("prompt"), str):
            raise ValueError(f"Qwen21 Detailer: {label} must come from ordinary SDMLX CLIP Text Encode; "
                             "reference conditioning must be rebuilt after cropping")
        require_component(c.get("clip"), "clip")
    if positive["clip"] != negative["clip"]:
        raise ValueError("Qwen21 Detailer: positive/negative must use the same selected text encoder")
    require_component(mlx_vae, "vae")

    image_t = image.detach().cpu().float()
    if image_t.ndim != 4 or image_t.shape[0] != 1 or image_t.shape[-1] != 3:
        raise ValueError("Qwen21 Detailer expects one RGB image [1,H,W,3]")
    image_t, _ = restore_paired_mask_editor_source(image_t, prompt, unique_id)
    height, width = image_t.shape[1:3]
    mask_chw = mask_to_chw(mask, height, width)
    if mask_chw.shape[:2] != (1, 1):
        raise ValueError("Qwen21 Detailer expects one mask [1,H,W]")
    if not bool(torch.isfinite(image_t).all()) or not bool(torch.isfinite(mask_chw).all()):
        raise ValueError("Qwen21 Detailer image/mask must contain finite values")
    mask_chw = normalize_nonempty_mask(mask_chw)
    if not bool(torch.any(mask_chw > .01)):
        return torch.clamp(image_t, 0., 1.)

    bbox = mask_bounds(mask_chw[0, 0])
    crop_bbox = align_bbox_size_to_multiple(
        crop_bbox_by_factor(bbox, width, height, crop), width, height, 8)
    x0, y0, x1, y1 = crop_bbox
    crop_image = image_t[:, y0:y1, x0:x1, :]
    crop_mask = mask_chw[:, :, y0:y1, x0:x1]
    crop_h, crop_w = crop_image.shape[1:3]
    render_w, render_h, _ = detailer_guide_render_size(
        crop_w, crop_h, bbox, guide_size, bool(guide_size_for), max_size)
    # Qwen's conditioner uses a32-pixel grid; resolution0 below must be a no-op.
    render_w = round_up_to_multiple(render_w, 32)
    render_h = round_up_to_multiple(render_h, 32)
    if render_w * render_h > int(max(1., float(max_megapixels)) * 1_000_000):
        raise ValueError(f"Qwen21 Detailer: work crop {render_w}x{render_h} exceeds max_megapixels; "
                         "reduce crop/guide_size/max_size or increase the limit")
    crop_render = resize_image_tensor(crop_image, render_w, render_h, resize_method)
    reference_mask = torch.nn.functional.interpolate(
        crop_mask, size=(render_h, render_w), mode="bilinear", align_corners=False
    ).movedim(1, -1).expand(-1, -1, -1, 3).contiguous()
    # Never reuse full-frame or previous-run reference tensors for this crop.
    references = {"image_1": crop_render, "image_2": reference_mask}
    references.update(prepare_detailer_references(qwen_setup))
    options = {'skip_negative': True} if force_no_cfg or float(cfg) == 1. else {}
    pos, neg, latent = condition(
        positive["clip"], positive["prompt"], negative["prompt"],
        vae=mlx_vae, resolution=0,
        images=references, **options)
    generated, _ = sample(
        mlx_model, mlx_vae, pos, neg, latent, seed, steps, cfg,
        sampler_name, scheduler, denoise, force_no_cfg=force_no_cfg,
        speed_patch=speed_patch_override(speed_patch, speed_patch_input),
        patch_strength=patch_strength, preview=preview)
    if generated.ndim != 4 or generated.shape[0] != 1 or generated.shape[-1] not in (3, 4):
        raise ValueError("Qwen21 Detailer received an invalid generated crop")
    if tuple(generated.shape[1:3]) != (render_h, render_w) or not bool(torch.isfinite(generated).all()):
        raise ValueError("Qwen21 Detailer received a changed canvas or non-finite crop")
    if qwen_realign:
        from .qwen21_realign import align_generated_crop
        aligned, report = align_generated_crop(generated[..., :3], crop_render)
        print(f"Qwen21 Detailer realign: {report}", flush=True)
        generated = aligned
    rendered = resize_image_tensor(generated[..., :3], crop_w, crop_h, resize_method)
    output, _ = composite_inpaint_detailer_crop(
        image_t, rendered, crop_mask, crop_bbox, crop_blend)
    print(f"Qwen21 Detailer: crop={crop_bbox}, render={render_w}x{render_h}, "
          f"composite=input_mask, crop_blend={int(crop_blend)}", flush=True)
    return torch.clamp(output, 0., 1.)


@residency.buffered
def vae_execute(handle, value, encode=False):
    from .qwen21_native.runtime import load_component, release_memory
    from .qwen21_native.native.model.qwen21_vae.qwen21_vae import Qwen21VAE
    root = require_component(handle, "vae")
    interrupt = comfy.model_management.throw_exception_if_processing_interrupted
    model = output = None
    try:
        comfy.model_management.unload_all_models()
        interrupt()
        model = load_component(root, "vae", Qwen21VAE(), interrupt)
        dtype = model.post_quant_conv.conv.weight.dtype
        if encode:
            if value.ndim != 4 or value.shape[-1] not in (3, 4) or \
                    any(v % 16 for v in value.shape[1:3]):
                raise ValueError("Qwen21 VAE expects RGB/RGBA with dimensions divisible by 16")
            pixels = mx.array(value.detach().cpu().float().numpy()).transpose(0, 3, 1, 2)
            if pixels.shape[1] == 3:
                pixels = mx.concatenate((pixels, mx.ones_like(pixels[:, :1])), axis=1)
            output = model.encode((pixels * 2. - 1.).astype(dtype))
        else:
            if value.get("model_family") != FAMILY:
                raise ValueError("Qwen21 VAE requires a tagged Qwen21 latent")
            samples = value["samples"]
            if samples.ndim != 4 or samples.shape[1] != 64:
                raise ValueError("Qwen21 VAE requires 64 latent channels")
            samples = samples.detach().cpu().float().numpy() if isinstance(samples, torch.Tensor) else samples
            output = model.decode(mx.array(samples).astype(dtype))
            output = mx.clip(output / 2. + .5, 0., 1.).transpose(0, 2, 3, 1)
        mx.eval(output)
        if not bool(mx.all(mx.isfinite(output)).item()):
            raise FloatingPointError("Qwen21 VAE produced non-finite output")
        result = torch.from_numpy(np.array(output.astype(mx.float32)))
        return {"samples": result, "type": FAMILY, "model_family": FAMILY} if encode else result
    finally:
        del model, output
        release_memory()


NODE_CLASS_MAPPINGS = {"SDMLXQwen21Conditioning": SDMLXQwen21Conditioning,
                       "SDMLXQwen21Inpaint": SDMLXQwen21Inpaint}
NODE_DISPLAY_NAME_MAPPINGS = {"SDMLXQwen21Conditioning": "🍏 SDMLX Text Encode Qwen Image 2.1",
                              "SDMLXQwen21Inpaint": "🍏 SDMLX Qwen 2.1 Inpaint"}
