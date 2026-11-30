"""SDMLX ports of the MOSS AnyPaint nodes. See moss_native/anypaint/LICENSE."""
import torch
from .moss_native.anypaint import helpers as ah
from .moss_nodes import text_conditioning, vae_execute
from .moss_assets import verify


class MOSSAnyPaintPrepare:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source": ("IMAGE",),
                "left": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 16}),
                "top": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 16}),
                "right": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 16}),
                "bottom": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 16}),
                "reference_max_edge": ("INT", {"default": 384, "min": 128, "max": 768, "step": 16}),
                "boundary_redraw_px": ("INT", {"default": 32, "min": 0, "max": 256, "step": 1}),
            },
            "optional": {
                "generated_mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK", "MASK", "INT", "INT")
    RETURN_NAMES = (
        "semantic_reference",
        "known_image",
        "generated_mask",
        "keep_mask",
        "canvas_width",
        "canvas_height",
    )
    FUNCTION = "prepare"
    CATEGORY = "MOSS/AnyPaint"
    DESCRIPTION = (
        "Connect source IMAGE and a MASK from SAM, Mask Editor or another mask node. "
        "White/values above 0.5 generate; black/other values preserve. "
        "For a separate black/white image use ImageToMask (red). "
        "Padding defaults to zero; add padding only for outpainting."
    )

    def prepare(
        self,
        source,
        left,
        top,
        right,
        bottom,
        reference_max_edge,
        boundary_redraw_px,
        generated_mask=None,
    ):
        if generated_mask is None:
            generated_mask = torch.zeros(
                (source.shape[0], source.shape[1], source.shape[2]),
                dtype=torch.float32,
                device=source.device,
            )
        return ah.prepare_canvas(
            source,
            generated_mask,
            left=left,
            top=top,
            right=right,
            bottom=bottom,
            reference_max_edge=reference_max_edge,
            seam_px=boundary_redraw_px,
        )


def _encode_reference_latent(vae, image):
    samples = image.movedim(-1, 1)
    height, width = samples.shape[-2:]
    target_h = ah.align_up(height)
    target_w = ah.align_up(width)
    if (target_h, target_w) != (height, width):
        samples = torch.nn.functional.interpolate(
            samples,
            (target_h, target_w),
            mode="bilinear",
            align_corners=False,
        )
    return vae_execute(vae, samples.movedim(1, -1)[..., :3], encode=True)['samples']


class MOSSAnyPaintEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("mlx_clip",),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True}),
                "vae": ("mlx_vae",),
                "semantic_reference": ("IMAGE",),
                "known_image": ("IMAGE",),
                "keep_mask": ("MASK",),
            }
        }

    RETURN_TYPES = ("mlx_conditioning", "LATENT")
    RETURN_NAMES = ("positive", "latent")
    FUNCTION = "encode"
    CATEGORY = "MOSS/AnyPaint"
    DESCRIPTION = (
        "Encode the full-canvas semantic reference and create a standard Comfy "
        "latent/noise_mask pair. KSampler performs timestep-matched known-region "
        "replacement; no final source composite is used."
    )

    def encode(
        self,
        clip,
        prompt,
        vae,
        semantic_reference,
        known_image,
        keep_mask,
    ):
        reference = _encode_reference_latent(vae, semantic_reference)
        latent = vae_execute(vae, known_image[..., :3], encode=True)
        latent['noise_mask'] = ah.token_aligned_noise_mask(keep_mask, *latent['samples'].shape[-2:], patch_size=1)
        return {**text_conditioning(clip, prompt), 'moss_reference': reference}, latent


class MOSSAnyPaintModelPatch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("sdmlx_model",),
                "kv_cache": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("sdmlx_model",)
    FUNCTION = "patch"
    CATEGORY = "MOSS/AnyPaint"
    DESCRIPTION = (
        "Register the semantic reference over the complete target canvas and "
        "cache its isolated K/V once per sampling run. Place after Load LoRA."
    )

    def patch(self, model, kv_cache=True):
        verify(model, 'model')
        return ({**model, 'moss_anypaint_cache': bool(kv_cache)},)
