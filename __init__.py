WEB_DIRECTORY = "./web"

_NODE_DISPLAY_NAMES = {
    "SDMLX_MOSSRegionalLoraLoader": "🍏 SDMLX MOSS Regional LoRA Loader",
    "SDMLX_MOSSAnyPaintPrepare": "🍏 SDMLX MOSS AnyPaint Prepare",
    "SDMLX_MOSSAnyPaintEncode": "🍏 SDMLX MOSS AnyPaint Encode",
    "SDMLX_MOSSAnyPaintModelPatch": "🍏 SDMLX MOSS AnyPaint Model Patch",
    "SDMLXTextEncodeKrea2OstrisEdit": "🍏 SDMLX Krea 2 Ostris Edit — Text Encode",
    "SDMLXKrea2OstrisEditModelPatch": "🍏 SDMLX Krea 2 Ostris Edit — Model Patch",
    "SDMLXKrea2EditGroundedEncode": "🍏 SDMLX Krea 2 Identity Edit — Grounded Encode",
    "SDMLXKrea2EditModelPatch": "🍏 SDMLX Krea 2 Identity Edit — Source Patch",
    "SDMLX_LoadImageScale": "🍏 SDMLX LoadImage Scale",
    "SDMLX_LoadImageAdvanced": "🍏 SDMLX Load Image Advanced",
    "SDMLX_GaussianBlurMask": "🍏 SDMLX Gaussian Blur Mask",
    "SDMLX_CheckpointLoader": "🍏 SDMLX Loader Universal",
    "SDMLX_Loader": "🍏 SDMLX Loader",
    "SDMLX_CLIPLoader": "🍏 SDMLX CLIP Loader",
    "SDMLX_DualCLIPLoader": "🍏 SDMLX Dual CLIP Loader",
    "SDMLX_VAELoader": "🍏 SDMLX VAE Loader",
    "SDMLX_CLIPTextEncode": "🍏 SDMLX CLIP Text Encode",
    "SDMLX_LTX2Conditioning": "🍏 SDMLX LTX-2 Conditioning",
    "SDMLXLTX2KeyframeConditioning": "🍏 SDMLX LTX-2 Keyframe Conditioning",
    "SDMLX_ConditioningZeroOut": "🍏 SDMLX Conditioning Zero Out",
    "SDMLX_FluxGuidance": "🍏 SDMLX FLUX Guidance",
    "SDMLX_LoraLoader": "🍏 SDMLX LoRA Loader",
    "SDMLX_MultiLoraLoader": "🍏 SDMLX Multi LoRA Loader",
    "SDMLX_SpeedPatchConverter": "🍏 SDMLX Speed Patch Converter",
    "SDMLX_SpectrumBoost": "🍏 SDMLX Spectrum Advanced",
    "SDMLX_LoraSchedule": "🍏 SDMLX Scheduler",
    "SDMLX_IPAdapterLoader": "🍏 SDMLX IP-Adapter Loader",
    "SDMLX_CLIPVisionLoader": "🍏 SDMLX CLIP Vision Loader",
    "SDMLX_IPAdapterMLXCLIPVisionEncode": "🍏 SDMLX CLIP Vision Encode",
    "SDMLX_InsightFaceLoader": "🍏 SDMLX InsightFace Loader",
    "SDMLX_InsightFaceAlignCrop": "🍏 SDMLX InsightFace Align Crop",
    "SDMLX_ApplyIPAdapter": "🍏 SDMLX Apply IP-Adapter",
    "SDMLX_ApplyIPAdapterFaceID": "🍏 SDMLX Apply IP-Adapter FaceID",
    "SDMLX_ApplyIPAdapterFaceIDAIO": "🍏 SDMLX FaceID AIO",
    "SDMLX_DifferentialDiffusion": "🍏 SDMLX Differential Diffusion",
    "SDMLX_KSampler": "🍏 SDMLX KSampler",
    "SDMLX_KSamplerAdvanced": "🍏 SDMLX KSampler Advanced",
    "SDMLX_VAEDecode": "🍏 SDMLX VAE Decode",
    "SDMLX_VAEEncode": "🍏 SDMLX VAE Encode",
    "SDMLX_PromptSlotSwitcher": "🍏 SDMLX Prompt Switcher",
    "SDMLX_LoadPrompt": "🍏 SDMLX Load Prompt",
    "SDMLX_ControlNetUnionLoader": "🍏 SDMLX ControlNet Union ProMax Loader",
    "SDMLX_ApplyControlNet": "🍏 SDMLX Apply ControlNet",
    "SDMLX_InpaintConditioning": "🍏 SDMLX Inpaint Conditioning",
    "SDMLX_InpaintDetailer": "🍏 SDMLX Inpaint Detailer",
    "SDMLX_HiresFix": "🍏 SDMLX Hires Fix",
    "SDMLX_TiledUpscale": "🍏 SDMLX Tiled Upscale",
    "SDMLX_NumberPicker": "🍏 SDMLX Number Picker",
    "SDMLXFluxNativeLoader": "🍏 SDMLX Load Diffusion Model",
    "SDMLX_CLIPTextEncodeFlux": "🍏 SDMLX CLIP Text Encode Flux",
    "SDMLXFluxNativeSampler": "🍏 SDMLX KSampler (FLUX.1)",
    "SDMLXFluxSeaCacheAdvanced": "🍏 SDMLX FLUX SeaCache Advanced",
    "SDMLXFluxLUAAdapter": "🍏 SDMLX FLUX LUA Adapter",
    "SDMLXFluxKontextImageScale": "🍏 SDMLX FLUX Kontext Scale",
    "SDMLXFluxEmptyLatentImage": "🍏 SDMLX Empty Latent Image FLUX.1",
    "SDMLXFlux2ScaleToMegapixels": "🍏 SDMLX Scale To Megapixels",
    "SDMLXFlux2EmptyLatentImage": "🍏 SDMLX Empty Latent Image FLUX.2",
    "SDMLXFlux2ReferenceLatent": "🍏 SDMLX Reference Latent",
    "SDMLXFlux2KleinKSampler": "🍏 SDMLX KSampler (FLUX.2-klein)",
    "SDMLXFlux2KleinEnhancerAdvanced": "🍏 SDMLX FLUX.2 Klein Enhancer Advanced",
    "SDMLXFlux2KleinEnhancedEditSampler": "🍏 SDMLX KSampler (FLUX.2-klein Enhanced Edit)",
    "SDMLXQwenImageEditConditioning": "🍏 SDMLX Qwen Image Edit Conditioning",
    "SDMLXQwenImageEditPlusConditioning": "🍏 SDMLX Qwen Image Edit Conditioning Plus",
    "SDMLXQwenTokenBudget": "🍏 SDMLX Qwen Token Budget",
    "SDMLXQwen21Conditioning": "🍏 SDMLX Text Encode Qwen Image 2.1",
    "SDMLXQwen21Inpaint": "🍏 SDMLX Qwen 2.1 Inpaint",
    "SDMLXQwenModelSamplingAuraFlow": "🍏 SDMLX Qwen ModelSampling AuraFlow",
    "SDMLXLTX2Sampler": "🍏 SDMLX KSampler (LTX-2)",
    "SDMLXRIFEFrameInterpolate": "🍏 SDMLX RIFE Frame Interpolate (MLX)",
    "SDMLXCreateVideo": "🍏 SDMLX Create Video",
}

_NODE_CATEGORIES = {
    "SDMLX_MOSSAnyPaintPrepare": "MOSS/AnyPaint",
    "SDMLX_MOSSAnyPaintEncode": "MOSS/AnyPaint",
    "SDMLX_MOSSAnyPaintModelPatch": "MOSS/AnyPaint",
    "SDMLX_MOSSRegionalLoraLoader": "SDMLX/Loaders",
    "SDMLXTextEncodeKrea2OstrisEdit": "SDMLX/Conditioning",
    "SDMLXKrea2OstrisEditModelPatch": "SDMLX/Conditioning",
    "SDMLXKrea2EditGroundedEncode": "SDMLX/Conditioning",
    "SDMLXKrea2EditModelPatch": "SDMLX/Conditioning",
    "SDMLXCreateVideo": "SDMLX/Image",
    "SDMLX_LoadImageScale": "SDMLX/Image",
    "SDMLX_LoadImageAdvanced": "SDMLX/Image",
    "SDMLX_GaussianBlurMask": "SDMLX/Mask",
    "SDMLX_CheckpointLoader": "SDMLX/Loaders",
    "SDMLX_Loader": "SDMLX/Loaders",
    "SDMLX_CLIPLoader": "SDMLX/Loaders",
    "SDMLX_DualCLIPLoader": "SDMLX/Loaders",
    "SDMLX_VAELoader": "SDMLX/Loaders",
    "SDMLX_CLIPTextEncode": "SDMLX/Conditioning",
    "SDMLX_LTX2Conditioning": "SDMLX/Conditioning",
    "SDMLXLTX2KeyframeConditioning": "SDMLX/Conditioning",
    "SDMLX_ConditioningZeroOut": "SDMLX/Conditioning",
    "SDMLX_FluxGuidance": "SDMLX/Conditioning",
    "SDMLX_LoraLoader": "SDMLX/LoRA",
    "SDMLX_MultiLoraLoader": "SDMLX/LoRA",
    "SDMLX_SpeedPatchConverter": "SDMLX/Utilities",
    "SDMLX_SpectrumBoost": "SDMLX/Advanced",
    "SDMLX_LoraSchedule": "SDMLX/Advanced",
    "SDMLX_IPAdapterLoader": "SDMLX/IPAdapter",
    "SDMLX_CLIPVisionLoader": "SDMLX/IPAdapter",
    "SDMLX_IPAdapterMLXCLIPVisionEncode": "SDMLX/IPAdapter",
    "SDMLX_InsightFaceLoader": "SDMLX/IPAdapter",
    "SDMLX_InsightFaceAlignCrop": "SDMLX/IPAdapter",
    "SDMLX_ApplyIPAdapter": "SDMLX/IPAdapter",
    "SDMLX_ApplyIPAdapterFaceID": "SDMLX/IPAdapter",
    "SDMLX_ApplyIPAdapterFaceIDAIO": "SDMLX/IPAdapter",
    "SDMLX_DifferentialDiffusion": "SDMLX/Inpaint",
    "SDMLX_KSampler": "SDMLX/Sampling",
    "SDMLX_KSamplerAdvanced": "SDMLX/Sampling",
    "SDMLX_VAEDecode": "SDMLX/Latent",
    "SDMLX_VAEEncode": "SDMLX/Latent",
    "SDMLX_PromptSlotSwitcher": "SDMLX/Utilities",
    "SDMLX_LoadPrompt": "SDMLX/Utilities",
    "SDMLX_ControlNetUnionLoader": "SDMLX/ControlNet",
    "SDMLX_ApplyControlNet": "SDMLX/ControlNet",
    "SDMLX_InpaintConditioning": "SDMLX/Inpaint",
    "SDMLX_InpaintDetailer": "SDMLX/Inpaint",
    "SDMLX_HiresFix": "SDMLX/Upscale",
    "SDMLX_TiledUpscale": "SDMLX/Upscale",
    "SDMLX_NumberPicker": "SDMLX/Utilities",
    "SDMLXFluxNativeLoader": "SDMLX/Loaders",
    "SDMLX_CLIPTextEncodeFlux": "SDMLX/Conditioning",
    "SDMLXFluxNativeSampler": "SDMLX/Sampling",
    "SDMLXFluxSeaCacheAdvanced": "SDMLX/Advanced",
    "SDMLXFluxLUAAdapter": "SDMLX/Upscale",
    "SDMLXFluxKontextImageScale": "SDMLX/Image",
    "SDMLXFluxEmptyLatentImage": "SDMLX/Latent",
    "SDMLXFlux2ScaleToMegapixels": "SDMLX/Image",
    "SDMLXFlux2EmptyLatentImage": "SDMLX/Latent",
    "SDMLXFlux2ReferenceLatent": "SDMLX/Conditioning",
    "SDMLXFlux2KleinKSampler": "SDMLX/Sampling",
    "SDMLXFlux2KleinEnhancerAdvanced": "SDMLX/Advanced",
    "SDMLXFlux2KleinEnhancedEditSampler": "SDMLX/Sampling",
    "SDMLXQwenImageEditConditioning": "SDMLX/Conditioning",
    "SDMLXQwenImageEditPlusConditioning": "SDMLX/Conditioning",
    "SDMLXQwenTokenBudget": "SDMLX/Conditioning",
    "SDMLXQwen21Conditioning": "SDMLX/Conditioning",
    "SDMLXQwen21Inpaint": "SDMLX/Inpaint",
    "SDMLXQwenModelSamplingAuraFlow": "SDMLX/Advanced",
    "SDMLXLTX2Sampler": "SDMLX/Sampling",
    "SDMLXRIFEFrameInterpolate": "SDMLX/Video",
}


def _make_unavailable_node(name):
    class UnavailableNode:
        CATEGORY = _NODE_CATEGORIES.get(name, "SDMLX/Utilities")
        RETURN_TYPES = ()
        FUNCTION = "unavailable"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def unavailable(self):
            raise RuntimeError(
                "SDMLX could not load its MLX runtime dependencies. "
                "Install SDMLX on Apple Silicon with the package requirements enabled."
            )

    UnavailableNode.__name__ = name
    return UnavailableNode


# Optional families register independently: an import error in one family hides
# only that family's nodes and must never take the SDXL core nodes down with it.
_FAMILY_MODULES = (
    ("FLUX.1", "flux_nodes"),
    ("FLUX.2", "flux2_nodes"),
    ("Qwen Image", "qwen_nodes"),
    ("Qwen Image 2.1", "qwen21_nodes"),
    ("LTX-2", "ltx2_nodes"),
    ("Video", "video_nodes"),
    ("Krea 2 Reference", "krea2_reference_nodes"),
)
_FAMILY_IMPORT_ERRORS = {}
_OPTIONAL_LAB_MODULES = (
    ("LTX-2.3 Lab", "ltx2_lab_nodes"),
    ("FLUX.2 Lab", "flux2_lab_nodes"),
)


def _family_mappings(module_name, module):
    return module.NODE_CLASS_MAPPINGS, module.NODE_DISPLAY_NAME_MAPPINGS


def _register_families(class_mappings, display_mappings):
    import importlib
    from pathlib import Path

    labs = tuple((label, module) for label, module in _OPTIONAL_LAB_MODULES
                 if Path(__file__).with_name(module + ".py").is_file())
    for label, module_name in (*_FAMILY_MODULES, *labs):
        try:
            module = importlib.import_module(f".{module_name}", __name__)
            family_classes, family_names = _family_mappings(module_name, module)
        except Exception as exc:
            _FAMILY_IMPORT_ERRORS[label] = exc
            print(
                f"SDMLX: {label} nodes disabled, import of {module_name} failed: "
                f"{type(exc).__name__}: {exc}"
            )
            continue
        class_mappings.update(family_classes)
        display_mappings.update(family_names)


try:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, SDMLX_VERSION
except ModuleNotFoundError as exc:
    # The Comfy Registry parser may import custom nodes on a non-macOS host where
    # mlx is unavailable. Keep the node list visible there; real runtime imports
    # still use .nodes on supported Apple Silicon installations.
    if exc.name and exc.name.startswith((
        "mlx",
        "numpy",
        "torch",
        "transformers",
        "PIL",
        "huggingface_hub",
        "safetensors",
        "gguf",
        "platformdirs",
        "piexif",
    )):
        SDMLX_VERSION = "0.3.0"
        NODE_CLASS_MAPPINGS = {
            node_name: _make_unavailable_node(node_name) for node_name in _NODE_DISPLAY_NAMES
        }
        NODE_DISPLAY_NAME_MAPPINGS = dict(_NODE_DISPLAY_NAMES)
    else:
        raise
else:
    NODE_CLASS_MAPPINGS = dict(NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS = dict(NODE_DISPLAY_NAME_MAPPINGS)
    _register_families(NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS)

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "SDMLX_VERSION",
    "WEB_DIRECTORY",
]

# Read-only library for the existing image utility nodes.
from .image_browser import register_routes as _register_image_browser_routes
_register_image_browser_routes()

from .prompt_browser import register_routes as _register_prompt_browser_routes
_register_prompt_browser_routes()

from .png_prompt import register_save_image as _register_save_image
_register_save_image()
