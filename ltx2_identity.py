"""Explicit Best-FaceID author recipes and opt-in experiments, not generic BFS."""
from functools import lru_cache
import hashlib
import math
from pathlib import Path

CONTRACT = "ltx23-best-faceid-author-v1"
PORTRAIT_TWO_STAGE = "portrait two-stage (experimental)"
CONDITIONING_ONLY = "portrait conditioning (experimental)"
PROFILES = (CONDITIONING_ONLY, "character sheet")
DISTILLED_PROFILES = PROFILES
RETIRED_PROFILES = ("portrait", PORTRAIT_TWO_STAGE, "Legacy: Full Resolution", "Legacy: Half → Full")
PROFILE_LABELS = {
    "Portrait (SDMLX Sampler)": CONDITIONING_ONLY,
    "Character Sheet (experimental)": "character sheet",
}
DYNAMIC_NAME = "ltx-2.3-22b-distilled-1.1_lora-dynamic_fro09_avg_rank_111_bf16.safetensors"
DYNAMIC_SHA256 = "31e0c0195fb841bf31af78e8b60858f489e87ddcea4a5239abc80943da65e3ac"
UPSCALER_NAME = "ltx-2.3-spatial-upscaler-x2-1.0.safetensors"
UPSCALER_SHA256 = "93800de87dbc448b5b31f3c5c3a1579ba6335151de061a564f6f026b0fc770ad"
MODEL_REFERENCE = "faceid_model_reference"
PORTRAIT_WEIGHT_SIZE = 2466643384


def active_profile(profile):
    if profile in RETIRED_PROFILES:
        raise ValueError("This Legacy FaceID Portrait profile has been removed. Select Portrait (SDMLX Sampler), "
                         "then choose Full or Half → Full and model standard/distilled custom in the LTX Sampler. "
                         "Dev checkpoints need an explicit compatible Distill LoRA; old recipes are not migrated automatically.")
    profile = PROFILE_LABELS.get(profile, profile)
    if profile not in PROFILES:
        raise ValueError("Unknown Best-FaceID reference profile.")
    return profile


def tass_requirement(metadata):
    """Do not mistake bare A/B tensor syntax for an unconditioned adapter."""
    if not any(k.startswith("tass_") for k in metadata):
        return None
    try:
        valid = (metadata.get("tass_layout") == "overlap"
                 and str(metadata.get("tass_source_phase", "")).lower() == "true"
                 and float(metadata.get("tass_source_id", "nan")) == 2.
                 and float(metadata.get("tass_phase_scale", "nan")) == 1.)
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError("Unsupported TASS recipe; Best-FaceID requires overlap/source_id=2/phase_scale=1.")
    return CONTRACT


def identity(path):
    stat = Path(path).stat()
    return tuple(getattr(stat, "st_" + field) for field in ("dev", "ino", "size", "mtime_ns", "ctime_ns"))


@lru_cache(maxsize=16)
def _digest(path, file_identity):
    with Path(path).open("rb") as handle:
        value = hashlib.file_digest(handle, "sha256").hexdigest()
    if identity(path) != file_identity:
        raise ValueError("Best-FaceID asset changed during validation.")
    return value


def verify_asset(path, expected):
    path = str(Path(path).expanduser().resolve())
    if not Path(path).is_file():
        raise ValueError(f"Missing Best-FaceID reference asset: {path}")
    stat = identity(path)
    if _digest(path, stat) != expected:
        raise ValueError(f"Best-FaceID author profile needs the exact reference asset, SHA256 mismatch: {path}")
    return {"path": path, "identity": stat, "sha256": expected}


def uses_distilled_base(model, profile):
    """Explicit experimental recipes on already-distilled weights, no extra DMD."""
    from .ltx2_contract import supports_distilled_base
    return profile in DISTILLED_PROFILES and supports_distilled_base(model)


def validate_request(model, latent, vae, sampling_mode="model standard"):
    if not all(isinstance(v, dict) for v in (model, latent, vae)):
        raise ValueError("Best-FaceID requires SDMLX model, latent and codec handles.")
    profile = active_profile((latent.get("best_faceid") or {}).get("profile"))
    conditioning_only = profile == CONDITIONING_ONLY
    distilled_recipe = (uses_distilled_base(model, profile)
                        and model.get("best_faceid_profile") == profile)
    from .ltx2_contract import is_workflow_source
    workflow_recipe = conditioning_only and is_workflow_source(model)
    if (model.get("model_family") != "ltx2" or model.get("model_version") == "2.5"
            or (model.get("pipeline_contract") != "dev_cfg" and not distilled_recipe and not workflow_recipe)
            or (not conditioning_only and not distilled_recipe and (model.get("runtime_dmd")
                 or model.get("execution_pipeline_contract", "dev_cfg") != "dev_cfg"))):
        if conditioning_only:
            raise ValueError("Best-FaceID portrait conditioning requires LTX-2.3 Dev+Distill, native Distilled "
                             "or a baked merged_distilled package with matching execution metadata; not LTX-2.5.")
        if profile in DISTILLED_PROFILES:
            raise ValueError("Best-FaceID two-stage profiles require clean LTX-2.3 Dev or native/baked Distilled "
                             "with matching execution metadata; runtime DMD and LTX-2.5 are not supported.")
        raise ValueError("Best-FaceID author profile requires a clean LTX-2.3 Dev package, not Distilled/DMD/2.5.")
    if sampling_mode != "model standard" and not (conditioning_only and sampling_mode == "distilled custom"):
        raise ValueError("Best-FaceID has explicit author sigmas; use model standard, not dev custom.")
    if vae.get("model_family") != "ltx2" or vae.get("model_dir") != model.get("model_dir"):
        raise ValueError("Best-FaceID requires the model's own LTX-2.3 codec.")
    if (latent.get("image") is not None and not conditioning_only) or latent.get("pipeline_contract") == "keyframe_interpolation":
        raise ValueError("Best-FaceID reference is not frame-zero I2V or Keyframe Conditioning.")
    recipe = latent.get("best_faceid")
    if not isinstance(recipe, dict) or recipe.get("contract") != CONTRACT or model.get("best_faceid_contract") != CONTRACT:
        raise ValueError("Connect both model and latent outputs from Best-FaceID Reference (Lab).")
    if recipe.get("profile") not in PROFILES:
        raise ValueError("Unknown Best-FaceID reference profile.")
    from .ltx2_contract import validate_ltx2_frame_count
    validate_ltx2_frame_count(int(latent["frames"]))
    if not math.isfinite(float(latent["frame_rate"])) or float(latent["frame_rate"]) <= 0:
        raise ValueError("Best-FaceID frame rate must be finite and positive.")
    grid = 64
    for key in ("width", "height"):
        if int(latent[key]) < grid or int(latent[key]) % grid:
            raise ValueError(f"Best-FaceID {recipe['profile']} requires {key} divisible by {grid}.")
    return recipe


def _file_choices(kind, preferred):
    import folder_paths
    files = folder_paths.get_filename_list(kind)
    selected = next((f for f in files if Path(f).name == preferred), None)
    return ([selected] + [f for f in files if f != selected]) if selected else (["Choose reference asset"] + files)


@lru_cache(maxsize=128)
def _portrait_candidate(path, stamp):
    # Header-only UI screening, not admission. The exact trained asset is
    # verified at apply time, including renamed copies of that same asset.
    from .ltx2_contract import _read_safetensors_header
    try:
        if Path(path).stat().st_size != PORTRAIT_WEIGHT_SIZE:
            return False
        metadata, tensors = _read_safetensors_header(Path(path))
        return len(tensors) == 2688 and tass_requirement(metadata) == CONTRACT
    except (OSError, ValueError, TypeError):
        return False


def portrait_lora_choices():
    import folder_paths
    choices = []
    for name in folder_paths.get_filename_list("loras"):
        path = folder_paths.get_full_path("loras", name)
        try:
            if path and _portrait_candidate(path, identity(path)):
                choices.append(name)
        except OSError:
            continue
    return choices or ["Install Best_FaceID_v1.0_LoRA.safetensors"]


class SDMLXLTX2FaceID:
    """Model-only identity adapter; the shared sampler owns conditioning."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sdmlx_model": ("sdmlx_model",),
            "reference_image": ("IMAGE", {"tooltip": "Identity portrait, not the optional I2V start frame. Connect a start image to LTX-2 Conditioning.image."}),
            "faceid_lora": (portrait_lora_choices(),),
            "strength": ("FLOAT", {"default": 1., "min": -4., "max": 4., "step": .05}),
            "enabled": ("BOOLEAN", {"default": True}),
        }, "optional": {
            "reference_image_2": ("IMAGE", {"tooltip": "Optional second view of the SAME person. Use a similarly framed portrait. Experimental; no automatic face alignment."}),
        }}
    RETURN_TYPES = ("sdmlx_model", "IMAGE")
    RETURN_NAMES = ("sdmlx_model", "reference_out")
    FUNCTION = "apply"
    CATEGORY = "SDMLX/Conditioning"
    DESCRIPTION = ("Portrait FaceID: loads its LoRA and attaches one identity reference to MODEL. "
                   "Optional reference_image_2 adds a second view of the same person, not another identity. "
                   "reference_out passes the original FIRST input image through unchanged, including when disabled. "
                   "No ArcFace. Do not load FaceID again in a LoRA Loader or Reference node. "
                   "Uses the existing LTX2.3 Dev + Distill shared sampler, native or baked Distilled, "
                   "with optional I2V through LTX-2 Conditioning.image (native/baked FaceID quality depends on the checkpoint). "
                   "Distill LoRA remains separate on Dev; sampler owns steps. Strength0/disabled is passthrough. "
                   "Character Sheet remains a separate experiment in Best-FaceID Reference (Lab).")

    @classmethod
    def IS_CHANGED(cls, faceid_lora, strength=1., enabled=True, **kwargs):
        if not enabled or float(strength) == 0.:
            return "disabled"
        import folder_paths
        try:
            return identity(folder_paths.get_full_path("loras", faceid_lora))
        except (OSError, TypeError):
            return float("nan")

    def apply(self, sdmlx_model, reference_image, faceid_lora, strength=1., enabled=True, reference_image_2=None):
        if not enabled or float(strength) == 0.:
            return (sdmlx_model, reference_image)
        if not math.isfinite(float(strength)) or not -4 <= float(strength) <= 4:
            raise ValueError("FaceID strength must be finite and between -4 and 4.")
        if (not isinstance(sdmlx_model, dict) or sdmlx_model.get("model_family") != "ltx2"
                or sdmlx_model.get("model_version") == "2.5"
                or sdmlx_model.get("pipeline_contract") not in ("dev_cfg", "native_distilled", "merged_distilled", "workflow_selected")):
            raise ValueError("Compact FaceID requires LTX2.3 Dev+Distill or native/baked Distilled.")
        if (sdmlx_model.get(MODEL_REFERENCE) or sdmlx_model.get("best_faceid_contract")
                or sdmlx_model.get("msr_faceid_contract")
                or any(e.get("required_conditioning") == CONTRACT for e in sdmlx_model.get("loras", ()))):
            raise ValueError("FaceID is already attached. Use either compact FaceID or the old LoRA/Reference path, not both.")
        import torch
        if (not isinstance(reference_image, torch.Tensor) or reference_image.ndim != 4
                or reference_image.shape[0] != 1 or reference_image.shape[-1] not in (3, 4)
                or min(reference_image.shape[1:3]) < 1 or not bool(torch.isfinite(reference_image).all())):
            raise ValueError("FaceID needs one finite RGB portrait, not an image batch.")
        if reference_image_2 is not None:
            from .ltx2_identity_math import validate_portrait
            validate_portrait(reference_image_2)
        import folder_paths
        from .ltx2_contract import append_ltx2_lora
        from .ltx2_identity_runtime import FACE_SHA256
        path = folder_paths.get_full_path("loras", faceid_lora)
        if not path:
            raise ValueError("Select the installed Best_FaceID_v1.0_LoRA.safetensors portrait LoRA.")
        asset = verify_asset(path, FACE_SHA256["portrait"])
        model = append_ltx2_lora(sdmlx_model, path, float(strength))
        payload = dict(reference=reference_image.detach().clone(), asset=asset)
        if reference_image_2 is not None:
            payload["reference_2"] = reference_image_2.detach().clone()
        return ({**model, MODEL_REFERENCE: payload}, reference_image)


def bind_model_reference(model, positive, negative, latent, vae):
    """Normalize only the new opt-in transport; old numerical paths stay unchanged."""
    if not isinstance(model, dict) or MODEL_REFERENCE not in model:
        return model, positive, negative, latent
    payload = model[MODEL_REFERENCE]
    from .ltx2_identity_runtime import FACE_SHA256
    asset = payload["asset"]
    if tuple(asset["identity"]) != identity(asset["path"]):
        raise ValueError("FaceID asset changed; re-execute the FaceID node.")
    verify_asset(asset["path"], FACE_SHA256["portrait"])
    if latent.get("best_faceid") or model.get("best_faceid_contract") or model.get("msr_faceid_contract"):
        raise ValueError("Do not combine compact FaceID with another FaceID Reference node.")
    clean = {k: v for k, v in model.items() if k != MODEL_REFERENCE}
    tagged = [e for e in clean.get("loras", ()) if e.get("required_conditioning") == CONTRACT]
    if len(tagged) != 1 or Path(tagged[0]["path"]).resolve() != Path(asset["path"]).resolve():
        raise ValueError("Compact FaceID must own exactly one matching FaceID LoRA; do not load it twice.")
    if latent.get("msr"):
        from .ltx2_msr import CONDITIONING_ONLY as MSR_ONLY, SINGLE_FACEID, HYBRID_CONTRACT, validate
        recipe = latent["msr"]
        if (recipe.get("profile") != MSR_ONLY or recipe.get("faceid_reference") is not None
                or recipe.get("faceid_reference_2") is not None or recipe.get("projector")):
            raise ValueError("Compact FaceID combines only with MSR conditioning (experimental), without a second FaceID/ArcFace reference.")
        clean["msr_faceid_contract"] = HYBRID_CONTRACT
        video = {**latent, "msr": {**recipe, "profile": SINGLE_FACEID, "faceid_reference": payload["reference"]}}
        if payload.get("reference_2") is not None:
            video["msr"]["faceid_reference_2"] = payload["reference_2"]
        validate(clean, video, vae)
        from .ltx2_runtime import _conditioning_text
        text = _conditioning_text(positive)
        return clean, {**positive, "text": text if text.lstrip().startswith("ref_t2v:") else "ref_t2v: " + text.strip()}, negative, video
    # Same recipe/defaults as the old shared Portrait node, no image resampling
    # here: the existing per-stage raw reference encoder owns that operation.
    clean["best_faceid_contract"] = CONTRACT
    clean["best_faceid_profile"] = CONDITIONING_ONLY
    video = {**latent, "width": int(latent.get("requested_width", latent["width"])),
             "height": int(latent.get("requested_height", latent["height"])),
             "best_faceid": dict(contract=CONTRACT, profile=CONDITIONING_ONLY,
                                 refine_seed=42, reference=payload["reference"])}
    if payload.get("reference_2") is not None:
        video["best_faceid"]["reference_2"] = payload["reference_2"]
    validate_request(clean, video, vae)
    return clean, positive, negative, video


class SDMLXLTX2BestFaceIDReferenceLab:
    """Shared Portrait reference conditioning and separate Character Sheet experiment."""
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        return {"required": {
            "sdmlx_model": ("sdmlx_model",), "positive": ("mlx_conditioning",),
            "negative": ("mlx_conditioning",), "latent": ("mlx_latent",),
            "mlx_vae": ("mlx_vae",), "reference_image": ("IMAGE",),
            "profile": ([*PROFILE_LABELS, *PROFILES], {"default": "Portrait (SDMLX Sampler)"}),
            "distillation_lora": (_file_choices("loras", DYNAMIC_NAME),),
            "refine_seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
        }, "optional": {
            "spatial_upscaler": (["None", "not used (portrait)", *_file_choices("latent_upscale_models", UPSCALER_NAME)],),
            "identity_projector": (["None", *folder_paths.get_filename_list("loras")],
                                   {"default": "None", "tooltip": "Optional ArcFace Projector, NOT the FaceID LoRA. None preserves the existing workflow."}),
            "id_strength": ("FLOAT", {"default": 1., "min": 0., "max": 50., "step": .5,
                                     "tooltip": "Scales positive ArcFace tokens only. Zero is not the same as None."}),
            "arcface_mode": (["auto_adjust", "as_is", "disable"], {"default": "auto_adjust"}),
            "reference_image_2": ("IMAGE", {"tooltip": "Optional second portrait of the SAME person. Shared Portrait only; ArcFace still uses the first image."}),
        }}

    RETURN_TYPES = ("sdmlx_model", "mlx_conditioning", "mlx_conditioning", "mlx_latent", "IMAGE")
    RETURN_NAMES = ("sdmlx_model", "positive", "negative", "latent", "ref_preview")
    FUNCTION = "configure"
    CATEGORY = "SDMLX Lab/LTX 2.3"
    DESCRIPTION = ("LTX2.3 Portrait reference conditioning: choose Full/Half → Full and standard/custom in LTX Sampler. "
                   "Optional reference_image_2 adds a second view of the same person; no automatic alignment, ArcFace uses image 1. "
                   "Load FaceID with LoRA Loader; use Dev+Distill or native/baked Distilled, without adding DMD twice. "
                   "Optional start image and ArcFace Projector (installed buffalo_l) are supported in the shared Portrait path. "
                   "Character Sheet remains a separate experiment: Euler8 + upscaler1.0 + CFG++3, no start image or ArcFace. "
                   "Only Sheet uses this node's Dynamic LoRA/refine_seed/spatial_upscaler controls; clean Dev adds Dynamic0.6, "
                   "native/baked Distilled does not. Sheet requires model standard and owns its resolution recipe. "
                   "Output dimensions must be divisible by64. Fixed Legacy Portrait recipes have been removed.")

    @classmethod
    def VALIDATE_INPUTS(cls, profile):
        # Explain retirement during Comfy validation, not only at execution.
        try:
            active_profile(profile)
        except ValueError as exc:
            return str(exc)
        return True

    @classmethod
    def IS_CHANGED(cls, profile, distillation_lora, spatial_upscaler=None,
                   identity_projector="None", id_strength=1., arcface_mode="auto_adjust", **kwargs):
        import folder_paths
        profile = active_profile(profile)
        projector = None
        if identity_projector not in (None, "", "None") and arcface_mode != "disable":
            from .ltx2_identity_projector import describe
            try:
                projector = describe(identity_projector, id_strength, arcface_mode, profile)
            except (OSError, ValueError, RuntimeError):
                return float("nan")
        if profile == CONDITIONING_ONLY:
            return (CONDITIONING_ONLY, projector) if projector else CONDITIONING_ONLY
        selections = [("loras", distillation_lora)]
        if profile != "portrait":
            selections.append(("latent_upscale_models", spatial_upscaler or ""))
        result = []
        for kind, name in selections:
            path = folder_paths.get_full_path(kind, name)
            try:
                result.append((path, identity(path)))
            except (OSError, TypeError):
                return float("nan")
        return (*result, projector) if projector else tuple(result)

    def configure(self, sdmlx_model, positive, negative, latent, mlx_vae, reference_image,
                  profile, distillation_lora, refine_seed, spatial_upscaler=None,
                  identity_projector="None", id_strength=1., arcface_mode="auto_adjust", reference_image_2=None):
        import folder_paths
        profile = active_profile(profile)
        from .ltx2_runtime import require_ltx2_handle
        from .ltx2_identity_math import prepare_reference
        for label, value in (("positive", positive), ("negative", negative), ("latent", latent)):
            require_ltx2_handle(value, label)
        if profile not in PROFILES:
            raise ValueError("Unknown Best-FaceID profile.")
        # Keep the ordinary graph handles immutable; encode later in the sampler.
        model = {**sdmlx_model, "best_faceid_contract": CONTRACT, "best_faceid_profile": profile}
        recipe = {"contract": CONTRACT, "profile": profile, "refine_seed": int(refine_seed)}
        if reference_image_2 is not None:
            if profile != CONDITIONING_ONLY:
                raise ValueError("Second FaceID portrait is supported only by shared Portrait, not Character Sheet.")
            from .ltx2_identity_math import validate_portrait
            validate_portrait(reference_image_2)
            recipe["reference_2"] = reference_image_2.detach().clone()
        if not 0 <= recipe["refine_seed"] <= 0xFFFFFFFFFFFFFFFF:
            raise ValueError("Best-FaceID refine seed is out of range.")
        video = {**latent, "best_faceid": recipe}
        if profile == CONDITIONING_ONLY:
            video["width"] = int(latent.get("requested_width", latent["width"]))
            video["height"] = int(latent.get("requested_height", latent["height"]))
        validate_request(model, video, mlx_vae)
        from .ltx2_identity_projector import describe
        projector = describe(identity_projector, id_strength, arcface_mode, profile)
        if projector:
            recipe["projector"] = projector
            recipe["arcface_reference"] = reference_image.detach().clone()
        if profile == CONDITIONING_ONLY:
            preview = prepare_reference(reference_image, video["width"], video["height"], "portrait")
            recipe["reference"] = reference_image.detach().clone()
            return model, {**positive}, {**negative}, video, preview
        if not uses_distilled_base(model, profile):
            path = folder_paths.get_full_path("loras", distillation_lora)
            if not path:
                raise ValueError(f"Download/select {DYNAMIC_NAME} in models/loras.")
            recipe["dynamic"] = verify_asset(path, DYNAMIC_SHA256)
        if profile != "portrait":
            path = folder_paths.get_full_path("latent_upscale_models", spatial_upscaler or "")
            if not path:
                raise ValueError(f"Download/select {UPSCALER_NAME} in models/latent_upscale_models.")
            recipe["upscaler"] = verify_asset(path, UPSCALER_SHA256)
        preview = prepare_reference(reference_image, video["width"], video["height"],
                                    "portrait" if profile == PORTRAIT_TWO_STAGE else profile)
        # Each experimental stage resizes directly from the original, not
        # through the full-resolution preview (which would double-resample).
        recipe["reference"] = (reference_image if profile == PORTRAIT_TWO_STAGE else preview).detach().clone()
        return model, {**positive}, {**negative}, video, preview


class SDMLXLTX2FaceIDConditioning:
    """Public Portrait-only facade; identical shared FaceID numerical recipe."""
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        return {"required": {
            "sdmlx_model": ("sdmlx_model",),
            "positive": ("mlx_conditioning",),
            "negative": ("mlx_conditioning",),
            "latent": ("mlx_latent",),
            "mlx_vae": ("mlx_vae",),
            "reference_image": ("IMAGE", {"tooltip": "Identity portrait. An optional, independent I2V start image belongs to LTX-2 Conditioning.image."}),
        }, "optional": {
            "reference_image_2": ("IMAGE", {"tooltip": "Optional second view of the SAME person. Not a second identity or start frame. Experimental, no automatic alignment."}),
            "identity_projector": (["None", *folder_paths.get_filename_list("loras")],
                {"default": "None", "tooltip": "Optional ArcFace Projector, not the FaceID LoRA. Uses the first portrait; None keeps ordinary FaceID."}),
            "id_strength": ("FLOAT", {"default": 1., "min": 0., "max": 50., "step": .5}),
            "arcface_mode": (["auto_adjust", "as_is", "disable"], {"default": "auto_adjust"}),
        }}

    RETURN_TYPES = SDMLXLTX2BestFaceIDReferenceLab.RETURN_TYPES
    RETURN_NAMES = SDMLXLTX2BestFaceIDReferenceLab.RETURN_NAMES
    FUNCTION = "configure"
    CATEGORY = "SDMLX/Conditioning"
    DESCRIPTION = ("LTX2.3 Portrait FaceID conditioning, with optional I2V and ArcFace. "
        "Load Best_FaceID_v1.0_LoRA with the SDMLX LoRA Loader; Dev also needs an explicit compatible Distill LoRA. "
        "Native/baked Distilled needs no additional DMD. Sampler owns resolution, steps and curves. "
        "Optional start image comes through LTX-2 Conditioning.image; identity reference stays separate. "
        "Use either this node or the compact LTX FaceID model node, not both. "
        "No MSR, Character Sheet, NAG or author-profile selector.")

    @classmethod
    def IS_CHANGED(cls, identity_projector="None", id_strength=1., arcface_mode="auto_adjust", **kwargs):
        return SDMLXLTX2BestFaceIDReferenceLab.IS_CHANGED(
            CONDITIONING_ONLY, "unused", identity_projector=identity_projector,
            id_strength=id_strength, arcface_mode=arcface_mode)

    def configure(self, sdmlx_model, positive, negative, latent, mlx_vae, reference_image,
                  reference_image_2=None, identity_projector="None", id_strength=1., arcface_mode="auto_adjust"):
        from .ltx2_contract import MSR_CONTRACT
        if (latent.get("msr") or sdmlx_model.get("msr_contract") or sdmlx_model.get("msr_faceid_contract")
                or any(entry.get("required_conditioning") == MSR_CONTRACT for entry in sdmlx_model.get("loras", ()))):
            raise ValueError("LTX FaceID Conditioning is Portrait-only. MSR combinations belong to the separate Lab.")
        if MODEL_REFERENCE in sdmlx_model:
            raise ValueError("Use either LTX FaceID Conditioning with a LoRA Loader, or the compact LTX FaceID node, not both.")
        return SDMLXLTX2BestFaceIDReferenceLab().configure(
            sdmlx_model, positive, negative, latent, mlx_vae, reference_image,
            CONDITIONING_ONLY, "unused", 42, identity_projector=identity_projector,
            id_strength=id_strength, arcface_mode=arcface_mode, reference_image_2=reference_image_2)
