from __future__ import annotations

from .ltx2_contract import (KEYFRAME_PIPELINE_CONTRACT, build_ltx2_keyframe_conditioning,
    MSR_CONTRACT, MSR_CONDITIONING_PROFILE as MSR_CONDITIONING,
    MSR_FACEID_PROFILE as SINGLE_FACEID, require_msr_lab)
from .ltx2_runtime import (
    LTX2_DEV_DEFAULT_CFG_SCALE,
    LTX2_DEV_DEFAULT_STEPS,
    LTX2_DEV_DEFAULT_STG_SCALE,
    LTX2_SAMPLING_MODE_DEV_CUSTOM,
    LTX2_SAMPLING_MODE_DISTILLED_CUSTOM,
    LTX2_SAMPLING_MODE_DISTILLED_COMFY,
    LTX2_SAMPLING_MODE_STANDARD,
    require_ltx2_handle,
    resolve_ltx2_keyframe_sampler_request,
    resolve_ltx2_sampler_request,
    run_dev_pipeline,
    run_distilled_pipeline,
    run_keyframe_pipeline,
    run_rife_interpolation,
    select_workflow_execution,
)


class SDMLXLTX2KeyframeConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "positive": ("mlx_conditioning",),
            "start_image": ("IMAGE",),
            "end_image": ("IMAGE",),
            "width": ("INT", {"default": 704, "min": 64, "max": 4096, "step": 32}),
            "height": ("INT", {"default": 448, "min": 64, "max": 4096, "step": 32}),
            "frames": ("INT", {"default": 49, "min": 9, "max": 1025, "step": 8}),
            "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 1.0}),
            "start_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            "end_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
        }
        default_indices = (8, 16, 24, 32, 40, 41)
        for slot, frame_index in enumerate(default_indices, start=1):
            required[f"frame_index_{slot}"] = (
                "INT",
                {"default": frame_index, "min": 1, "max": 1023, "step": 1},
            )
            required[f"strength_{slot}"] = (
                "FLOAT",
                {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05},
            )
        optional = {"negative": ("mlx_conditioning",)}
        optional.update({f"image_{slot}": ("IMAGE",) for slot in range(1, 7)})
        return {"required": required, "optional": optional}

    RETURN_TYPES = ("mlx_conditioning", "mlx_conditioning", "mlx_latent")
    RETURN_NAMES = ("positive", "negative", "latent")
    FUNCTION = "configure"
    CATEGORY = "SDMLX/Conditioning"

    def configure(
        self,
        positive,
        start_image,
        end_image,
        width: int,
        height: int,
        frames: int,
        frame_rate: float,
        start_strength: float,
        end_strength: float,
        frame_index_1: int,
        strength_1: float,
        frame_index_2: int,
        strength_2: float,
        frame_index_3: int,
        strength_3: float,
        frame_index_4: int,
        strength_4: float,
        frame_index_5: int,
        strength_5: float,
        frame_index_6: int,
        strength_6: float,
        negative=None,
        image_1=None,
        image_2=None,
        image_3=None,
        image_4=None,
        image_5=None,
        image_6=None,
    ):
        images = (image_1, image_2, image_3, image_4, image_5, image_6)
        indices = (
            frame_index_1,
            frame_index_2,
            frame_index_3,
            frame_index_4,
            frame_index_5,
            frame_index_6,
        )
        strengths = (strength_1, strength_2, strength_3, strength_4, strength_5, strength_6)
        slots = [
            {
                "slot": slot,
                "image": image,
                "frame_index": indices[slot - 1],
                "strength": strengths[slot - 1],
            }
            for slot, image in enumerate(images, start=1)
            if image is not None
        ]
        return build_ltx2_keyframe_conditioning(
            positive,
            negative,
            width=width,
            height=height,
            frames=frames,
            frame_rate=frame_rate,
            start_image=start_image,
            end_image=end_image,
            start_strength=start_strength,
            end_strength=end_strength,
            keyframe_slots=slots,
        )


class SDMLXLTX2Sampler:
    DESCRIPTION = ("distilled: LTX2.3 Comfy 8+3 Euler/CFG1, Half → Full by default. dev: pure Dev 30 steps/CFG3/STG1 with its token-dependent curve. custom distilled: free stage controls at CFG1. custom dev: free steps/CFG/STG for pure Dev. Dev plus a Distill adapter uses distilled/custom distilled. "
                   "Optional Comfy sigmas/refine_sigmas override their stage curve and step count. Unconnected stages keep the selected defaults; custom distilled permits refinement off. Dev has no refine_sigmas stage. Resolution is under Advanced and inactive on Dev. "
                   "Saved legacy modes preserve their original computation until a new mode is selected. Fixed Sheet/MSR-author/Keyframe/2.5 recipes retain their own schedules under distilled. "
                   "Model and conditioning select the pipeline, independently of resolution. model standard keeps model defaults (LTX2.3 Distilled 8+3); dev custom controls plain Dev only. "
                   "distilled comfy uses the supplied Comfy I2V workflow's fixed 8+3 Euler/CFG1 sigmas and CRF18 image preparation. Image strength controls stage1; stage2 uses 1. Half → Full matches its geometry; Full is an SDMLX variant. Loader strengths and SDMLX noise seeds remain unchanged. "
                   "distilled custom controls shared LTX2.3 Distilled or Dev+compatible Distill LoRA: stage1 1-100, stage2 0-100, Euler/CFG++. Stage2=0 means no refinement or re-noising. "
                   "Full/Half → Full affects only shared Distilled geometry; Half still upscales if refinement is off. Fixed Character Sheet/MSR author/Keyframe/LTX2.5 pipelines keep their own recipes. "
                   "Portrait FaceID without a start image supplies identity only. Adding a start image is the SDMLX FaceID+I2V extension, supported with Euler and masked CFG++; it is not the original author workflow. "
                   "Full + distilled custom + 8/0 + CFG++ can express the old portrait sampling recipe with its author Dev/Dynamic0.6/FaceID1 weights, not seed-identical author output. "
                   "Distill strengths -1 use the Loader. CFG++ uses CFG1 and negative conditioning; Euler ignores negatives except MSR NAG. Custom step counts interpolate the distilled curve.")
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sdmlx_model": ("sdmlx_model",),
                "positive": ("mlx_conditioning",),
                "negative": ("mlx_conditioning",),
                "latent_image": ("mlx_latent",),
                "mlx_vae": ("mlx_vae",),
                "seed": (
                    "INT",
                    {
                        "default": 42,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": True,
                    },
                ),
                "sampling_mode": (
                    ["distilled", "dev", "custom distilled", "custom dev", "custom", LTX2_SAMPLING_MODE_STANDARD, LTX2_SAMPLING_MODE_DEV_CUSTOM, LTX2_SAMPLING_MODE_DISTILLED_CUSTOM, LTX2_SAMPLING_MODE_DISTILLED_COMFY, "standard"],
                    {"default": "distilled"},
                ),
                "steps": (
                    "INT",
                    {"default": LTX2_DEV_DEFAULT_STEPS, "min": 1, "max": 100, "step": 1, "advanced": True},
                ),
                "cfg_scale": (
                    "FLOAT",
                    {"default": LTX2_DEV_DEFAULT_CFG_SCALE, "min": 0.0, "max": 20.0, "step": 0.1, "advanced": True},
                ),
                "stg_scale": (
                    "FLOAT",
                    {"default": LTX2_DEV_DEFAULT_STG_SCALE, "min": 0.0, "max": 10.0, "step": 0.1, "advanced": True},
                ),
            },
            "optional": {
                "stage1_steps": ("INT", {"default": 8, "min": 1, "max": 100, "advanced": True}),
                "stage2_steps": ("INT", {"default": 3, "min": 0, "max": 100, "advanced": True, "tooltip": "Custom only: 0 disables refinement and re-noising. Half → Full still spatially upscales. Standard always uses 3."}),
                "stage1_sampler": (["euler", "euler_ancestral_cfg_pp"], {"default": "euler", "advanced": True}),
                "stage2_sampler": (["euler", "euler_ancestral_cfg_pp"], {"default": "euler", "advanced": True}),
                "sigma_schedule": (["distilled curve", "linear"], {"default": "distilled curve", "advanced": True}),
                "stage1_distill_strength": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 10.0, "step": 0.05, "tooltip": "-1 uses LoRA Loader strength; otherwise override attached Distill LoRA for stage 1.", "advanced": True}),
                "stage2_distill_strength": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 10.0, "step": 0.05, "tooltip": "-1 uses LoRA Loader strength. Different stage strengths require additional weight fusion.", "advanced": True}),
                "resolution_mode": (["Half → Full", "Full", "legacy"], {"default": "Half → Full", "advanced": True, "tooltip": "Shared LTX2.3 Distilled sampling only: Full works at output resolution; Half → Full upscales x2. Does not select a model/sampling mode. Dev, Keyframes, Character Sheet and other fixed pipelines retain their own geometry. legacy is retained only for saved workflows."}),
                "sigmas": ("SIGMAS", {"tooltip": "Optional complete stage1 curve, starting at1 and ending at0. Its intervals determine the step count; otherwise use the preset/steps."}),
                "refine_sigmas": ("SIGMAS", {"tooltip": "Optional complete stage2 curve ending at0. Its intervals determine the refine steps; otherwise use the preset/steps. Custom only: [0] disables refinement. No second stage in pure Dev."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "mlx_latent")
    RETURN_NAMES = ("frames", "audio", "latent")
    FUNCTION = "sample"
    CATEGORY = "SDMLX/Sampling"

    def sample(
        self,
        sdmlx_model,
        positive,
        negative,
        latent_image,
        mlx_vae,
        seed: int,
        sampling_mode: str,
        steps: int,
        cfg_scale: float,
        stg_scale: float,
        stage1_steps=8,
        stage2_steps=3,
        stage1_sampler="euler",
        stage2_sampler="euler",
        sigma_schedule="distilled curve",
        stage1_distill_strength=-1.,
        stage2_distill_strength=-1.,
        resolution_mode="legacy",
        sigmas=None,
        refine_sigmas=None,
    ):
        from .ltx2_sampling import external_sigmas
        user_mode = sampling_mode
        if ((isinstance(latent_image, dict) and latent_image.get("msr"))
                or sdmlx_model.get("msr_contract") or sdmlx_model.get("msr_faceid_contract")
                or any(entry.get("required_conditioning") == MSR_CONTRACT for entry in sdmlx_model.get("loras", ()))):
            require_msr_lab()
        sigmas = external_sigmas(sigmas)
        refine_sigmas = external_sigmas(refine_sigmas, "refine_sigmas", refinement=True,
                                       allow_disabled=user_mode in ("custom", "custom distilled", LTX2_SAMPLING_MODE_DISTILLED_CUSTOM))
        from .ltx2_identity import bind_model_reference
        sdmlx_model, positive, negative, latent_image = bind_model_reference(
            sdmlx_model, positive, negative, latent_image, mlx_vae)
        from .ltx2_distill_control import stage_model
        from .ltx2_identity import CONDITIONING_ONLY
        if resolution_mode not in ("legacy", "Full", "Half → Full"):
            raise ValueError("Unknown LTX resolution mode.")
        # Model/conditioning responsibilities select execution BEFORE geometry.
        # Old short names are API aliases, not a different model family.
        short_mode = sampling_mode in ("standard", "custom", "custom distilled")
        sampling_mode = {"standard": LTX2_SAMPLING_MODE_STANDARD,
                         "custom": LTX2_SAMPLING_MODE_DISTILLED_CUSTOM,
                         "custom distilled": LTX2_SAMPLING_MODE_DISTILLED_CUSTOM,
                         "custom dev": LTX2_SAMPLING_MODE_DEV_CUSTOM}.get(sampling_mode, sampling_mode)
        if user_mode == "distilled":
            sampling_mode = LTX2_SAMPLING_MODE_DISTILLED_COMFY
        pure_dev = (sdmlx_model.get("pipeline_contract") == "dev_cfg"
                    and sdmlx_model.get("execution_pipeline_contract", "dev_cfg") == "dev_cfg"
                    and sdmlx_model.get("runtime_dmd") is None)
        if user_mode == "dev":
            sampling_mode = LTX2_SAMPLING_MODE_DEV_CUSTOM
            steps, cfg_scale, stg_scale = LTX2_DEV_DEFAULT_STEPS, LTX2_DEV_DEFAULT_CFG_SCALE, LTX2_DEV_DEFAULT_STG_SCALE
        elif user_mode == "custom" and pure_dev:
            sampling_mode = LTX2_SAMPLING_MODE_DEV_CUSTOM
        recipe = latent_image.get("best_faceid")
        msr_recipe = latent_image.get("msr")
        fixed_pipeline = (sdmlx_model.get("model_version") == "2.5"
                          or latent_image.get("pipeline_contract") == KEYFRAME_PIPELINE_CONTRACT
                          or (recipe and recipe.get("profile") != CONDITIONING_ONLY)
                          or (not recipe and sdmlx_model.get("best_faceid_contract"))
                          or (msr_recipe and msr_recipe.get("profile") not in (MSR_CONDITIONING, SINGLE_FACEID)))
        if fixed_pipeline:
            if sigmas is not None or refine_sigmas is not None:
                raise ValueError("This fixed author/Keyframe/LTX2.5 recipe does not accept external sigma curves.")
            if user_mode == "distilled":
                sampling_mode = LTX2_SAMPLING_MODE_STANDARD
            elif user_mode in ("dev", "custom", "custom distilled", "custom dev"):
                raise ValueError("This fixed recipe uses distilled with its own model standard schedule, not dev/custom modes.")
        if fixed_pipeline and sampling_mode == LTX2_SAMPLING_MODE_DISTILLED_COMFY:
            raise ValueError("distilled comfy is a shared LTX-2.3 preset, not a Character Sheet/MSR author/Keyframe/LTX-2.5 recipe.")
        if not fixed_pipeline:
            sdmlx_model = select_workflow_execution(sdmlx_model, user_mode)
            if sdmlx_model.get("execution_pipeline_contract") == "workflow_dev" and latent_image.get("best_faceid"):
                raise ValueError("Shared FaceID conditioning requires distilled execution, not the Dev one-stage recipe.")
        shared_request = None if fixed_pipeline else resolve_ltx2_sampler_request(
            sdmlx_model, sampling_mode, steps, cfg_scale, stg_scale)
        if shared_request and shared_request["route"] == "dev" and refine_sigmas is not None:
            raise ValueError("Pure Dev has one stage and cannot use refine_sigmas.")
        unified = (shared_request is not None and shared_request["route"] == "distilled"
                   and (short_mode or resolution_mode != "legacy" or sampling_mode == LTX2_SAMPLING_MODE_DISTILLED_COMFY
                        or sigmas is not None or refine_sigmas is not None))
        if unified:
            from .ltx2_identity import CONDITIONING_ONLY, active_profile
            from .ltx2_sampling import sampling_plan
            msr = bool(latent_image.get("msr") or sdmlx_model.get("msr_contract") or
                       any(e.get("required_conditioning") == MSR_CONTRACT for e in sdmlx_model.get("loras", ())))
            if msr and (latent_image.get("msr") or {}).get("profile") not in (MSR_CONDITIONING, SINGLE_FACEID):
                raise ValueError("MSR conditioning requires BOTH Reference outputs. The MSR author recipe is selected by its Reference profile with model standard.")
            recipe = latent_image.get("best_faceid")
            if recipe:
                active_profile(recipe.get("profile"))
            mode = sampling_mode
            if msr:
                from .ltx2_msr import validate as validate_msr
                validate_msr(sdmlx_model, latent_image, mlx_vae, mode)
            resolution = "Half → Full" if resolution_mode == "legacy" else resolution_mode
            sdmlx_model = stage_model(sdmlx_model, mode, stage1_distill_strength,
                                     -1. if mode == LTX2_SAMPLING_MODE_DISTILLED_CUSTOM and
                                     (len(refine_sigmas)-1 if refine_sigmas is not None else stage2_steps) == 0 else stage2_distill_strength)
            plan = sampling_plan("custom" if user_mode in ("custom", "custom distilled") else mode,
                                 stage1_steps, stage2_steps, stage1_sampler, stage2_sampler, sigma_schedule,
                                 resolution_mode=resolution, sigmas=sigmas, refine_sigmas=refine_sigmas)
            from .ltx25_lab import _WORKER
            _WORKER.stop()
            return run_distilled_pipeline(sdmlx_model, positive, latent_image, mlx_vae, seed,
                                          negative=negative, sampling=plan)
        sdmlx_model = stage_model(sdmlx_model, sampling_mode, stage1_distill_strength,
                                 -1. if sampling_mode == LTX2_SAMPLING_MODE_DISTILLED_CUSTOM and stage2_steps == 0 else stage2_distill_strength)
        msr_weight = any(e.get("required_conditioning") == MSR_CONTRACT for e in sdmlx_model.get("loras", ()))
        if latent_image.get("msr") or sdmlx_model.get("msr_contract") or msr_weight:
            from .ltx2_msr import validate as validate_msr
            from .ltx25_lab import _WORKER
            from .ltx2_msr_runtime import run_msr_pipeline
            _WORKER.stop()
            if (latent_image.get("msr") or {}).get("profile") in (MSR_CONDITIONING, SINGLE_FACEID):
                from .ltx2_sampling import sampling_plan
                validate_msr(sdmlx_model, latent_image, mlx_vae, sampling_mode)
                plan = sampling_plan(sampling_mode, stage1_steps, stage2_steps,
                                     stage1_sampler, stage2_sampler, sigma_schedule)
                return run_distilled_pipeline(sdmlx_model, positive, latent_image, mlx_vae, seed,
                                              negative=negative, sampling=plan)
            return run_msr_pipeline(sdmlx_model, positive, negative, latent_image, mlx_vae, seed, sampling_mode)
        from .ltx2_identity import CONDITIONING_ONLY
        from .ltx2_sampling import sampling_plan
        recipe = latent_image.get("best_faceid") if isinstance(latent_image, dict) else None
        conditioning_only = bool(recipe and recipe.get("profile") == CONDITIONING_ONLY)
        plan = None
        if sampling_mode == LTX2_SAMPLING_MODE_DISTILLED_CUSTOM or conditioning_only:
            plan = sampling_plan(sampling_mode, stage1_steps, stage2_steps,
                                 stage1_sampler, stage2_sampler, sigma_schedule)
        if conditioning_only:
            from .ltx25_lab import _WORKER
            _WORKER.stop()
            resolve_ltx2_sampler_request(sdmlx_model, sampling_mode, steps, cfg_scale, stg_scale)
            return run_distilled_pipeline(sdmlx_model, positive, latent_image, mlx_vae, seed,
                                          negative=negative, sampling=plan)
        if (isinstance(latent_image, dict) and latent_image.get("best_faceid")) or (
            isinstance(sdmlx_model, dict) and sdmlx_model.get("best_faceid_contract")
        ):
            from .ltx2_identity_runtime import run_identity_pipeline
            from .ltx25_lab import _WORKER
            _WORKER.stop()
            return run_identity_pipeline(sdmlx_model, positive, negative, latent_image, mlx_vae,
                                         seed, sampling_mode)
        from .ltx2_identity_session import release as release_identity
        release_identity()
        if isinstance(sdmlx_model, dict) and sdmlx_model.get("model_version") == "2.5":
            if sampling_mode == LTX2_SAMPLING_MODE_DISTILLED_CUSTOM:
                raise ValueError("distilled custom is currently an LTX2.3 option, not LTX2.5.")
            from .ltx25_lab import run_pipeline
            return run_pipeline(sdmlx_model, positive, negative, latent_image, mlx_vae, seed, sampling_mode)
        # A 2.3 workflow must never compete with the optional resident 2.5 Lab.
        from .ltx25_lab import _WORKER
        _WORKER.stop()
        require_ltx2_handle(negative, "negative")
        latent_image = require_ltx2_handle(latent_image, "latent_image")
        if latent_image.get("pipeline_contract") == KEYFRAME_PIPELINE_CONTRACT:
            resolve_ltx2_keyframe_sampler_request(sdmlx_model, sampling_mode)
            return run_keyframe_pipeline(
                sdmlx_model,
                positive,
                negative,
                latent_image,
                mlx_vae,
                seed,
            )
        request = resolve_ltx2_sampler_request(
            sdmlx_model,
            sampling_mode,
            steps,
            cfg_scale,
            stg_scale,
        )
        if request["route"] == "distilled":
            if plan is not None:
                return run_distilled_pipeline(sdmlx_model, positive, latent_image, mlx_vae, seed,
                                              negative=negative, sampling=plan)
            return run_distilled_pipeline(
                sdmlx_model,
                positive,
                latent_image,
                mlx_vae,
                seed,
            )
        return run_dev_pipeline(
            sdmlx_model,
            positive,
            negative,
            latent_image,
            mlx_vae,
            seed,
            request["steps"],
            request["cfg_scale"],
            request["stg_scale"],
            **({"sigmas": sigmas} if sigmas is not None else {}),
        )


class SDMLXRIFEFrameInterpolate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "multiplier": ("INT", {"default": 2, "min": 2, "max": 16}),
                "scale": ([0.25, 0.5, 1.0, 2.0, 4.0], {"default": 1.0}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "interpolate"
    CATEGORY = "SDMLX/Video"

    def interpolate(self, images, multiplier: int, scale: float):
        return (run_rife_interpolation(images, multiplier, scale),)


from .ltx2_identity import SDMLXLTX2FaceID, SDMLXLTX2FaceIDConditioning

NODE_CLASS_MAPPINGS = {
    "SDMLXLTX2KeyframeConditioning": SDMLXLTX2KeyframeConditioning,
    "SDMLXLTX2Sampler": SDMLXLTX2Sampler,
    "SDMLXRIFEFrameInterpolate": SDMLXRIFEFrameInterpolate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SDMLXLTX2KeyframeConditioning": "🍏 SDMLX LTX-2 Keyframe Conditioning",
    "SDMLXLTX2Sampler": "🍏 SDMLX KSampler (LTX-2)",
    "SDMLXRIFEFrameInterpolate": "🍏 SDMLX RIFE Frame Interpolate (MLX)",
}
