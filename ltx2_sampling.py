"""Opt-in sampling controls for the EXISTING LTX23 DistilledPipeline.

No second pipeline: native latent construction, stage transitions, upscaler,
Euler loop and codec remain authoritative. Historical FaceID recipes stay
separate presets. Free sigma interpolation is explicitly experimental.
"""
from functools import partial
from contextlib import nullcontext
import math
import logging
from time import perf_counter

CUSTOM = "distilled custom"
COMFY = "distilled comfy"
METHODS = ("euler", "euler_ancestral_cfg_pp")
CURVES = ("distilled curve", "linear")
STAGE1 = (1., .99375, .9875, .98125, .975, .909375, .725, .421875, 0.)
STAGE2 = (.909375, .725, .421875, 0.)
COMFY_STAGE2 = (.85, .7250, .4219, 0.)


def external_sigmas(value, name="sigmas", *, refinement=False, allow_disabled=False):
    """Read Comfy SIGMAS without mutating, rounding, resampling or truncating."""
    if value is None:
        return None
    if hasattr(value, "detach"):
        if value.ndim != 1 or not value.is_floating_point():
            raise ValueError(f"{name} must be a one-dimensional floating-point SIGMAS tensor.")
        value = value.detach().cpu().tolist()
    if not isinstance(value, (list, tuple)) or any(isinstance(x, bool) for x in value):
        raise ValueError(f"{name} must contain a one-dimensional sigma curve.")
    try:
        result = [float(x) for x in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite scalar sigma values.") from exc
    if refinement and allow_disabled and result == [0.]:
        return result
    if not 2 <= len(result) <= 101 or not all(math.isfinite(x) for x in result):
        raise ValueError(f"{name} needs 1-100 intervals with finite sigma values.")
    if result[-1] != 0. or not all(0 <= b < a <= 1 for a, b in zip(result, result[1:])):
        raise ValueError(f"{name} must strictly descend within [0,1] and end at zero.")
    if not refinement and result[0] != 1.:
        raise ValueError(f"{name} must start at 1 for fresh LTX generation.")
    return result


def sigma_curve(anchors, steps, curve="distilled curve"):
    if isinstance(steps, bool) or int(steps) != steps or not 1 <= int(steps) <= 100:
        raise ValueError("Stage steps must be an integer between 1 and 100.")
    steps = int(steps)
    if curve not in CURVES:
        raise ValueError("Unknown Distilled sigma curve.")
    if curve == "linear":
        result = [anchors[0] * (1 - i / steps) for i in range(steps + 1)]
    elif steps == len(anchors) - 1:
        result = list(anchors)
    else:
        result = []
        for i in range(steps):
            position = i * (len(anchors) - 1) / steps
            left = int(position)
            fraction = position - left
            result.append(anchors[left] * (1 - fraction) + anchors[left + 1] * fraction)
        result.append(0.)
    if result[-1] != 0 or not all(math.isfinite(x) for x in result):
        raise ValueError("A complete finite sigma curve ending at zero is required.")
    if not all(0 <= b < a <= 1 for a, b in zip(result, result[1:])):
        raise ValueError("Sigma curve must descend strictly from at most one to zero.")
    return result


def sampling_plan(mode, stage1_steps=8, stage2_steps=3, stage1_sampler="euler",
                  stage2_sampler="euler", sigma_schedule="distilled curve", *, resolution_mode=None,
                  sigmas=None, refine_sigmas=None):
    comfy = mode in (COMFY, "distilled", "custom")
    if mode in ("model standard", COMFY, "distilled"):
        stage1_steps, stage2_steps = 8, 3
        stage1_sampler = stage2_sampler = "euler"
        sigma_schedule = "distilled curve"
    elif mode not in (CUSTOM, "custom"):
        raise ValueError("Distilled controls require model standard, distilled custom or distilled comfy.")
    if mode == "custom":
        sigma_schedule = "distilled curve"
    supplied = external_sigmas(sigmas)
    refine = external_sigmas(refine_sigmas, "refine_sigmas", refinement=True,
                             allow_disabled=mode in (CUSTOM, "custom"))
    if supplied is not None:
        stage1_steps = len(supplied) - 1
    if refine is not None:
        stage2_steps = len(refine) - 1
    if stage1_sampler not in METHODS or stage2_sampler not in METHODS:
        raise ValueError("Distilled supports Euler or Euler ancestral CFG++ at CFG1.")
    if resolution_mode not in (None, "Full", "Half → Full"):
        raise ValueError("Unknown LTX resolution mode.")
    if isinstance(stage2_steps, bool) or int(stage2_steps) != stage2_steps or not 0 <= int(stage2_steps) <= 100:
        raise ValueError("Stage 2 steps must be an integer between 0 and 100 (0 disables refinement).")
    if sigma_schedule == "linear":
        logging.warning("[SDMLX LTX] Preserving a saved legacy linear sigma schedule. New workflows use the distilled curve; the curve selector has been retired.")
    if stage2_steps == 0:
        # Inactive choices must not require negative encoding or MSR CFG++.
        stage2_sampler = "euler"
    plan = dict(stage1_sigmas=supplied if supplied is not None else sigma_curve(STAGE1, stage1_steps, sigma_schedule),
                stage2_sigmas=refine if refine is not None else [0.] if stage2_steps == 0 else sigma_curve(COMFY_STAGE2 if comfy else STAGE2, stage2_steps, sigma_schedule),
                methods=(stage1_sampler, stage2_sampler), curve=sigma_schedule)
    if resolution_mode is not None:
        plan.update(resolution_mode=resolution_mode, masked_cfgpp=True)
    if comfy:
        plan.update(image_preparation="comfy-i2v", stage2_image_strength=1.0)
    return plan


def needs_negative(plan):
    return "euler_ancestral_cfg_pp" in plan["methods"]


class FaceIDVelocity:
    """Per-call reference wrapper; never mutate the shared model's parameters."""
    def __init__(self, model, reference_tokens, reference_positions):
        self.model = model
        self.tokens, self.positions = reference_tokens, reference_positions

    def __call__(self, video_latent, audio_latent, timestep, **kwargs):
        import mlx.core as mx
        from .ltx2_identity_math import reference_rope
        n, nr = video_latent.shape[1], self.tokens.shape[1]
        if kwargs.get("video_attention_mask") is not None:
            raise ValueError("FaceID does not combine custom self-attention masks/keyframes.")
        if kwargs.get("video_cross_attention_mask") is not None:
            raise ValueError("FaceID reference-only route does not combine prompt-relay masks.")
        coords = kwargs.get("video_positions")
        if coords is None:
            raise ValueError("FaceID needs explicit video coordinates.")
        kwargs["video_positions"] = mx.concatenate((coords, self.positions), axis=1)
        video_times = kwargs.get("video_timesteps")
        if video_times is None:
            video_times = mx.broadcast_to(timestep[:, None], (video_latent.shape[0], n))
        elif video_times.shape != (video_latent.shape[0], n):
            raise ValueError("FaceID requires one incoming timestep per generated video token.")
        # Preserve native I2V mask*sigma, including partial-strength values.
        # X0Model outside this wrapper still sees the original video-only times.
        kwargs["video_timesteps"] = mx.concatenate((
            video_times, mx.zeros((video_latent.shape[0], nr), dtype=video_times.dtype)), axis=1)
        refs = mx.broadcast_to(self.tokens.astype(video_latent.dtype), (video_latent.shape[0], nr, video_latent.shape[-1]))
        from .ltx2_timestep_prep import mode, grouped_timesteps
        preparation = mode()
        # Local Lab switch only. Default execution never installs any hook.
        experiment = nullcontext() if preparation == 'off' else grouped_timesteps(self.model, preparation)
        with experiment, reference_rope(self.model, n, nr):
            video, audio = self.model(video_latent=mx.concatenate((video_latent, refs), axis=1),
                                      audio_latent=audio_latent, timestep=timestep, **kwargs)
        return video[:, :n], audio


class _CFGPPVelocityInput:
    """Comfy precision boundary: BF16 DiT inputs, FP32 sampler state/sigma.

    X0Model outside this wrapper retains the original FP32 latent for x-s*v.
    Never cast sigma or reference/mask timesteps to the model activation dtype.
    """
    def __init__(self, model):
        self.model = model

    def __call__(self, video_latent, audio_latent, **kwargs):
        import mlx.core as mx
        return self.model(video_latent=video_latent.astype(mx.bfloat16),
                          audio_latent=audio_latent.astype(mx.bfloat16), **kwargs)


class DistilledControl:
    def __init__(self, plan, latent, seed, prompt, negative, cached=None):
        self.plan, self.latent, self.seed = plan, latent, int(seed)
        self.prompt, self.negative = prompt, negative
        self.cached = cached
        self.contexts = None
        self.refs = None
        self.timings = {}
        self.calls = [0, 0]
        self.stage_weights = None

    def prepare(self, pipeline):
        import mlx.core as mx
        from ltx_core_mlx.utils.positions import compute_video_positions
        from ltx_core_mlx.utils.memory import aggressive_cleanup
        from .ltx2_identity_math import prepare_reference
        if self.cached:
            self.contexts = self.cached["contexts"]
            self.refs = [(self.cached["reference_tokens"], self.cached["reference_positions"]),
                         self.cached["refine_reference"]]
            self.timings.update(prompt_seconds=0., reference_seconds=0.)
            return
        start = perf_counter()
        recipe = self.latent.get("best_faceid")
        if recipe and recipe.get("projector"):
            from .ltx2_identity_projector import encode_contexts
            self.contexts = encode_contexts(pipeline, self.prompt, self.negative, recipe,
                                           needs_negative=needs_negative(self.plan))
        elif needs_negative(self.plan):
            self.contexts = pipeline._encode_text_with_negative(self.prompt, self.negative)
        else:
            pipeline._load_text_encoder()
            pv, pa = pipeline._encode_text(self.prompt)
            self.contexts = (pv, pa, None, None)
        mx.eval([x for x in self.contexts if x is not None])
        pipeline.prompt_encoder.free()
        aggressive_cleanup()
        self.timings["prompt_seconds"] = perf_counter() - start
        start = perf_counter()
        recipe = self.latent.get("best_faceid")
        if recipe:
            pipeline._load_vae_encoder()
            self.refs = []
            full = self.plan.get("resolution_mode") == "Full"
            for divisor in ((1,) if full else (2, 1)):
                h, w = self.latent["height"] // divisor, self.latent["width"] // divisor
                if recipe.get("reference_2") is not None:
                    from .ltx2_identity_math import encode_portrait_pair
                    self.refs.append(encode_portrait_pair(pipeline, recipe["reference"], recipe["reference_2"],
                                                         w, h, self.latent["frame_rate"]))
                    continue
                px = prepare_reference(recipe["reference"], w, h, "portrait")
                pixels = mx.array(px.numpy(), dtype=mx.float32).transpose(0,3,1,2)[:, :, None] * 2 - 1
                encoded = pipeline.vae_encoder.encode(pixels)
                tokens, _ = pipeline.video_patchifier.patchify(encoded)
                coords = compute_video_positions(1, h//32, w//32, frame_rate=self.latent["frame_rate"])
                mx.eval(tokens, coords)
                self.refs.append((tokens, coords))
                del px, pixels, encoded
            if full:
                self.refs.append(self.refs[0])  # same cache schema, no second encoding
            pipeline.image_conditioner.free()
            aggressive_cleanup()
        self.timings["reference_seconds"] = perf_counter() - start

    def model_for_stage(self, model, stage):
        if self.stage_weights is not None:
            model = self.stage_weights(model, stage)
        return FaceIDVelocity(model, *self.refs[stage-1]) if self.refs else model

    def kwargs(self):
        return dict(stage1_sigmas=self.plan["stage1_sigmas"], stage2_sigmas=self.plan["stage2_sigmas"],
                    skip_refinement=len(self.plan["stage2_sigmas"]) == 1,
                    stage1_fp32_state=self.plan["methods"][0] == "euler_ancestral_cfg_pp",
                    stage2_fp32_state=self.plan["methods"][1] == "euler_ancestral_cfg_pp",
                    text_contexts=self.contexts[:2], stage_model_fn=self.model_for_stage if self.refs or self.stage_weights else None,
                    stage1_denoise=partial(self.denoise, 1), stage2_denoise=partial(self.denoise, 2))

    def prediction_context(self, *, negative):
        """Request-local guidance hook; ordinary predictions stay unchanged."""
        return nullcontext()

    def denoise(self, stage, **kwargs):
        import mlx.core as mx
        import comfy.model_management
        from ltx_pipelines_mlx.utils import samplers
        from .ltx2_identity_math import cfgpp_step
        start = perf_counter()
        model = kwargs["model"]
        if self.plan["methods"][stage-1] == "euler_ancestral_cfg_pp":
            from ltx_core_mlx.model.transformer.model import X0Model
            if isinstance(model, X0Model):
                # Request-local wrapper; do not mutate the cached model or the
                # native Euler path. Reference wrappers remain BELOW X0.
                model = X0Model(_CFGPPVelocityInput(model.model))
        def counted(_negative=False, **inputs):
            comfy.model_management.throw_exception_if_processing_interrupted()
            self.calls[stage-1] += 1
            with self.prediction_context(negative=_negative):
                return model(**inputs)
        kwargs["model"] = counted
        if self.plan["methods"][stage-1] == "euler":
            output = samplers.denoise_loop(**kwargs)
        else:
            # Legacy CFG++ stays unmasked; the unified path opts into the
            # Comfy-style masked wrapper. Native Euler I2V remains unchanged.
            vs, aus = kwargs["video_state"], kwargs["audio_state"]
            video_masked = not samplers._is_uniform_mask(vs.denoise_mask)
            audio_masked = not samplers._is_uniform_mask(aus.denoise_mask)
            if (video_masked or audio_masked) and not self.plan.get("masked_cfgpp"):
                raise ValueError("Custom CFG++ currently supports T2V/FaceID, not masked I2V.")
            from ltx_core_mlx.conditioning.types.latent_cond import apply_denoise_mask
            video, audio = vs.latent.astype(mx.float32), aus.latent.astype(mx.float32)
            key = mx.random.key((self.seed + 100 + stage) & 0xFFFFFFFF)
            def noise(shape):
                nonlocal key
                key, draw = mx.random.split(key)
                return mx.random.normal(shape, key=draw)
            pairs = list(zip(kwargs["sigmas"], kwargs["sigmas"][1:]))
            for s, t in samplers.tqdm(pairs, desc="Denoising CFG++", disable=False):
                inputs = dict(video_latent=video, audio_latent=audio,
                              sigma=mx.full((video.shape[0],), s, dtype=mx.float32),
                              video_positions=vs.positions, audio_positions=aus.positions,
                              video_text_embeds=self.contexts[0], audio_text_embeds=self.contexts[1])
                # Comfy LTXAV + KSamplerX0Inpaint: feed clean-blended inputs;
                # capture raw negative, blend only the positive output.
                for name, state, masked, value in (("video", vs, video_masked, video), ("audio", aus, audio_masked, audio)):
                    if masked:
                        inputs[name+"_latent"] = apply_denoise_mask(value, state.clean_latent, state.denoise_mask)
                        inputs[name+"_timesteps"] = samplers._compute_per_token_timesteps(s, state.denoise_mask)
                    attention = kwargs.get(name+"_attention_mask", getattr(state, "attention_mask", None))
                    if attention is not None:
                        inputs[name+"_attention_mask"] = attention
                if kwargs.get("video_cross_attention_mask") is not None:
                    inputs["video_cross_attention_mask"] = kwargs["video_cross_attention_mask"]
                pv, pa = counted(**inputs)
                if s == 1. or t == 0.:
                    nv, na = mx.zeros_like(video), mx.zeros_like(audio)
                else:
                    negative_inputs = inputs | dict(video_text_embeds=self.contexts[2], audio_text_embeds=self.contexts[3])
                    negative_inputs.pop("video_cross_attention_mask", None)
                    nv, na = counted(_negative=True, **negative_inputs)
                if video_masked:
                    pv = apply_denoise_mask(pv, vs.clean_latent, vs.denoise_mask)
                if audio_masked:
                    pa = apply_denoise_mask(pa, aus.clean_latent, aus.denoise_mask)
                video = cfgpp_step(video, pv, nv, noise(video.shape), s, t)
                audio = cfgpp_step(audio, pa, na, noise(audio.shape), s, t)
                mx.eval(video, audio)
            output = samplers.DenoiseOutput(video_latent=video, audio_latent=audio)
        mx.eval(output.video_latent, output.audio_latent)
        if not bool(mx.all(mx.isfinite(output.video_latent)).item()) or not bool(mx.all(mx.isfinite(output.audio_latent)).item()):
            raise RuntimeError(f"Non-finite Distilled stage {stage} output.")
        self.timings[f"sampling_stage{stage}_seconds"] = perf_counter() - start
        return output
