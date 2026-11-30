"""MOSS native Comfy integrators and the explicit historical HF Euler path."""
from dataclasses import dataclass
import math
import numpy as np
import mlx.core as mx


def sigmas(steps, shift=5., training_shift=1., train_steps=1000):
    if type(steps) is not int or steps < 1 or not all(math.isfinite(v) and v > 0 for v in (shift, training_shift)):
        raise ValueError("Positive steps and shifts required")
    # The reference's CPU float32 linspace is not bit-identical to NumPy's.
    # Keep this tiny host-side schedule in Torch; all network/Euler work is MLX.
    import torch
    def grid(count, s):
        lower = s / (train_steps + s - 1)
        values = torch.linspace(1, lower, count, dtype=torch.float32,device='cpu')
        return s * values / (1 + (s - 1) * values)
    requested = grid(steps, shift)
    training = grid(train_steps, training_shift).flip(0)
    upper = torch.searchsorted(training,requested).clamp(max=train_steps-1)
    lower = (upper-1).clamp(min=0)
    indices = torch.where((requested-training[lower]).abs() <= (training[upper]-requested).abs(),lower,upper)
    values = torch.unique_consecutive(training[indices])
    return np.r_[values.numpy(), np.float32(0)].astype(np.float32)


@dataclass(frozen=True)
class Recipe:
    mode: str = "sft"
    steps: int = 50
    cfg: float = 3.
    shift: float = 5.
    skip_layer: int = 22
    adapter_strength: float = 1.

    def __post_init__(self):
        if self.mode not in {"sft", "dmd8"}:
            raise ValueError("Unknown MOSS recipe")
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError("Invalid step count")
        if not math.isfinite(self.cfg) or self.cfg < 0 or not math.isfinite(self.shift) or self.shift <= 0:
            raise ValueError("Invalid CFG/shift")
        if not math.isfinite(self.adapter_strength):
            raise ValueError("Nonfinite adapter strength")
        if self.mode == "dmd8" and (self.steps != 8 or self.cfg != 1 or self.shift != 5 or self.adapter_strength != 1):
            raise ValueError("Pinned original DMD recipe requires 8 steps, CFG1, shift5, adapter strength1")


def sample(model, noise, positive, negative, recipe=Recipe(), callback=None, cancelled=None,
           *, curve=None, preview_callback=None, execution_contract='hf',
           timestep_features=None, positive_rotary=None, negative_rotary=None,
           sampler_name='euler', er_sde_coefficients=None, er_sde_noise=None,
           res_multistep_coefficients=None, source=None, noise_mask=None, initial_sigma=None,
           mask_thresholds=None, mask_strength=1., reference_provider=None):
    from .comfy_inputs import EXECUTION_CONTRACT
    native = execution_contract == EXECUTION_CONTRACT
    if execution_contract not in ('hf', EXECUTION_CONTRACT):
        raise ValueError('Unknown MOSS sampling execution contract')
    if sampler_name != 'euler' and not native:
        raise ValueError('MOSS multistep sampling requires the native Comfy execution contract')
    stochastic = sampler_name == 'er_sde'
    # Native sampling_function uses math.isclose; historical HF stays exact.
    needs_negative = not math.isclose(recipe.cfg, 1.) if native else recipe.cfg != 1
    if not bool(mx.all(mx.isfinite(noise))):
        raise ValueError("Nonfinite initial noise")
    if needs_negative and negative is None:
        raise ValueError("CFG requires explicit negative conditioning")
    # The Suite can provide the exact CPU Torch schedule from the parent,
    # keeping Torch out of the pinned MLX-only component runtime.
    curve = sigmas(recipe.steps, recipe.shift) if curve is None else np.asarray(curve, dtype=np.float32)
    valid_start = curve.ndim == 1 and len(curve) >= 2 and 0 < curve[0] <= 1
    if valid_start and stochastic:
        valid_start = curve[0] < 1
    elif valid_start and source is None:
        valid_start = curve[0] == 1
    if (not valid_start or curve[-1] != 0
            or not np.isfinite(curve).all() or not np.all(curve[:-1] > 0)
            or not np.all(np.diff(curve) <= 0 if native and not stochastic else np.diff(curve) < 0)):
        raise ValueError('Invalid MOSS ER-SDE curve' if stochastic else 'Invalid MOSS Euler curve')
    if native:
        features = np.asarray(timestep_features)
        if (features.dtype != np.float32 or features.shape != (len(curve)-1, noise.shape[0], 256)
                or not np.isfinite(features).all() or positive_rotary is None
                or (needs_negative and negative_rotary is None)):
            raise ValueError('Native MOSS needs explicit Comfy time/RoPE arrays')
    if stochastic:
        coefficients = np.asarray(er_sde_coefficients)
        if (coefficients.dtype != np.float32 or coefficients.shape != (len(curve)-1, 8)
                or not np.isfinite(coefficients).all()
                or np.any(coefficients[1:-1, 3] == 0)
                or np.any(coefficients[2:-1, 5] == 0)):
            raise ValueError('MOSS ER-SDE needs finite native coefficients and nonzero divided differences')
        if (not isinstance(er_sde_noise, np.ndarray) or er_sde_noise.dtype != np.float32
                or er_sde_noise.shape != (len(curve)-2, *noise.shape)):
            raise ValueError('MOSS ER-SDE needs the native per-step noise stream')
    stepper = None
    if sampler_name in ('er_sde', 'res_multistep'):
        if '.' in __package__:
            from ..native_samplers.mlx import Stepper
        else:
            from native_samplers.mlx import Stepper
        stepper = Stepper({'sampler_name': sampler_name, 'sigmas': curve,
            'coefficients': er_sde_coefficients if stochastic else res_multistep_coefficients,
            'noise_scale': 1.})
    flow = None
    if sampler_name != 'euler' and stepper is None:
        if '.' in __package__:
            from ..native_samplers.flow import FlowStep
        else:
            from native_samplers.flow import FlowStep
        flow = FlowStep(sampler_name, curve)
    latent = noise.astype(mx.float32)
    if source is not None:
        latent = initial_sigma * noise + (1 - initial_sigma) * source
    def predict(i, latent):
        s = curve[i]
        mask = noise_mask
        if mask is not None:
            if mask_thresholds is not None:
                binary = (mask >= mask_thresholds[i]).astype(mask.dtype)
                mask = binary * mask_strength + mask * (1 - mask_strength) if 0 < mask_strength < 1 else binary
            known = s * noise + (1 - s) * source
            latent = latent * mask + known * (1 - mask)
        t = np.float32(s * 1000)
        options = ({'timestep_features': features[i], 'rotary_sin_cos': positive_rotary}
                   if native else {})
        if reference_provider is not None:
            options['reference_kv'] = reference_provider('positive')
        pred = model(latent, t, positive[0], positive[1], **options).astype(mx.float32)
        if native:
            # Match CONST.calculate_denoised and cfg_function before Euler's
            # to_d. Keep the native FP32 stores instead of algebraically
            # collapsing this back into a direct velocity step.
            scaled = pred * np.float32(s)
            mx.eval(scaled)
            denoised = latent - scaled
            mx.eval(denoised)
        if needs_negative:
            skips = () if native or recipe.skip_layer < 0 else (recipe.skip_layer,)
            options = ({'timestep_features': features[i], 'rotary_sin_cos': negative_rotary}
                       if native else {})
            if reference_provider is not None:
                options['reference_kv'] = reference_provider('negative')
            uncond = model(latent, t, negative[0], negative[1], skip_layers=skips, **options).astype(mx.float32)
            if native:
                uncond_scaled = uncond * np.float32(s)
                mx.eval(uncond_scaled)
                uncond_denoised = latent - uncond_scaled
                mx.eval(uncond_denoised)
            else:
                pred = uncond + recipe.cfg * (pred - uncond)
        if native:
            if not needs_negative:
                # Native calc_cond_batch leaves a skipped condition at zero.
                # cfg_function still runs, retaining the actual CFG scalar
                # and the zero-addition boundary rather than returning early.
                uncond_denoised = mx.zeros_like(denoised)
            guided_delta = (denoised - uncond_denoised) * recipe.cfg
            mx.eval(guided_delta)
            denoised = uncond_denoised + guided_delta
            mx.eval(denoised)
        if mask is not None:
            denoised = denoised * mask + source * (1 - mask)
        return denoised if native else pred

    for i, (s, next_s) in enumerate(zip(curve[:-1], curve[1:])):
        if cancelled is not None:
            cancelled()
        if native:
            denoised = predict(i, latent)
        else:
            pred = predict(i, latent)
        if not native and preview_callback is not None:
            # Comfy FLOW denoised estimate, still in normalized packed space.
            # Only the first batch image is needed; the Euler path is unchanged.
            denoised = latent[:1] - np.float32(s) * pred[:1]
        if stepper is not None:
            draw = None
            if stepper.needs_noise(i):
                # Only one draw leaves the parent-owned disk stream at a time.
                draw = np.array(er_sde_noise[i], copy=True)
                if not np.isfinite(draw).all():
                    raise FloatingPointError('Nonfinite MOSS ER-SDE noise')
                draw = mx.array(draw)
            latent = stepper.step(i, latent, denoised, draw)
        elif flow is not None:
            draw = None
            if sampler_name in ('euler_ancestral', 'lcm') and next_s > 0:
                draw = mx.array(np.array(er_sde_noise[i], copy=True))
            latent = flow.step(i, latent, denoised, noise=draw, predict_next=lambda trial: predict(i+1, trial))
        elif native:
            derivative = (latent - denoised) / np.float32(s)
            mx.eval(derivative)
            delta = derivative * np.float32(next_s - s)
            mx.eval(delta)
            latent = latent + delta
        else:
            latent = latent + np.float32(next_s - s) * pred
        mx.eval(latent)
        if not bool(mx.all(mx.isfinite(latent))):
            raise FloatingPointError(f"Nonfinite MOSS latent after step {i+1}")
        if preview_callback is not None:
            preview_callback(i + 1, len(curve) - 1, denoised[:1])
            del denoised
        if callback is not None:
            callback(i + 1, len(curve) - 1)
    return latent
