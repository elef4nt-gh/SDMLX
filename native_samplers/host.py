"""Small native-Comfy scalar/RNG inputs, independent of model families.

Torch is imported only by explicit preparation. No weights are loaded here.
The original sigma curve still owns initial/final model noise scaling; the
execution curve may differ for ER-SDE's native CONST first-sigma offset.
"""
import math

import numpy as np

from . import SAMPLERS


def prepare_plan(name, curve, model_sampling, *, device=None, s_noise=1.0):
    """Return FP32 execution sigmas/coefficient rows for the MLX stepper.

    ER's eight columns preserve the existing MOSS transport ABI. RES columns
    are exp(-h), h, b1, b2; Euler rows retain only dt in column 1. Terminal
    positive sigmas are valid and retain the normal ER stochastic update.
    """
    import torch
    from comfy.k_diffusion.sampling import (
        offset_first_sigma_for_snr, sigma_to_half_log_snr)

    if name not in SAMPLERS:
        raise ValueError(f'Unknown shared native sampler: {name}')
    values = np.asarray(curve, dtype=np.float32)
    if (values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all()
            or not np.all(values[:-1] > 0) or values[-1] < 0
            or not np.all(np.diff(values) < 0)):
        raise ValueError('Native multistep sampling needs a strictly descending nonnegative sigma curve')
    noise_scale = float(s_noise) * float(getattr(model_sampling, 'noise_scale', 1.0))
    if not math.isfinite(noise_scale):
        raise ValueError('Native sampler noise scale must be finite')
    if device is None:
        import comfy.model_management as mm
        device = mm.get_torch_device()

    with torch.inference_mode():
        sigmas = torch.from_numpy(values.copy()).to(device=device)
        if name in ('er_sde', 'dpmpp_2m_sde'):
            sigmas = offset_first_sigma_for_snr(sigmas, model_sampling)
        adjusted = sigmas.detach().cpu().numpy().copy()
        if not np.isfinite(adjusted).all() or not np.all(np.diff(adjusted) < 0):
            raise ValueError('Native sampler execution sigmas are invalid after offset')
        columns = 8 if name == 'er_sde' else 4
        coefficients = torch.zeros((len(values) - 1, columns), dtype=torch.float32, device=device)
        if name == 'er_sde':
            er_lambdas = sigma_to_half_log_snr(sigmas, model_sampling).neg().exp()
            point_indice = torch.arange(0, 200.0, dtype=torch.float32, device=device)

            def noise_scaler(value):
                return value * ((value ** 0.3).exp() + 10.0)

            for i in range(len(values) - 1):
                if adjusted[i + 1] == 0:
                    continue
                er_lambda_s, er_lambda_t = er_lambdas[i], er_lambdas[i + 1]
                alpha_s = sigmas[i] / er_lambda_s
                alpha_t = sigmas[i + 1] / er_lambda_t
                r_alpha = alpha_t / alpha_s
                r = noise_scaler(er_lambda_t) / noise_scaler(er_lambda_s)
                coefficients[i, 0] = r_alpha * r
                coefficients[i, 1] = alpha_t * (1 - r)
                if i >= 1:
                    dt = er_lambda_t - er_lambda_s
                    lambda_step_size = -dt / 200.0
                    lambda_pos = er_lambda_t + point_indice * lambda_step_size
                    scaled_pos = noise_scaler(lambda_pos)
                    s = torch.sum(1 / scaled_pos) * lambda_step_size
                    coefficients[i, 2] = alpha_t * (dt + s * noise_scaler(er_lambda_t))
                    coefficients[i, 3] = er_lambda_s - er_lambdas[i - 1]
                    if i >= 2:
                        s_u = torch.sum((lambda_pos - er_lambda_s) / scaled_pos) * lambda_step_size
                        coefficients[i, 4] = alpha_t * ((dt ** 2) / 2 + s_u * noise_scaler(er_lambda_t))
                        coefficients[i, 5] = (er_lambda_s - er_lambdas[i - 2]) / 2
                coefficients[i, 6] = alpha_t
                coefficients[i, 7] = (er_lambda_t ** 2 - er_lambda_s ** 2 * r ** 2).sqrt().nan_to_num(nan=0.0)
        elif name == 'dpmpp_2m_sde':
            # Native sample_dpmpp_2m_sde defaults: eta=1, midpoint solver. Columns are the
            # x scale, denoised scale, midpoint correction scale and noise sqrt term.
            eta = 1.0
            lambdas = sigma_to_half_log_snr(sigmas, model_sampling)
            h_last = None
            for i in range(len(values) - 1):
                if adjusted[i + 1] == 0:
                    continue
                lambda_s, lambda_t = lambdas[i], lambdas[i + 1]
                h = lambda_t - lambda_s
                h_eta = h * (eta + 1)
                alpha_t = sigmas[i + 1] * lambda_t.exp()
                coefficients[i, 0] = sigmas[i + 1] / sigmas[i] * (-h * eta).exp()
                coefficients[i, 1] = alpha_t * (-h_eta).expm1().neg()
                if h_last is not None:
                    r = h_last / h
                    coefficients[i, 2] = 0.5 * alpha_t * (-h_eta).expm1().neg() * (1 / r)
                coefficients[i, 3] = (-2 * h * eta).expm1().neg().sqrt()
                h_last = h
        else:
            for i in range(len(values) - 1):
                if i == 0 or adjusted[i + 1] == 0:
                    coefficients[i, 1] = sigmas[i + 1] - sigmas[i]
                    continue
                # eta=0 means old_sigma_down is exactly the current sigma.
                t, t_old = sigmas[i].log().neg(), sigmas[i].log().neg()
                t_next, t_prev = sigmas[i + 1].log().neg(), sigmas[i - 1].log().neg()
                h = t_next - t
                c2 = (t_prev - t_old) / h
                phi1 = torch.expm1(-h) / (-h)
                phi2 = (phi1 - 1.0) / (-h)
                coefficients[i, 0] = h.neg().exp()
                coefficients[i, 1] = h
                coefficients[i, 2] = torch.nan_to_num(phi1 - phi2 / c2, nan=0.0)
                coefficients[i, 3] = torch.nan_to_num(phi2 / c2, nan=0.0)
        result = coefficients.detach().cpu().numpy().copy()
    if not np.isfinite(result).all():
        raise ValueError('Native sampler coefficients are nonfinite')
    return {'sampler_name': name, 'sigmas': adjusted, 'coefficients': result,
            'noise_scale': noise_scale}


def noise_sampler(shape, seed, *, device=None):
    """Build the native device-seeded stream; allocate only the current draw.

    Shape is the original Comfy latent storage layout. Any MLX pack/transpose
    belongs to the caller *after* drawing. Native CPU seed+1 remains untouched.
    """
    import torch
    from comfy.k_diffusion.sampling import default_noise_sampler

    shape = tuple(shape)
    if (not shape or any(type(n) is not int or n < 1 for n in shape)
            or (seed is not None and (type(seed) is not int or not 0 <= seed < 2**64))):
        raise ValueError('Invalid native sampler noise shape or seed')
    if device is None:
        import comfy.model_management as mm
        device = mm.get_torch_device()
    # An expanded scalar supplies only native metadata: default_noise_sampler
    # reads size/dtype/layout/device and allocates its own contiguous draw.
    prototype = torch.empty((), dtype=torch.float32, device=device).expand(shape)
    draw = default_noise_sampler(prototype, seed=seed)

    def sample(sigma, next_sigma):
        with torch.inference_mode():
            return draw(sigma, next_sigma).detach().cpu().numpy()
    return sample


def brownian_noise_sampler(shape, seed, sigmas):
    """Native seeded Brownian-tree stream, as sample_dpmpp_2m_sde builds it by default:
    BrownianTreeNoiseSampler(x, sigma_min, sigma_max, seed=seed, cpu=True) over the
    sampled sigma range. The tree lives on the CPU, so draws do not depend on the
    Comfy torch device. Shape is the native Comfy latent layout (BCHW)."""
    import torch
    from comfy.k_diffusion.sampling import BrownianTreeNoiseSampler

    shape = tuple(shape)
    if (not shape or any(type(n) is not int or n < 1 for n in shape)
            or (seed is not None and (type(seed) is not int or not 0 <= seed < 2**64))):
        raise ValueError('Invalid native sampler noise shape or seed')
    values = torch.from_numpy(np.asarray(sigmas, dtype=np.float32).copy())
    if not (values > 0).any():
        raise ValueError('Brownian noise needs a positive sigma')
    sigma_min, sigma_max = values[values > 0].min(), values.max()
    with torch.inference_mode():
        draw = BrownianTreeNoiseSampler(torch.zeros(shape, dtype=torch.float32),
                                        sigma_min, sigma_max, seed=seed, cpu=True)

    def sample(sigma, next_sigma):
        with torch.inference_mode():
            return draw(torch.tensor(sigma, dtype=torch.float32),
                        torch.tensor(next_sigma, dtype=torch.float32)).detach().cpu().numpy()
    return sample
