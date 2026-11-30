"""Comfy integration algorithms over the existing Qwen conditioning/model loop."""
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from sdmlx_qwen_native.models.common.schedulers.linear_scheduler import LinearScheduler
from sdmlx_qwen_native.models.qwen.latent_creator.qwen_latent_creator import QwenLatentCreator


def model_sampling(config):
    from comfy.model_sampling import ModelSamplingDiscreteFlow, ModelSamplingFlux, CONST
    shift = getattr(config, "flow_shift", None)
    if config._scheduler_str == "comfy_aura_simple" or shift is not None:
        class Sampling(ModelSamplingDiscreteFlow, CONST):
            pass
        if shift is None:
            shift = config.scheduler.shift
        settings = {"shift": shift, "multiplier": 1.0}
    else:
        class Sampling(ModelSamplingFlux, CONST):
            pass
        settings = {"shift": 1.15}
    return Sampling(SimpleNamespace(sampling_settings=settings))



class ComfyFlowScheduler(LinearScheduler):
    def __init__(self, config):
        from native_samplers.schedules import schedule
        self.config = config
        sigmas = schedule(model_sampling(config), config._scheduler_str, config.num_inference_steps)
        self._sigmas = mx.array(sigmas)
        self._timesteps = mx.arange(len(sigmas) - 1)


class QwenSamplerScheduler:
    def __init__(self, config, sampler_name, seed):
        from native_samplers.flow import FlowStep, METHODS, STOCHASTIC
        from native_samplers.host import prepare_plan, noise_sampler
        from native_samplers.mlx import Stepper

        self.original = config.scheduler
        self.sampler_name = sampler_name
        self.start = int(config.init_time_step)
        self.width, self.height = config.width, config.height
        curve = np.array(self.original.sigmas, dtype=np.float32)
        self.flow = None
        if sampler_name in METHODS:
            self.flow = FlowStep(sampler_name, curve[self.start:])
        else:
            self.plan = prepare_plan(sampler_name, curve[self.start:], model_sampling(config))
            self.solver = Stepper(self.plan)
            curve[self.start:] = self.plan["sigmas"]
        self.curve = curve
        self._sigmas = mx.array(curve, dtype=mx.float32)
        self.draw_noise = (noise_sampler((1, 16, self.height // 8, self.width // 8), seed)
                           if sampler_name in (*STOCHASTIC, "er_sde") else None)

    @property
    def sigmas(self):
        return self._sigmas

    @property
    def timesteps(self):
        return self.original.timesteps

    def scale_model_input(self, latents, t):
        return self.original.scale_model_input(latents, t)

    def step(self, noise, timestep, latents, **kwargs):
        index = int(timestep) - self.start
        sigma = float(self.curve[int(timestep)])
        state = latents.astype(mx.float32)
        denoised = state - sigma * noise.astype(mx.float32)
        extra_noise = None
        following = float(self.curve[int(timestep) + 1])
        if self.draw_noise is not None and following > 0:
            native = mx.array(self.draw_noise(sigma, following))
            extra_noise = QwenLatentCreator.pack_latents(native, self.height, self.width)
        if self.flow is not None:
            def predict_next(trial):
                velocity = kwargs["predict_velocity"](trial, int(timestep)+1)
                return trial - following * velocity.astype(mx.float32)
            return self.flow.step(index, state, denoised, predict_next=predict_next, noise=extra_noise)
        return self.solver.step(index, state, denoised, noise=extra_noise)


def install_sampler(config, sampler_name, seed):
    from native_samplers.flow import METHODS
    if sampler_name not in ("er_sde", "res_multistep", *METHODS):
        raise ValueError(f"Unsupported Qwen sampler: {sampler_name}")
    config._scheduler = QwenSamplerScheduler(config, sampler_name, seed)
