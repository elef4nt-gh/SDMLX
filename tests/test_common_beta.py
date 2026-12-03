"""Tiny nonlinear CPU trajectories against the installed Comfy algorithms."""
from types import SimpleNamespace
from unittest import TestCase, mock
import mlx.core as mx
import numpy as np
import torch
from comfy import model_sampling, samplers
from comfy.k_diffusion import sampling as native

from .release_scope import MOSS_SCHEDULER
from .. import nodes
from ..krea2_nodes import sampling_sigmas
from ..moss_native import comfy_inputs, sampling
from ..native_samplers.flow import STOCHASTIC


class MossFlow(model_sampling.ModelSamplingDiscreteFlow, model_sampling.CONST):
    pass


class BetaTests(TestCase):
    def test_sdxl_table_excludes_terminal_sentinel(self):
        table = np.linspace(.05, 14, 60, dtype=np.float32)
        sampler = SimpleNamespace(_sigmas=mx.array(np.r_[np.float32(0), table]))
        config = SimpleNamespace(sigmas=table)
        for steps in (1, 8, 100):
            expected = samplers.calculate_sigmas(config, "beta", steps).numpy()
            actual, times = nodes.scheduler_sigmas_and_timesteps(sampler, steps, "beta")
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(len(times), len(expected))
            for solver in nodes.SAMPLERS:
                plan = nodes.scheduler_step_plan(sampler, steps, "beta", solver)
                self.assertEqual(len(plan), len(expected) - 1)

    def test_krea_beta_uses_actual_shift(self):
        for variant in ("raw", "sft"):
            curve, mu = sampling_sigmas({"variant": variant}, 768, 1024, 8, "beta")
            obj = model_sampling.ModelSamplingFlux(SimpleNamespace(sampling_settings={"shift": mu}))
            np.testing.assert_array_equal(curve, samplers.calculate_sigmas(obj, "beta", 8).numpy())

    def test_moss_common_combinations(self):
        # Same MOSS settings as the recorded M5 supported_models.MOSSImage.
        config = SimpleNamespace(sampling_settings={"shift": 5., "multiplier": 1.})
        obj = MossFlow(config)
        start = torch.linspace(-1, 1, 8).reshape(1, 2, 2, 2)
        denoiser_model = SimpleNamespace(model_sampling=obj)
        def predict(x, sigma, **kwargs):
            sigma = sigma.reshape(-1, 1, 1, 1)
            return x - sigma * (x * .125 + sigma * .25)
        predict.inner_model = SimpleNamespace(inner_model=denoiser_model,
            model_patcher=SimpleNamespace(get_model_object=lambda _: obj))
        def mlx_model(x, t, *args, **options):
            return x * .125 + options["timestep_features"][0, 0].item() * .25
        with mock.patch("comfy.supported_models.MOSSImage", config, create=True), \
             mock.patch("comfy.model_management.get_torch_device", return_value=torch.device("cpu")):
            for name in nodes.SCHEDULERS + [MOSS_SCHEDULER]:
                curve = comfy_inputs.sampling_curve(name, 8)
                if name != MOSS_SCHEDULER:
                    np.testing.assert_array_equal(curve, samplers.calculate_sigmas(obj, name, 8).numpy())
                # SDXL-only samplers are rejected for MOSS before sampling.
                for solver in [s for s in nodes.SAMPLERS if s not in nodes.SDXL_ONLY_SAMPLERS]:
                    with self.subTest(scheduler=name, solver=solver):
                        sigmas = curve
                        options = {}
                        if solver in ("er_sde", "res_multistep"):
                            plan = comfy_inputs.prepare_sampler(solver, curve)
                            sigmas = plan["sigmas"]
                            options[solver + "_coefficients"] = plan["coefficients"]
                        if solver in (*STOCHASTIC, "er_sde"):
                            draw = native.default_noise_sampler(start, seed=43)
                            options["er_sde_noise"] = np.stack([
                                draw(a, b).numpy() for a, b in zip(sigmas[:-2], sigmas[1:-1])])
                        features = np.broadcast_to(sigmas[:-1,None,None], (len(sigmas)-1,1,256))
                        actual = sampling.sample(mlx_model, mx.array(start.numpy()), (0,0), None,
                            sampling.Recipe(steps=8, cfg=1.), curve=sigmas, sampler_name=solver,
                            execution_contract=comfy_inputs.EXECUTION_CONTRACT,
                            timestep_features=features, positive_rotary=True, **options)
                        expected = getattr(native, "sample_" + solver)(predict, start.clone(),
                            torch.tensor(curve), extra_args={"seed": 43}, disable=True)
                        np.testing.assert_allclose(np.array(actual), expected.numpy(), atol=2e-5, rtol=2e-5)
