"""Single-step adapters for the common Comfy CONST solvers over guided x0."""
import math
import numpy as np

METHODS = ("heun", "euler_ancestral", "dpmpp_2m", "lcm")
STOCHASTIC = ("euler_ancestral", "lcm")


class FlowStep:
    def __init__(self, name, sigmas):
        if name not in METHODS:
            raise ValueError(f"Unknown flow solver: {name}")
        self.name = name
        self.sigmas = sigmas
        self.previous = None

    def step(self, index, x, denoised, *, predict_next=None, noise=None):
        sigma, following = map(float, self.sigmas[index:index + 2])
        if self.name == "heun":
            derivative = (x - denoised) / sigma
            dt = following - sigma
            trial = x + derivative * dt
            if following == 0:
                return trial
            second = (trial - predict_next(trial)) / following
            return x + (derivative + second) * (0.5 * dt)
        if following == 0:
            return denoised
        if self.name == "lcm":
            return (1 - following) * denoised + following * noise
        if self.name == "euler_ancestral":
            # Native scalar tensor operations round after each FP32 operation.
            f, s, one = np.float32(following), np.float32(sigma), np.float32(1)
            down = f * (one + (f / s - one))
            alpha_next, alpha_down = one - f, one - down
            alpha = float(alpha_next / alpha_down)
            variance = f*f - (down*down) * (alpha_next*alpha_next) / (alpha_down*alpha_down)
            renoise = float(np.sqrt(variance))
            ratio = float(down / s)
            return alpha * (ratio * x + (1 - ratio) * denoised) + renoise * noise
        h = math.log(sigma / following)
        corrected = denoised
        if self.previous is not None:
            h_last = math.log(float(self.sigmas[index - 1]) / sigma)
            weight = h / (2 * h_last)
            corrected = (1 + weight) * denoised - weight * self.previous
        self.previous = denoised
        return (following / sigma) * x - math.expm1(-h) * corrected
