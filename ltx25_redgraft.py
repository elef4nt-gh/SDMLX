"""Instance-local Redgraft T2V/I2V profile for the pinned experimental runtime.

Reference: user-supplied Redcraft JSON c93831d26b05d7170bb8a9bfae726110e4c2dbe6126812ff2b17f63e4c722c64.
This mirrors schedule/sampler/upscaler semantics, not Torch random bits.
"""
from types import FunctionType, MethodType

STAGE1 = [1., .99375, .9875, .98125, .975, .909375, .725, .421875, 0.]
STAGE2 = [.85, .7250, .4219, 0.]
REFERENCE = "redcraft-json-c93831d26b05-euler8-euler3-v2"


def configure(pipeline):
    from .ltx25_community import UPSCALER
    original_stage2 = type(pipeline)._stage2
    scope = dict(original_stage2.__globals__)
    if scope.get("LTX_2_5_DISTILLED_SIGMAS") != STAGE1:
        raise RuntimeError("Pinned Redgraft stage-1 schedule changed.")
    scope["LTX_2_5_STAGE_2_DISTILLED_SIGMAS"] = list(STAGE2)
    noised_state = scope["create_noised_state"]
    pipeline._redgraft_i2v = None

    if hasattr(type(pipeline), "_stage1"):
        original_stage1 = type(pipeline)._stage1
        scope1 = dict(original_stage1.__globals__)
        create1 = scope1["create_noised_state"]
        def stage1_state(**kwargs):
            if pipeline._redgraft_i2v:
                from .ltx25_i2v import initial_state
                return initial_state(pipeline, create1, 1, kwargs)
            return create1(**kwargs)
        scope1["create_noised_state"] = stage1_state
        stage1 = FunctionType(original_stage1.__code__, scope1, original_stage1.__name__,
                              original_stage1.__defaults__, original_stage1.__closure__)
        stage1.__kwdefaults__ = original_stage1.__kwdefaults__
        pipeline._stage1 = MethodType(stage1, pipeline)

    def renoise(**kwargs):
        # Preserve Suite's single-seed interface pending the separate-seed UI
        # decision. The user JSON has two independent RandomNoise controls.
        # Keep MLX's documented separate audio draw / RNG implementation.
        kwargs["seed"] -= 2
        if pipeline._redgraft_i2v:
            from .ltx25_i2v import initial_state
            return initial_state(pipeline, noised_state, 2, kwargs)
        return noised_state(**kwargs)

    scope["create_noised_state"] = renoise
    stage2 = FunctionType(original_stage2.__code__, scope, original_stage2.__name__,
                          original_stage2.__defaults__, original_stage2.__closure__)
    stage2.__kwdefaults__ = original_stage2.__kwdefaults__
    def run_stage2(self, *args, **kwargs):
        if self._redgraft_i2v:
            from .ltx25_i2v import encode_reference
            upscaled = args[1] if len(args) > 1 else kwargs["video_upscaled"]
            encode_reference(self, 2, upscaled.shape[-2], upscaled.shape[-1])
        return stage2(self, *args, **kwargs)
    pipeline._stage2 = MethodType(run_stage2, pipeline)
    original_loop = pipeline._run_denoise_loop

    def loop(self, **kwargs):
        if kwargs["noise_seed_offset"] == scope["ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET"]:
            if list(kwargs["sigmas"]) != STAGE2:
                raise ValueError("Redgraft requires its full three-step refinement schedule.")
        elif list(kwargs["sigmas"]) != STAGE1:
            raise ValueError("Redgraft requires its full eight-step first-stage schedule.")
        kwargs["ancestral"] = False
        if self._redgraft_i2v:
            from .ltx25_i2v import denoise
            return denoise(**kwargs)
        return original_loop(**kwargs)

    pipeline._run_denoise_loop = MethodType(loop, pipeline)

    def upscaler_path(self):
        path = self.model_dir / UPSCALER
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    pipeline._resolve_upsampler_path = MethodType(upscaler_path, pipeline)
