"""Explicit transient DMD stage strengths, never cumulative Q8 patching."""
import math


def stage_model(model, mode, first=-1., second=-1.):
    if mode != "distilled custom":
        return model
    values = tuple(float(v) for v in (first, second))
    if any(not math.isfinite(v) or v < -1 or v > 10 for v in values):
        raise ValueError("Distill stage strength must be -1 (loader) or 0..10.")
    if any(-1 < v < 0 for v in values):
        raise ValueError("Use exactly -1 for loader strength, or a nonnegative strength.")
    if values == (-1., -1.):
        return model
    from .ltx2_contract import runtime_dmd_path
    attached = runtime_dmd_path(model)
    if attached is None:
        raise ValueError("Stage Distill strengths require a Dev model with a Distill LoRA in LoRA Loader.")
    strengths = tuple(attached[1] if v == -1 else v for v in values)
    return {**model, "runtime_dmd": {**model["runtime_dmd"], "strength": strengths[0],
                                    "stage2_strength": strengths[1]}}


class StageDistillation:
    def __init__(self, pipeline, model):
        from .ltx2_contract import runtime_dmd_path, runtime_lora_paths
        self.pipeline, self.model = pipeline, model
        path, strength = runtime_dmd_path(model)
        self.path = path
        self.strengths = (strength, float(model["runtime_dmd"].get("stage2_strength", strength)))
        self.normal = runtime_lora_paths(model)
        if not hasattr(pipeline, "_sdmlx_dmd_strength"):
            pipeline._sdmlx_dmd_strength = strength

    def __call__(self, dit, stage):
        strength = self.strengths[stage - 1]
        if self.pipeline._sdmlx_dmd_strength != strength:
            self.rebuild(dit, strength)
            self.pipeline._sdmlx_dmd_strength = strength
        return dit

    def rebuild(self, dit, strength):
        import mlx.core as mx
        from .ltx2_runtime import _SafetensorsReader, _normalized_component_state
        from .ltx2_contract import ltx2_lora_tensor_plan, runtime_dmd_path, runtime_lora_paths
        from ltx_core_mlx.loader.fuse_loras import apply_loras
        from ltx_core_mlx.loader.primitives import StateDict, LoraStateDictWithStrength
        import comfy.model_management as mm
        # Revalidate identities on each boundary, including a warm return to stage1.
        runtime_dmd_path(self.model)
        runtime_lora_paths(self.model)
        states = [LoraStateDictWithStrength(_normalized_component_state(path, "transformer"), scale)
                  for path, scale in [*self.normal, (self.path, strength)]]
        states = [s for s in states if s[0] is not None]
        targets = [p["target"] for p in ltx2_lora_tensor_plan(self.path).values()
                   if p["component"] == "transformer"]
        with _SafetensorsReader(self.model["transformer"]) as reader:
            for target in targets:
                mm.throw_exception_if_processing_interrupted()
                keys = [target]
                if target.endswith(".weight"):
                    keys += [target[:-7] + suffix for suffix in (".scales", ".biases")]
                base = {}
                for key in keys:
                    source = "transformer." + key
                    if source not in reader._tensors:
                        source = key
                    if source not in reader._tensors:
                        if key == target:
                            raise ValueError(f"Missing base DMD target: {target}")
                        continue
                    dtype = reader._tensors[source]["dtype"]
                    value = mx.array(reader.numpy(source))
                    if dtype == "BF16":
                        value = value.astype(mx.bfloat16)
                    base[key] = value
                original = StateDict(base, sum(v.nbytes for v in base.values()), {v.dtype for v in base.values()})
                fused = apply_loras(original, states).sd
                mx.eval(fused)
                dit.load_weights(list(fused.items()), strict=False)
                del base, original, fused
        # Only LoRA factors and one target's temporary dense delta coexist with DiT.
        del states
        mx.clear_cache()
