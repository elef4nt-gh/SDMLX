"""Staged dense-weight MLX lab. No external runtime/fallback."""
from pathlib import Path
from types import SimpleNamespace
import gc
import json
import time

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np
from safetensors import safe_open

from .contract import SYSTEM_PREFIX, TEMPLATE, WeightTarget, pack_latent, unpack_latent, sigmas_for, validate_source
from .native.weights.qwen21_weight_mapping import Qwen21WeightMapping
from . import residency


def release_memory():
    gc.collect()
    mx.synchronize()
    mx.clear_cache()


def load_component(root, component, model, interrupt=lambda: None, transformer_checkpoint=None):
    """Load only mapped tensors, retaining source precision and checking coverage."""
    external_vae = component == "vae" and Path(root).is_file()
    if component == "vae" and not external_vae:
        config = json.loads((Path(root) / "vae/config.json").read_text())
        np.testing.assert_array_equal(model.LATENTS_MEAN,np.array(config["latents_mean"],dtype=np.float32))
        np.testing.assert_array_equal(model.LATENTS_STD,np.array(config["latents_std"],dtype=np.float32))
    params = dict(tree_flatten(model.parameters()))
    # Deterministic, non-learned arrays constructed by rotary/timestep modules.
    constants = {k for k in params if k in ("rotary_emb.inv_freq", "rotary_pos_emb.inv_freq") or
                 k == "time_text_embed.time_proj.freqs" or
                 k.startswith(("pos_embed.cos_tables.", "pos_embed.sin_tables."))}
    expected = set(params) - constants
    if component == "vision":
        # The entire visual tower uses identical parameter names; only Conv3D layout differs.
        mapping = [WeightTarget(to_pattern=k, from_pattern=["model.visual." + k],
                   transform=(lambda x: x.transpose(0,2,3,4,1)) if k == "patch_embed.proj.weight" else None)
                   for k in sorted(expected)]
    else:
        mapping = getattr(Qwen21WeightMapping, f"get_{component}_mapping")()
    single_encoder = Path(root).is_file() and component in ("text_encoder", "vision")
    encoder_identity = None
    if single_encoder:
        from .single_file import inspect
        _, encoder_identity = inspect(root)
        paths = [Path(root)]
        if component == "text_encoder":
            mapping = [WeightTarget(item.to_pattern,
                        [item.from_pattern[0].replace("model.language_model.", "model.", 1)],
                        item.transform) for item in mapping]
    else:
        paths = sorted((Path(root) / ("text_encoder" if component == "vision" else component)).glob("*.safetensors"))
    vae_identity = None
    if external_vae:
        from .vae_comfy import inspect, load_mapping
        vae_identity = inspect(root)['cache_key']
        names = load_mapping(root)
        mapping = [WeightTarget(item.to_pattern, [names[item.from_pattern[0]]], item.transform)
                   for item in mapping]
        paths = [Path(root)]
    quantization = {}
    if transformer_checkpoint is not None:
        if component != "transformer":
            raise ValueError("External diffusion weights cannot replace CLIP or VAE")
        from .checkpoints import verify_checkpoint, checkpoint_mapping
        from .contract import read_header
        verified = verify_checkpoint(transformer_checkpoint)
        quantization = verified.get("quantization", {})
        paths = [Path(transformer_checkpoint["path"])]
        mapping = checkpoint_mapping(read_header(paths[0]), quantization)
    targets = {m.to_pattern for m in mapping}
    if targets != expected:
        raise ValueError(f"{component} mapping coverage missing={expected-targets}, extra={targets-expected}")
    wanted = {}
    for item in mapping:
        if len(item.from_pattern) != 1:
            raise ValueError("Only explicit one-to-one original mappings are accepted")
        wanted.setdefault(item.from_pattern[0], []).append(item)
    loaded, compressed = {}, {}
    for path in paths:
        with safe_open(path, framework="pt", device="cpu") as source:
            for key in source.keys():
                if key not in wanted:
                    continue
                interrupt()
                tensor = source.get_tensor(key)
                if external_vae and tensor.ndim == 5:
                    if tensor.shape[2] != 1:
                        raise ValueError(f"Qwen21 VAE temporal kernel must be 1: {key}")
                    tensor = tensor.squeeze(2)
                import torch
                plan = quantization.get(key)
                if plan is not None and not (plan.get("plain_fp8") and tensor.ndim != 2):
                    from .quantized_linear import SourceQuantizedLinear
                    raw = tensor.numpy() if tensor.dtype == torch.int8 else tensor.view(torch.uint8).numpy()
                    value = mx.array(raw)
                    scale = (mx.array(1.0, dtype=mx.float32) if plan.get("plain_fp8") else
                             mx.array(source.get_tensor(plan["scale_key"]).numpy()))
                    for item in wanted[key]:
                        if item.to_pattern in loaded or item.to_pattern in compressed:
                            raise ValueError(f"Duplicate mapped tensor {key}")
                        target = item.transform(value) if item.transform else value
                        target_scale = item.transform(scale) if item.transform and scale.ndim == 2 else scale
                        if target.shape != params[item.to_pattern].shape:
                            raise ValueError(f"Invalid quantized target shape: {key}")
                        mx.eval(target, target_scale)
                        compressed[item.to_pattern] = SourceQuantizedLinear(target, target_scale, plan)
                    del tensor, value, raw, scale, target, target_scale
                    continue
                if tensor.dtype == torch.bfloat16:
                    value = mx.array(tensor.view(torch.uint16).numpy()).view(mx.bfloat16)
                elif tensor.dtype in (torch.float32, torch.float16):
                    value = mx.array(tensor.numpy())
                elif plan is not None and plan.get("plain_fp8"):
                    # Norm vectors are small: preserve Comfy's ordinary BF16 cast.
                    from .quantized_linear import fp8_lut
                    value = fp8_lut(plan["format"])[mx.array(tensor.view(torch.uint8).numpy())].astype(mx.bfloat16)
                else:
                    raise ValueError(f"Unsupported source precision {key}: {tensor.dtype}")
                for item in wanted[key]:
                    if item.to_pattern in loaded:
                        raise ValueError(f"Duplicate mapped tensor {key}")
                    target = item.transform(value) if item.transform else value
                    if target.shape != params[item.to_pattern].shape:
                        raise ValueError(f"{key}: {target.shape} != {params[item.to_pattern].shape}")
                    mx.eval(target)
                    loaded[item.to_pattern] = target
                    del target
                del tensor, value
    if transformer_checkpoint is not None:
        verify_checkpoint(transformer_checkpoint)
    if single_encoder:
        from .single_file import identity
        if identity(root) != encoder_identity:
            raise ValueError("Qwen21 single-file encoder changed while loading")
    if external_vae and inspect(root)['cache_key'] != vae_identity:
        raise ValueError('Qwen21 VAE changed while loading')
    if set(loaded) | set(compressed) != expected:
        raise ValueError(f"Missing {component} weights: {expected-set(loaded)-set(compressed)}")
    model.update(tree_unflatten(list(loaded.items())))
    if compressed:
        from .quantized_linear import install_linears
        install_linears(model, compressed)
    mx.eval(model.parameters())
    return model


@residency.serialized
def encode_text(root, prompts, interrupt=lambda: None):
    from transformers import AutoTokenizer
    from .native.qwen21_text_encoder import Qwen21TextEncoder

    if Path(root).is_file():
        from .single_file import tokenizer_dir
        tokenizer_path = tokenizer_dir()
    else:
        tokenizer_path = Path(root) / "processor"
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
    prefix = tokenizer(SYSTEM_PREFIX, add_special_tokens=False)["input_ids"]
    inputs = []
    for prompt in prompts:
        prompt = prompt if prompt and prompt.strip() else " "
        ids = tokenizer(TEMPLATE.format(prompt), add_special_tokens=False)["input_ids"]
        if ids[:len(prefix)] != prefix:
            raise ValueError("Tokenizer changed Qwen21 system prefix boundary")
        if len(ids) > 2048:
            raise ValueError("Qwen21 lab supports up to 2048 tokens; prompt was not truncated")
        inputs.append(ids)
    encoder = None
    try:
        text_key = residency.source_key(root, 'clip')
        encoder, _ = residency.get('clip', text_key, lambda:
            load_component(root, "text_encoder", Qwen21TextEncoder(), interrupt))
        encoder._interrupt = interrupt
        results = []
        for ids in inputs:
            interrupt()
            hidden = encoder(mx.array([ids], dtype=mx.int32))[:, len(prefix):]
            mx.eval(hidden)
            results.append(hidden)
        if residency.source_key(root, 'clip') != text_key:
            raise ValueError('Qwen21 text encoder changed while encoding')
        return results
    finally:
        del encoder
        release_memory()


@residency.serialized
def generate(root, prompt, negative_prompt, seed, width, height, steps, cfg,
             noise=None, interrupt=lambda: None, progress=lambda step: None,
             conditioning=None, prefix_cache=False, timings=None, diagnostic_eval_group=1,
             turbo_lora_path=None, lora_schedule="auto", lora_sigmas="",
             lora_strength=1., lora_alpha=0., normal_loras=(), transformer_checkpoint=None,
             scheduler_route="comfy_simple", decode_root=None, expected_turbo_sha256=None,
             preview_callback=None, external_sigmas=None, sampler_name="euler"):
    from .native.model.qwen21_transformer.qwen21_transformer import Qwen21Transformer
    from .native.model.qwen21_vae.qwen21_vae import Qwen21VAE

    from ..native_samplers.flow import FlowStep, METHODS, STOCHASTIC
    if sampler_name not in ("euler", "er_sde", "res_multistep", *METHODS):
        raise ValueError(f"Unsupported Qwen21 sampler: {sampler_name}")
    if type(diagnostic_eval_group) is not int or diagnostic_eval_group not in (1, 4):
        raise ValueError("Diagnostic edit evaluation group must be 1 or 4")
    if conditioning is None and diagnostic_eval_group != 1:
        raise ValueError("Evaluation grouping is an edit-sampler-only diagnostic")
    if transformer_checkpoint is not None:
        from .checkpoints import verify_checkpoint
        verify_checkpoint(transformer_checkpoint)
        root, _ = validate_source(root, external_transformer=True)
    else:
        root, _ = validate_source(root)
    from .contract import comfy_simple_sigmas, validate_canvas
    validate_canvas(width, height)
    if external_sigmas is None:
        if scheduler_route in ("simple", "comfy_simple"):
            sigmas = comfy_simple_sigmas(steps)
        else:
            from comfy.model_sampling import ModelSamplingFlux
            from ..native_samplers.schedules import schedule
            sampling = ModelSamplingFlux(SimpleNamespace(sampling_settings={"shift": .69}))
            sigmas = schedule(sampling, scheduler_route, steps)
    else:
        from ..qwen21_sigmas import read_sigmas
        sigmas = np.asarray(read_sigmas(external_sigmas), dtype=np.float32)
        steps = len(sigmas) - 1
        if turbo_lora_path is not None:
            raise ValueError("Qwen21: external sigmas cannot override a fixed Turbo LoRA profile")
    adapter = None
    adapter_verify_s = 0.
    if turbo_lora_path is not None:
        from .turbo import inspect_adapter, adapter_sigmas
        verify_started = time.perf_counter()
        adapter = inspect_adapter(turbo_lora_path, interrupt, alpha_override=lora_alpha)
        if expected_turbo_sha256 is not None and adapter["sha256"] != expected_turbo_sha256:
            raise ValueError("Qwen21 Speed Patch changed after profile selection")
        adapter_verify_s = time.perf_counter()-verify_started
        profile_sigmas, resolved_schedule = adapter_sigmas(adapter, lora_schedule, steps, width, height,
                                                   cfg, negative_prompt, lora_sigmas)
        if scheduler_route in ("simple", "comfy_simple"):
            sigmas = profile_sigmas
        if resolved_schedule != "standard" and conditioning is not None and \
                any(len(c["reference_latents"]) > 3 for c in conditioning):
            raise ValueError("Qwen21 student schedules support at most three reference images")
    elif lora_schedule != "auto" or lora_sigmas.strip() or lora_alpha or lora_strength != 1.:
        raise ValueError("Qwen21 LoRA schedule, sigmas, strength and alpha require a selected LoRA")
    normal_adapters = []
    for entry in normal_loras:
        from .turbo import inspect_adapter
        descriptor = inspect_adapter(entry["path"], interrupt)
        if descriptor["sha256"] != entry["sha256"]:
            raise ValueError("Qwen21 normal LoRA changed since the SDMLX LoRA Loader ran")
        if adapter is not None and descriptor["sha256"] == adapter["sha256"]:
            raise ValueError("The same Turbo LoRA is selected in both the sampler and the normal LoRA stack")
        normal_adapters.append((descriptor, entry["strength_model"]))
    if not 1. <= cfg <= 10.:
        raise ValueError("Qwen21 lab CFG must be 1..10")
    do_cfg = cfg > 1.
    model = vae = encoded = references = caches = None
    timings = {} if timings is None else timings
    timings["diagnostic_eval_group"] = diagnostic_eval_group
    if transformer_checkpoint is not None:
        timings["transformer_checkpoint"] = transformer_checkpoint
    if normal_adapters:
        timings["normal_loras"] = [{"path": d["path"], "sha256": d["sha256"],
                                     "targets": d["target_count"], "strength": strength}
                                    for d, strength in normal_adapters]
    if adapter is not None:
        timings["turbo_adapter"] = {key: adapter[key] for key in
                                    ("path", "profile", "sha256", "rank", "alpha", "target_count")}
        timings["turbo_verify_s"] = adapter_verify_s
        timings["lora_schedule"] = resolved_schedule
        timings["lora_strength"] = lora_strength
        timings["sigmas"] = sigmas.tolist()
    began = time.perf_counter()
    try:
        if conditioning is None:
            if prefix_cache:
                raise ValueError("Prefix-cache switch belongs to the prepared-conditioning sampler")
            started = time.perf_counter()
            encoded = encode_text(root, [prompt, negative_prompt] if do_cfg else [prompt], interrupt)
            timings["text_s"] = time.perf_counter()-started
        else:
            selected = conditioning[:2] if do_cfg else conditioning[:1]
            if len(selected) != (2 if do_cfg else 1):
                raise ValueError("Missing CFG conditioning")
            for c in selected:
                if c.get("family") != "qwen21":
                    raise ValueError("Conditioning and denoiser families must match")
            encoded = [mx.array(c["hidden"]).astype(mx.bfloat16) for c in selected]
            references = [[mx.array(r).astype(mx.bfloat16) for r in c["reference_latents"]] for c in selected]
            caches = [{} for _ in selected] if prefix_cache else [None for _ in selected]
        started = time.perf_counter()
        interrupt()
        schedule_key = resolved_schedule if adapter is not None else None
        model_key = residency.transformer_key(root, transformer_checkpoint, adapter,
                                               lora_strength, schedule_key, normal_adapters)
        def load_resident_transformer():
            if transformer_checkpoint is None:
                result = load_component(root, "transformer", Qwen21Transformer(), interrupt)
            else:
                result = load_component(root, "transformer", Qwen21Transformer(), interrupt,
                                        transformer_checkpoint=transformer_checkpoint)
            timings["dit_load_s"] = time.perf_counter()-started
            if adapter is not None:
                from .turbo import apply_adapter
                applied = time.perf_counter()
                timings["turbo_targets_applied"] = apply_adapter(result, adapter, interrupt,
                                                                  strength=lora_strength)
                timings["turbo_apply_s"] = time.perf_counter()-applied
            for descriptor, strength in normal_adapters:
                from .turbo import apply_adapter
                apply_adapter(result, descriptor, interrupt, strength=strength, role="normal")
            return result
        model, model_hit = residency.get('unet', model_key, load_resident_transformer)
        model._interrupt = interrupt
        timings["dit_model_reused"] = model_hit
        if model_hit:
            timings["dit_load_s"] = time.perf_counter()-started
        if adapter is not None and model_hit:
            timings["turbo_targets_applied"] = adapter["target_count"]
            timings["turbo_apply_s"] = 0.
        timings["dit_resident_parameter_bytes"] = sum(v.nbytes for _, v in tree_flatten(model.parameters()))
        shape = (1, 64, height // 16, width // 16)
        if noise is None:
            # Private keyed stream. Shared explicit noise is mandatory for Torch/MLX parity.
            # MLX 0.31 key() already preserves all 64 seed bits.
            import torch
            noise = torch.randn(shape, generator=torch.Generator(device="cpu").manual_seed(seed),
                                dtype=torch.float32).numpy()
        elif tuple(noise.shape) != shape:
            raise ValueError(f"Explicit noise shape must be {shape}")
        latents = pack_latent(mx.array(noise).astype(mx.float32))
        config = SimpleNamespace(width=width, height=height, scheduler=SimpleNamespace(sigmas=sigmas))
        step_times = []
        mx.eval(latents)
        mx.reset_peak_memory()
        started = time.perf_counter()
        from ..native_samplers.host import noise_sampler
        solver = None
        flow = None
        if sampler_name in ("er_sde", "res_multistep"):
            from comfy.model_sampling import ModelSamplingFlux, CONST
            from ..native_samplers.host import prepare_plan
            from ..native_samplers.mlx import Stepper
            class QwenSampling(ModelSamplingFlux, CONST):
                pass
            sampling = QwenSampling(SimpleNamespace(sampling_settings={"shift": .69}))
            plan = prepare_plan(sampler_name, sigmas, sampling)
            solver = Stepper(plan)
            sigmas = plan["sigmas"]
        elif sampler_name in METHODS:
            flow = FlowStep(sampler_name, sigmas)
        draw_noise = noise_sampler(shape, seed) if sampler_name in (*STOCHASTIC, "er_sde") else None

        def predict(state, index):
            sigma = float(sigmas[index])
            # The original Euler route uses an integer index. Other solvers
            # evaluate the actual sigma (including the ER first-sigma offset).
            time_arg = index if sampler_name == "euler" else sigma
            def branch(n):
                if conditioning is None:
                    return model(time_arg, config, state.astype(mx.bfloat16), encoded[n])
                return model.edit(time_arg, config, state.astype(mx.bfloat16), encoded[n],
                                  references[n], conditioning[n]["image_slots"], caches[n],
                                  eval_group=diagnostic_eval_group)
            velocity = branch(0).astype(mx.float32)
            if do_cfg:
                negative = branch(1).astype(mx.float32)
                velocity = negative + cfg * (velocity - negative)
            return state - sigma * velocity

        for step in range(len(sigmas) - 1):
            step_start = time.perf_counter()
            interrupt()
            if adapter is not None and resolved_schedule == "viggle_9step" and step == 7:
                from .turbo import switch_to_base_tail
                timings["lora_base_tail_start_step_zero_based"] = step
                timings["prefix_cache_reextract_branches"] = switch_to_base_tail(model, adapter["mapping"], caches)
            denoised = predict(latents, step)
            sigma, following = sigmas[step:step+2]
            draw = None
            if draw_noise is not None and following > 0:
                draw = pack_latent(mx.array(draw_noise(float(sigma), float(following))))
            if solver is not None:
                latents = solver.step(step, latents, denoised, noise=draw)
            elif flow is not None:
                latents = flow.step(step, latents, denoised, noise=draw,
                                    predict_next=lambda trial: predict(trial, step+1))
            else:
                derivative = (latents - denoised) / float(sigma)
                latents = latents + float(following - sigma) * derivative
            mx.eval(latents)
            step_times.append(time.perf_counter()-step_start)
            if preview_callback is not None:
                preview_callback(step + 1, unpack_latent(denoised, width, height))
            progress(step + 1)
        timings["sampling_s"] = time.perf_counter()-started
        timings["sampling_peak_mlx_bytes"] = mx.get_peak_memory()
        timings["step_s"] = step_times
        timings["prefix_cache"] = prefix_cache
        if prefix_cache:
            timings["prefix_cache_bytes"] = sum(k.nbytes+v.nbytes for c in caches for k,v in
                                                [layer["kv"] for layer in c["layers"]])
        latent = unpack_latent(latents, width, height)
        mx.eval(latent)
        if transformer_checkpoint is not None:
            verify_checkpoint(transformer_checkpoint)
        elif residency.transformer_key(root, None, adapter, lora_strength, schedule_key, normal_adapters) != model_key:
            raise ValueError('Qwen21 transformer changed during sampling')
        residency.clean_transformer(model, adapter, reset_turbo=(adapter is not None and schedule_key == 'viggle_9step'))
        del model, encoded, latents, references, caches
        model = encoded = references = caches = None
        release_memory()
        started = time.perf_counter()
        interrupt()
        vae = load_component(decode_root or root, "vae", Qwen21VAE(), interrupt)
        # Reference decodes in the VAE's source dtype; keep original FP32 VAE.
        latent_for_decode = latent.astype(vae.post_quant_conv.conv.weight.dtype)
        image = vae.decode(latent_for_decode)
        image = mx.clip(image / 2. + .5, 0., 1.).transpose(0, 2, 3, 1)
        mx.eval(image)
        timings["vae_load_decode_s"] = time.perf_counter()-started
        if not bool(mx.all(mx.isfinite(image)).item()):
            raise FloatingPointError("Qwen21 decoded non-finite RGBA")
        result = np.array(image, dtype=np.float32), np.array(latent.astype(mx.float32))
        timings["sampler_total_s"] = time.perf_counter()-began
        print("Qwen21 sampling: " + json.dumps(timings), flush=True)
        return result
    finally:
        del model, vae, encoded, references, caches
        release_memory()
