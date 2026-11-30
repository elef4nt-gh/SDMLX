"""Structurally validated, unmerged Qwen21 transformer LoRAs. Lab only."""
from pathlib import Path
import hashlib
import json
import math
import re

import mlx.core as mx
from mlx import nn
import numpy as np
from safetensors import safe_open

from .contract import read_header, validate_canvas
from .native.weights.qwen21_weight_mapping import Qwen21WeightMapping


# Retained only for the two already-validated auto-schedule workflows. A hash
# is not an adapter admission rule; new files choose their schedule explicitly.
PROFILES = {
    "viggle-v0.2.1-r256-6step": {
        "sha256": "2a0148f5c73abbed5f97da5ea356e439318aadb281d01fce4af39cdf43728803",
        "bytes": 1359147904, "rank": 256, "alpha": 256, "steps": 6,
        "nodes": (1., .9375, .875, .75, .5, .25), "dynamic_shift": True,
        "extra_targets": ("modulation.1", "time_text_embed.timestep_embedder.linear_1",
                          "time_text_embed.timestep_embedder.linear_2"),
    },
    "pruna-v0.1-8step": {
        "sha256": "f0865d68b02511a3a0ed232d9d1aa99cac3a94166f574b38bcbab1a7a297bb15",
        "bytes": 335606104, "rank": 64, "alpha": 128, "steps": 8,
        "nodes": (1., 14/15, 6/7, 10/13, 2/3, 6/11, .4, 2/9),
        "dynamic_shift": False, "extra_targets": (),
    },
}

SCHEDULES = ("auto", "standard", "viggle_6step", "viggle_9step", "pruna_8step",
             "custom_dynamic", "custom_fixed")
VIGGLE_9STEP_NODES = (1., .9583, .9167, .875, .75, .5, .25, 1/6, 1/12)
_SIDES = ("A", "B")
_SUFFIXES = {side: f".lora_{side}.weight" for side in _SIDES}
_SOURCE_SUFFIXES = ((".lora_A.default.weight", "A"),
                    (".lora_B.default.weight", "B"),
                    (".lora_A.weight", "A"), (".lora_B.weight", "B"),
                    (".lora_down.weight", "A"), (".lora_up.weight", "B"),
                    (".lora.down.weight", "A"), (".lora.up.weight", "B"))
_MATRIX_DTYPES = {"F16": mx.float16, "BF16": mx.bfloat16, "F32": mx.float32}


def target_names(profile):
    return {f"transformer_blocks.{i}.{name}" for i in range(32) for name in
            ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
             "img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out")} | set(profile["extra_targets"])


def linear_target_mapping():
    """The complete native Linear surface, excluding mapped norm vectors."""
    linears = {"img_in", "proj_out", "modulation.1", "norm_out.linear",
               "txt_in.in_layer", "txt_in.out_layer",
               "time_text_embed.timestep_embedder.linear_1",
               "time_text_embed.timestep_embedder.linear_2"}
    linears |= target_names({"extra_targets": ()})
    mapping = {m.from_pattern[0].removesuffix(".weight"): m.to_pattern.removesuffix(".weight")
               for m in Qwen21WeightMapping.get_transformer_mapping()}
    if not linears <= mapping.keys():
        raise ValueError("Native Qwen21 Linear mapping is incomplete")
    return {name: mapping[name] for name in linears}


def student_sigmas(profile_name, steps, width, height, cfg, negative_prompt):
    profile = PROFILES[profile_name]
    validate_canvas(width, height)
    if steps != profile["steps"] or cfg != 1. or negative_prompt.strip():
        raise ValueError(f"{profile_name} requires steps={profile['steps']}, CFG=1 and an empty negative prompt")
    sigmas = np.asarray(profile["nodes"], dtype=np.float32)
    if profile["dynamic_shift"]:
        mu = .5 + ((width//16)*(height//16)-256)*.4/(8192-256)
        sigmas = math.exp(mu)/(math.exp(mu)+(1./sigmas-1.))
    # Neither student uses the standard model's terminal-.02 stretch.
    return np.concatenate((sigmas, [0.])).astype(np.float32)


def adapter_sigmas(descriptor, schedule, steps, width, height, cfg, negative_prompt,
                   raw_nodes=""):
    """Sampling is an explicit contract, independent from LoRA tensor layout."""
    if schedule not in SCHEDULES:
        raise ValueError(f"Unknown Qwen21 LoRA schedule: {schedule}")
    if schedule == "auto":
        profile = descriptor.get("profile")
        if profile is None:
            raise ValueError("This Qwen21 LoRA has no validated auto schedule; select standard, "
                             "viggle_6step, viggle_9step, pruna_8step, custom_dynamic or custom_fixed explicitly")
        return student_sigmas(profile, steps, width, height, cfg, negative_prompt), profile
    if schedule == "standard":
        from .contract import sigmas_for
        if raw_nodes.strip():
            raise ValueError("Raw sigma nodes are only used with a custom LoRA schedule")
        return sigmas_for(steps, width, height), schedule
    if schedule in ("viggle_6step", "pruna_8step"):
        if raw_nodes.strip():
            raise ValueError("Raw sigma nodes are only used with a custom LoRA schedule")
        profile = "viggle-v0.2.1-r256-6step" if schedule == "viggle_6step" else "pruna-v0.1-8step"
        return student_sigmas(profile, steps, width, height, cfg, negative_prompt), schedule
    if schedule == "viggle_9step":
        validate_canvas(width, height)
        if raw_nodes.strip() or steps != 9 or cfg != 1. or negative_prompt.strip():
            raise ValueError("Viggle mixed 9-step requires steps=9, CFG=1, an empty negative prompt "
                             "and no custom sigma nodes")
        sigmas = np.asarray(VIGGLE_9STEP_NODES, dtype=np.float32)
        mu = .5 + ((width//16)*(height//16)-256)*.4/(8192-256)
        sigmas = math.exp(mu)/(math.exp(mu)+(1./sigmas-1.))
        return np.concatenate((sigmas, [0.])).astype(np.float32), schedule
    validate_canvas(width, height)
    if cfg != 1. or negative_prompt.strip():
        raise ValueError("Custom Qwen21 student schedule requires CFG=1 and an empty negative prompt")
    try:
        nodes = np.asarray([float(part.strip()) for part in raw_nodes.split(",")], dtype=np.float32)
    except ValueError as exc:
        raise ValueError("Custom LoRA sigmas must be comma-separated raw numbers") from exc
    if len(nodes) != steps or not np.all(np.isfinite(nodes)) or not np.all(nodes > 0.) or \
            not np.all(nodes <= 1.) or not np.isclose(nodes[0], 1.) or \
            not np.all(np.diff(nodes) < 0.):
        raise ValueError("Custom LoRA sigmas require exactly steps descending nodes in (0,1], starting at 1")
    if schedule == "custom_dynamic":
        mu = .5 + ((width//16)*(height//16)-256)*.4/(8192-256)
        nodes = math.exp(mu)/(math.exp(mu)+(1./nodes-1.))
    return np.concatenate((nodes, [0.])).astype(np.float32), schedule


def _pattern_value(patterns, name, fallback):
    """Match PEFT's ordered suffix-pattern selection for rank/alpha."""
    for pattern, value in patterns.items():
        if len(pattern) > 256:
            raise ValueError("LoRA rank/alpha pattern is too long")
        try:
            if re.match(rf"(.*\.)?({pattern})$", name):
                return value
        except re.error as exc:
            raise ValueError(f"Invalid LoRA rank/alpha pattern: {pattern}") from exc
    return fallback


def _positive_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or \
            not math.isfinite(value) or value <= 0:
        raise ValueError(f"Qwen21 LoRA {label} must be a positive finite number")
    return value


def _source_target(key):
    for prefix in ("diffusion_model.", "transformer."):
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def inspect_adapter(path, interrupt=lambda: None, alpha_override=0.):
    """Validate and normalize plain Qwen21 transformer A/B LoRAs."""
    path = Path(path).expanduser().resolve(strict=True)
    if alpha_override:
        _positive_number(alpha_override, "alpha override")
    tensors = read_header(path)
    if not tensors:
        raise ValueError("Qwen21 LoRA contains no tensors")
    allowed = linear_target_mapping()
    pairs, alpha_keys = {}, {}
    for key, header in tensors.items():
        local = _source_target(key)
        if local.endswith(".alpha"):
            source = local[:-len(".alpha")]
            if source in alpha_keys:
                raise ValueError(f"Qwen21 LoRA has duplicate alpha for {source}")
            if header["dtype"] not in _MATRIX_DTYPES or header["shape"] not in ([], [1]):
                raise ValueError(f"Qwen21 LoRA alpha must be a finite scalar: {key}")
            alpha_keys[source] = key
            continue
        suffix, side = next(((suffix, side) for suffix, side in _SOURCE_SUFFIXES
                             if local.endswith(suffix)), (None, None))
        if suffix is None:
            raise ValueError(f"Qwen21 LoRA contains an unsupported tensor: {key}")
        source = local[:-len(suffix)]
        if source not in allowed and not source.endswith(".img_mlp.gate_up"):
            raise ValueError(f"Qwen21 LoRA target is not in the native transformer mapping: {source}")
        if header["dtype"] not in _MATRIX_DTYPES or len(header["shape"]) != 2:
            raise ValueError(f"Qwen21 LoRA requires F16/BF16/F32 matrix A/B tensors: {key}")
        if side in pairs.setdefault(source, {}):
            raise ValueError(f"Qwen21 LoRA has duplicate {side} tensor for {source}")
        pairs[source][side] = key
    if not pairs or any(set(pair) != set(_SIDES) for pair in pairs.values()):
        raise ValueError("Qwen21 LoRA has incomplete A/B target pairs")
    if set(alpha_keys) - set(pairs):
        raise ValueError("Qwen21 LoRA has alpha without an A/B target pair")
    ranks, mapping, sources = {}, {}, {}
    for source, pair in pairs.items():
        a_header, b_header = tensors[pair["A"]], tensors[pair["B"]]
        a, b = a_header["shape"], b_header["shape"]
        if a_header["dtype"] != b_header["dtype"]:
            raise ValueError(f"Qwen21 LoRA A/B precision disagrees at {source}")
        if min(*a, *b) <= 0 or a[0] != b[1]:
            raise ValueError(f"Qwen21 LoRA A/B dimensions disagree at {source}")
        ranks[source] = a[0]
        if source.endswith(".img_mlp.gate_up"):
            if b[0] % 2:
                raise ValueError(f"Qwen21 LoRA fused gate_up has odd output rows at {source}")
            half = b[0] // 2
            targets = ((source[:-len("gate_up")]+"gate_layer", (0, half)),
                       (source[:-len("gate_up")]+"proj", (half, b[0])))
        else:
            targets = ((source, None),)
        for target, rows in targets:
            if target not in allowed or target in mapping:
                raise ValueError(f"Qwen21 LoRA target is unsupported or duplicated: {target}")
            mapping[target] = allowed[target]
            sources[target] = {"A": pair["A"], "B": pair["B"],
                               "rows": rows, "source": source,
                               "dtype": a_header["dtype"]}
    with safe_open(path, framework="pt", device="cpu") as f:
        raw_metadata = (f.metadata() or {}).get("lora_adapter_metadata")
    try:
        metadata = json.loads(raw_metadata) if raw_metadata else {}
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid Qwen21 LoRA PEFT metadata") from exc
    if not isinstance(metadata, dict):
        raise ValueError("Invalid Qwen21 LoRA PEFT metadata")
    if metadata:
        for key, expected_value in {"peft_type": "LORA", "bias": "none"}.items():
            if metadata.get("transformer."+key) != expected_value:
                raise ValueError(f"Unsupported Qwen21 LoRA PEFT setting: {key}")
        for key in ("use_dora", "use_alora", "use_qalora", "lora_bias", "fan_in_fan_out"):
            if metadata.get("transformer."+key, False):
                raise ValueError(f"Unsupported Qwen21 LoRA PEFT variant: {key}")
        rank_patterns = metadata.get("transformer.rank_pattern", {})
        alpha_patterns = metadata.get("transformer.alpha_pattern", {})
        if not isinstance(rank_patterns, dict) or not isinstance(alpha_patterns, dict):
            raise ValueError("Invalid Qwen21 LoRA rank/alpha patterns")
        base_rank = metadata.get("transformer.r")
        base_alpha = metadata.get("transformer.lora_alpha")
        _positive_number(base_rank, "metadata rank")
        _positive_number(base_alpha, "metadata alpha")
        if int(base_rank) != base_rank:
            raise ValueError("Qwen21 LoRA metadata rank must be an integer")
        dropout = metadata.get("transformer.lora_dropout", 0.)
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or \
                not 0. <= dropout < 1.:
            raise ValueError("Invalid Qwen21 LoRA dropout metadata")
    else:
        rank_patterns = alpha_patterns = {}
        base_rank = base_alpha = None
    file_alphas = {}
    if alpha_keys:
        with safe_open(path, framework="pt", device="cpu") as f:
            for name, key in alpha_keys.items():
                value = f.get_tensor(key).item()
                file_alphas[name] = _positive_number(value, f"alpha at {name}")
    source_scales, effective_alphas = {}, {}
    for name, rank in ranks.items():
        if metadata and _pattern_value(rank_patterns, name, base_rank) != rank:
            raise ValueError(f"Qwen21 LoRA metadata rank disagrees with A/B tensors at {name}")
        alpha = alpha_override or file_alphas.get(name)
        if alpha is None and metadata:
            alpha = _pattern_value(alpha_patterns, name, base_alpha)
        if alpha is None:
            # Comfy uses scale 1 when the file supplies no alpha.
            alpha = rank
        _positive_number(alpha, f"alpha at {name}")
        effective_alphas[name] = float(alpha)
        source_scales[name] = float(alpha)/(math.sqrt(rank) if metadata.get("transformer.use_rslora", False) else rank)
    scales = {target: source_scales[spec["source"]] for target, spec in sources.items()}
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8*1024*1024):
            interrupt()
            digest.update(chunk)
    profile_name = next((name for name, p in PROFILES.items() if p["sha256"] == digest.hexdigest()), None)
    if profile_name is not None and (set(mapping) != target_names(PROFILES[profile_name]) or
                                     path.stat().st_size != PROFILES[profile_name]["bytes"]):
        raise ValueError("Pinned Qwen21 adapter content has inconsistent target coverage")
    unique_ranks = set(ranks.values())
    unique_alphas = set(effective_alphas.values())
    stat = path.stat()
    return {"path": str(path), "profile": profile_name, "sha256": digest.hexdigest(),
            "rank": next(iter(unique_ranks)) if len(unique_ranks) == 1 else None,
            "alpha": next(iter(unique_alphas)) if len(unique_alphas) == 1 else None,
            "target_count": len(mapping), "mapping": mapping, "sources": sources,
            "raw_keys": tuple(tensors), "alpha_keys": tuple(alpha_keys.values()),
            "scales": scales, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


class AdapterBranch(nn.Module):
    def __init__(self, a, b, scale):
        super().__init__()
        self.a, self.b, self.scale = a, b, scale


class UnmergedLinear(nn.Module):
    """PEFT vanilla LoRA operation order, with immutable base and source-dtype A/B."""
    def __init__(self, base, a, b, scale, role="turbo"):
        super().__init__()
        from .quantized_linear import SourceQuantizedLinear
        if not (isinstance(base, nn.Linear) and not isinstance(base, nn.QuantizedLinear)) and \
                not isinstance(base, SourceQuantizedLinear):
            raise ValueError("Student adapter requires a clean dense or source-format Linear")
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1] or \
                (b.shape[0], a.shape[1]) != base.weight.shape:
            raise ValueError("Adapter A/B dimensions do not match base Linear")
        self.base, self.a, self.b, self.scale = base, a, b, scale
        self.enabled = True
        self.role = role
        self.extra_adapters = []

    def __call__(self, x):
        result = self.base(x)
        output_dtype = result.dtype
        if self.enabled:
            x = x.astype(self.a.dtype)
            result = result + ((x @ self.a.T) @ self.b.T) * self.scale
        for branch in self.extra_adapters:
            x = x.astype(branch.a.dtype)
            result = result + ((x @ branch.a.T) @ branch.b.T) * branch.scale
        return result.astype(output_dtype)


def _parent(model, path):
    parts = path.split(".")
    for part in parts[:-1]:
        model = model[int(part)] if part.isdigit() else getattr(model, part)
    return model, parts[-1]


def bind_adapters(model, weights, mapping, scale, interrupt=lambda: None, role="turbo"):
    """Validate every pair before mutation. No surviving global adapter/cache state."""
    replacements = []
    expected = {f"transformer.{source}.lora_{side}.weight" for source in mapping for side in ("A", "B")}
    if set(weights) != expected:
        raise ValueError("Adapter tensor coverage does not match the declared mapping")
    for source, target in sorted(mapping.items()):
        interrupt()
        parent, leaf = _parent(model, target)
        base = parent[int(leaf)] if leaf.isdigit() else getattr(parent, leaf)
        target_scale = scale[source] if isinstance(scale, dict) else scale
        clean_base = base.base if isinstance(base, UnmergedLinear) else base
        wrapper = UnmergedLinear(clean_base, weights[f"transformer.{source}.lora_A.weight"],
                                 weights[f"transformer.{source}.lora_B.weight"], target_scale, role)
        mx.eval(wrapper.a, wrapper.b)
        if isinstance(base, UnmergedLinear):
            if role != "normal":
                raise ValueError("Turbo must be attached before the normal LoRA stack")
            # Copy the wrapper before appending: a later shape error leaves the
            # entire existing model/stack untouched.
            combined = UnmergedLinear(base.base, base.a, base.b, base.scale, base.role)
            combined.enabled = base.enabled
            combined.extra_adapters = [*base.extra_adapters,
                                       AdapterBranch(wrapper.a, wrapper.b, wrapper.scale)]
            wrapper = combined
        replacements.append((parent, leaf, wrapper))
    for parent, leaf, wrapper in replacements:
        if leaf.isdigit():
            parent[int(leaf)] = wrapper
        else:
            setattr(parent, leaf, wrapper)
    return len(replacements)


def load_adapter_weights(descriptor, interrupt=lambda: None):
    """Load only declared A/B matrices into native targets, including fused halves."""
    path = Path(descriptor["path"])
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (descriptor["size"], descriptor["mtime_ns"]):
        raise ValueError("Qwen21 LoRA changed after header validation")
    interrupt()
    raw = mx.load(str(path))
    if set(raw) != set(descriptor["raw_keys"]):
        raise ValueError("Qwen21 LoRA tensor coverage changed")
    weights = {}
    for target, spec in descriptor["sources"].items():
        a, b = raw[spec["A"]], raw[spec["B"]]
        if a.dtype != _MATRIX_DTYPES[spec["dtype"]] or b.dtype != a.dtype:
            raise ValueError("Qwen21 LoRA source precision changed")
        if spec["rows"] is not None:
            b = b[slice(*spec["rows"])]
        weights[f"transformer.{target}.lora_A.weight"] = a
        weights[f"transformer.{target}.lora_B.weight"] = b
    return weights


def apply_adapter(model, descriptor, interrupt=lambda: None, strength=1., role="turbo"):
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or \
            not math.isfinite(strength):
        raise ValueError("Qwen21 LoRA strength must be finite")
    weights = load_adapter_weights(descriptor, interrupt)
    scales = {name: scale*strength for name, scale in descriptor["scales"].items()}
    return bind_adapters(model, weights, descriptor["mapping"], scales, interrupt, role=role)


def switch_to_base_tail(model, mapping, caches=None):
    """Disable Turbo, retain normal adapters, and invalidate the old prefix KV."""
    wrappers = []
    for target in mapping.values():
        parent, leaf = _parent(model, target)
        wrapper = parent[int(leaf)] if leaf.isdigit() else getattr(parent, leaf)
        if not isinstance(wrapper, UnmergedLinear) or not wrapper.enabled or wrapper.role != "turbo":
            raise ValueError(f"Viggle base-tail target is not an active unmerged LoRA: {target}")
        wrappers.append(wrapper)
    for wrapper in wrappers:
        wrapper.enabled = False
    cleared = 0
    for cache in caches or ():
        if cache is not None:
            cache.clear()
            cleared += 1
    return cleared
