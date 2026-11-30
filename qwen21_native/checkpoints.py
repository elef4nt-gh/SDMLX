"""Structural Qwen21 checkpoint admission; no filename/model allowlist."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json

from .contract import read_header, WeightTarget
from .native.weights.qwen21_weight_mapping import Qwen21WeightMapping
from .quantization import DENSE, validate_layout, read_quantization

SOURCE_MODEL = "source_directory"
PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.", "")


def transformer_shapes():
    """Pinned 7B reference geometry, without allocating random model weights."""
    shapes = {
        "img_in.weight": (4096, 64), "proj_out.weight": (64, 4096),
        "modulation.1.weight": (16384, 4096), "norm_out.linear.weight": (4096, 4096),
        "txt_in.text_norm.weight": (4096,), "txt_in.in_layer.weight": (4096, 4096),
        "txt_in.out_layer.weight": (4096, 4096),
        "time_text_embed.timestep_embedder.linear_1.weight": (4096, 256),
        "time_text_embed.timestep_embedder.linear_2.weight": (4096, 4096),
    }
    for i in range(32):
        p = f"transformer_blocks.{i}."
        for name in ("to_q", "to_k", "to_v", "to_out.0"):
            shapes[p + f"attn.{name}.weight"] = (4096, 4096)
        for name in ("norm_q", "norm_k"):
            shapes[p + f"attn.{name}.weight"] = (128,)
        for name in ("gate_layer", "proj"):
            shapes[p + f"img_mlp.{name}.weight"] = (12288, 4096)
        shapes[p + "img_mlp.out.weight"] = (4096, 12288)
    return shapes


def checkpoint_mapping(header, quantization=None):
    """Validate every tensor and resolve Comfy gate-first rows to native targets."""
    validate_layout(header)
    quantization = quantization or {}
    sidecars = {key for plan in quantization.values() for key in plan["sidecars"]}
    prefixes = [p for p in PREFIXES if p + "img_in.weight" in header]
    if len(prefixes) != 1:
        raise ValueError("Not an unambiguous Qwen Image 2.1 diffusion checkpoint")
    prefix = prefixes[0]
    if any(not k.startswith(prefix) for k in header):
        raise ValueError("Mixed checkpoint prefixes or bundled non-transformer tensors")
    shapes = transformer_shapes()
    native = {m.from_pattern[0]: m.to_pattern
              for m in Qwen21WeightMapping.get_transformer_mapping()}
    covered, mapping = set(), []
    for key, info in header.items():
        if key in sidecars:
            continue
        name = key[len(prefix):]
        if info["dtype"] not in DENSE and key not in quantization:
            raise ValueError(f"Unsupported/unannotated Qwen21 precision {info['dtype']}: {key}")
        shape = tuple(info["shape"])
        if name.endswith(".img_mlp.gate_up.weight"):
            targets = [name.replace("gate_up.weight", part + ".weight")
                       for part in ("gate_layer", "proj")]
            expected = shapes.get(targets[0])
            if expected is None or shape != (2 * expected[0], expected[1]):
                raise ValueError(f"Unsupported Qwen21 fused MLP shape: {key} {shape}")
            rows = expected[0]
            entries = [(target, lambda x, a=j*rows, b=(j+1)*rows: x[a:b])
                       for j, target in enumerate(targets)]
        else:
            if name not in shapes or shape != shapes[name]:
                raise ValueError(f"Unsupported Qwen21 tensor/shape: {key} {shape}")
            entries = [(name, None)]
        for target, transform in entries:
            if target in covered:
                raise ValueError(f"Duplicate Qwen21 target (fused and separate?): {target}")
            covered.add(target)
            mapping.append(WeightTarget(native[target], [key], transform))
    if covered != set(shapes):
        raise ValueError(f"Incomplete Qwen21 checkpoint: {len(set(shapes)-covered)} missing weights")
    return mapping


def file_identity(path):
    path = Path(path).expanduser().resolve(strict=True)
    st = path.stat()
    return str(path), st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino


def inspect_checkpoint(path):
    identity = file_identity(path)
    header = read_header(identity[0])
    quantization = read_quantization(identity[0], header)
    mapping = checkpoint_mapping(header, quantization)
    if file_identity(path) != identity:
        raise ValueError("Qwen21 checkpoint changed during inspection; retry after copying completes")
    result = {"path": identity[0], "file_identity": list(identity),
            "header_sha256": hashlib.sha256(json.dumps(header, sort_keys=True).encode()).hexdigest(),
            "tensor_count": len(header), "native_targets": len(mapping),
            "dtypes": sorted({v["dtype"] for v in header.values()})}
    if quantization:
        result["quantization"] = quantization
    return result


@lru_cache(maxsize=512)
def _compatible(identity):
    try:
        inspect_checkpoint(identity[0])
        return True
    except (ValueError, OSError, KeyError, TypeError, OverflowError):
        return False


def diffusion_model_names():
    import folder_paths
    names = []
    for name in folder_paths.get_filename_list("diffusion_models"):
        if not name.lower().endswith(".safetensors"):
            continue
        try:
            path = folder_paths.get_full_path_or_raise("diffusion_models", name)
            if _compatible(file_identity(path)):
                names.append(name)
        except OSError:
            continue
    return [SOURCE_MODEL] + sorted(names)


def resolve_checkpoint(name):
    if name == SOURCE_MODEL:
        return None
    import folder_paths
    return inspect_checkpoint(folder_paths.get_full_path_or_raise("diffusion_models", name))


def verify_checkpoint(descriptor):
    current = inspect_checkpoint(descriptor["path"])
    if current != descriptor:
        raise ValueError("Qwen21 diffusion checkpoint changed since Loader ran; execute Loader again")
    return current
