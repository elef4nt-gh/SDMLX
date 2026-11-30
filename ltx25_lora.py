"""Ordinary LTX25 Lab LoRAs; no Comfy/MLX import at contract inspection time."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re

from .ltx2_contract import (
    NORMAL_LORA_KINDS, _read_safetensors_header, inspect_ltx2_lora,
)

CONTRACT = "ltx25-standard-lora-q8-v1"


def file_identity(path):
    stat = Path(path).stat()
    return {key: getattr(stat, "st_" + key) for key in
            ("dev", "ino", "size", "mtime_ns", "ctime_ns")}


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def inspect_lora(path, model_dir):
    path, root = Path(path).expanduser().resolve(), Path(model_dir)
    before = file_identity(path)
    metadata, tensors = _read_safetensors_header(path)
    if any(key.startswith("tass_") for key in metadata):
        raise ValueError("LTX-2.5: TASS/Best-FaceID reference conditioning is not implemented for this model version.")
    # Bounds alone are insufficient: ensure the low-rank payload can actually
    # be read with its declared shape/dtype, without overlap or hidden holes.
    cursor = 0
    item_sizes = {"F16": 2, "BF16": 2, "F32": 4, "F64": 8}
    for key, spec in sorted(tensors.items(), key=lambda item: item[1]["data_offsets"][0]):
        start, end = spec["data_offsets"]
        if start != cursor or end-start != math.prod(spec["shape"]) * item_sizes.get(spec["dtype"].upper(), 0):
            raise ValueError(f"LTX-2.5 LoRA invalid tensor byte layout: {key}")
        cursor = end
    if not tensors or cursor + next(iter(tensors.values()))["data_start"] != before["size"]:
        raise ValueError("LTX-2.5 LoRA has an incomplete or trailing tensor payload.")
    adapter_type = " ".join(metadata.get(k, "").lower() for k in
                            ("adapter_type", "training_type", "lora_type"))
    if any(word in adapter_type for word in ("distill", "dmd", "turbo", "ic-lora", "ic_lora", "id-lora", "id_lora")) or re.search(
        r"(?:^|[-_. ])(?:dmd|distill(?:ed|ation)?|turbo)(?:$|[-_. 0-9])", path.stem, re.I
    ):
        raise ValueError("LTX-2.5: DMD/Turbo/IC/ID adapters are not ordinary model LoRAs.")
    result = inspect_ltx2_lora(path, transformer_path=root / "transformer-distilled.safetensors",
                              connector_path=root / "connector.safetensors", quantization_bits=8)
    # Official 2.5 distillation signature, even if the downloaded file was renamed.
    if metadata.get("model_version", "").startswith("2.5") and metadata.get("lora_rank") == "450" and metadata.get("lora_alpha") == "450" and result["pair_count"] == 1660:
        raise ValueError("LTX-2.5 distilled base cannot accept the official DMD delta again.")
    if result["kind"] not in NORMAL_LORA_KINDS:
        raise ValueError(f"LTX-2.5 specialized adapter {result['kind']} requires its own execution contract.")
    sha = digest(path)
    if before != file_identity(path):
        raise ValueError("LTX-2.5 LoRA changed during inspection; select it again.")
    return {**result, "adapter_contract": CONTRACT, "sha256": sha,
            "file_identity": before, "target_model_version": "2.5"}


def append_lora(model, path, strength):
    from .ltx25_lab import inspect_package
    from .ltx25_community import PROFILE, WORKFLOW_PROFILE
    if model.get("model_version") != "2.5" or model.get("pipeline_contract") not in {"ltx25_lab_native_distilled", PROFILE, WORKFLOW_PROFILE} or model.get("runtime_dmd"):
        raise ValueError("LTX-2.5 LoRA requires the native Distilled Lab model handle.")
    strength = float(strength)
    if not math.isfinite(strength):
        raise ValueError("LTX-2.5 LoRA strength must be finite.")
    if strength == 0:
        return model
    root = inspect_package(model["model_dir"])
    entry = inspect_lora(path, root)
    entries = list(model.get("loras") or [])
    if any(item["path"] == entry["path"] for item in entries):
        raise ValueError(f"LTX-2.5 LoRA is already attached: {entry['path']}")
    return {**model, "loras": [*entries, {**entry, "strength": strength}]}


def validate_entries(entries, *, verify_hash=False):
    result = []
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("adapter_contract") != CONTRACT or entry.get("kind") not in NORMAL_LORA_KINDS:
            raise ValueError("LTX-2.5 requires inspected ordinary LoRA descriptors.")
        strength = float(entry.get("strength", float("nan")))
        if not math.isfinite(strength) or strength == 0:
            raise ValueError("LTX-2.5 attached LoRA strength must be finite and nonzero.")
        if file_identity(entry["path"]) != entry["file_identity"] or (verify_hash and digest(entry["path"]) != entry["sha256"]):
            raise ValueError(f"LTX-2.5 LoRA changed after inspection; reload the LoRA node: {entry['path']}")
        result.append(dict(entry))
    return result


def configure_runtime_loras(pipeline, entries):
    """Use generic stateless fusion, never the 2.3 Gemma/runtime setup."""
    if not entries:
        return
    from .ltx2_runtime import fuse_ltx2_component_loras
    validate_entries(entries, verify_hash=True)
    # Recheck target coverage at the isolated worker boundary too.
    for entry in entries:
        checked = inspect_ltx2_lora(entry["path"],
            transformer_path=pipeline.model_dir / "transformer-distilled.safetensors",
            connector_path=pipeline.model_dir / "connector.safetensors", quantization_bits=8)
        if checked["mapped_target_count"] != entry["mapped_target_count"]:
            raise ValueError("LTX-2.5 LoRA target plan changed.")
    pending = [(item["path"], item["strength"]) for item in entries]
    transformer = any(e["component_pair_counts"].get("transformer") for e in entries)
    if transformer:
        pipeline._pending_loras = pending
        pipeline._fuse_pending_loras = lambda weights, active: fuse_ltx2_component_loras(weights, active, "transformer")
    if any(e["component_pair_counts"].get("connector") for e in entries):
        encoder = pipeline.prompt_encoder
        native_load = encoder.load
        def load():
            fresh = encoder._feature_extractor is None
            native_load()  # Native Gemma4 + projections + checkpoint RoPE precision.
            if fresh:
                import mlx.core as mx
                from mlx.utils import tree_flatten
                connector = encoder._feature_extractor.connector
                weights = dict(tree_flatten(connector.parameters()))
                fused = fuse_ltx2_component_loras(weights, pending, "connector")
                connector.load_weights(list(fused.items()))
                mx.eval(connector.parameters())
        encoder.load = load
    print(f"LTX25 LoRA: {len(entries)} adapter(s), "
          f"{sum(e['mapped_target_count'] for e in entries)} targets; shared across both stages", flush=True)
