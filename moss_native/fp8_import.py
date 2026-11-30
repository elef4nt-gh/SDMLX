"""Import Comfy E4M3FN, INT8 ConvRot and packed W6A8 into a dense MOSS package."""
from dataclasses import dataclass
import json
import shutil
import struct

import numpy as np
from safetensors import safe_open

from .contract import Config, TRANSFORMER_PREFIXES, admit_transformer
from .tensor_io import TensorFile, fp8, regular_hadamard

_CHUNK_BYTES = 1024 * 1024


def _descriptor(source, key):
    entry = source.header.get(key, {})
    shape = entry.get("shape", [])
    if entry.get("dtype") != "U8" or len(shape) != 1 or not 0 < shape[0] <= 4096:
        raise ValueError(f"Unsupported MOSS descriptor: {key}")
    return json.loads(source.raw(key).tobytes())


def _metadata_layers(source):
    with safe_open(str(source.path), framework="np") as handle:
        metadata = handle.metadata() or {}
    if "_quantization_metadata" not in metadata:
        return {}
    table = json.loads(metadata["_quantization_metadata"])
    if not isinstance(table, dict) or not isinstance(table.get("layers"), dict):
        raise ValueError("Invalid MOSS quantization layer table")
    return table["layers"]


def _convrot_group(descriptor, key, columns):
    allowed = {"format", "convrot", "convrot_groupsize", "params", "per_row", "orig_dtype"}
    if (not isinstance(descriptor, dict) or descriptor.keys() - allowed
            or descriptor.get("format") != "int8_tensorwise"
            or descriptor.get("per_row", True) is not True):
        raise ValueError(f"Unsupported MOSS INT8 descriptor at {key}: {descriptor!r}")
    params = descriptor.get("params", {})
    if not isinstance(params, dict) or params.keys() - {"convrot", "convrot_groupsize"}:
        raise ValueError(f"Unsupported MOSS INT8 descriptor parameters at {key}: {params!r}")
    if descriptor.get("convrot", params.get("convrot")) is not True:
        raise ValueError(f"Expected ConvRot in MOSS INT8 descriptor: {key}")
    size = descriptor.get("convrot_groupsize", params.get("convrot_groupsize", 256))
    return _rotation_size(size, columns, key)


def _rotation_size(size, columns, key):
    if type(size) is not int or not 4 <= size <= columns or columns % size:
        raise ValueError(f"Invalid ConvRot group size {size!r} for {columns} columns in MOSS descriptor: {key}")
    power_of_four = 4
    while power_of_four < size:
        power_of_four *= 4
    if power_of_four != size:
        raise ValueError(f"Invalid ConvRot group size {size!r} for {columns} columns in MOSS descriptor: {key}")
    return size


@dataclass(frozen=True)
class _W6Layout:
    columns: int
    group: int
    rotation: int


def _w6_layout(descriptor, key, packed, relative, channel):
    if not isinstance(descriptor, dict) or descriptor.get("format") != "w6a8_int8":
        raise ValueError(f"Conflicting MOSS W6A8 descriptor: {key}")
    params = descriptor.get("params", {})
    fields = {"group_size", "convrot_groupsize"}
    if (descriptor.keys() - (fields | {"format", "params", "orig_dtype"})
            or not isinstance(params, dict) or params.keys() - fields):
        raise ValueError(f"Unsupported MOSS W6A8 descriptor: {key}")
    group = descriptor.get("group_size", params.get("group_size", 16))
    rows, packed_width = packed["shape"]
    columns, remainder = divmod(packed_width * 4, 3)
    if (packed["dtype"] != "I8" or remainder or columns % 32 or type(group) is not int
            or group < 16 or group % 16 or columns % group):
        raise ValueError(f"Invalid MOSS W6A8 packed width or group size: {key}")
    rotation = _rotation_size(descriptor.get("convrot_groupsize", params.get("convrot_groupsize", 256)), columns, key)
    if (relative.get("dtype") not in {"F8_E4M3", "U8"} or relative.get("shape") != [rows, columns // group]
            or channel.get("dtype") != "F32" or channel.get("shape") != [rows]):
        raise ValueError(f"Invalid MOSS W6A8 group or channel scales: {key}")
    return _W6Layout(columns, group, rotation)


def _import_plan(source, config):
    tensors = source.header
    consumed = set()
    scales = {}
    groups = {}
    w6 = {}
    central = _metadata_layers(source)
    # Comfy checkpoints can store metadata relative to the transformer root
    # even when model weights and their scales use a state-dict wrapper.
    prefix = next((p for p in TRANSFORMER_PREFIXES if p + "video_embedder.weight" in tensors), None)
    if prefix is None:
        raise ValueError("Missing MOSS video_embedder.weight")
    namespaces = tuple(dict.fromkeys((prefix, "")))
    attention = [ns + f"layers.{i}.comfy_attention.config"
                 for i in range(config.num_layers) for ns in namespaces]
    for key in attention:
        if key in tensors:
            if _descriptor(source, key) != {"attention": "comfy_kitchen_int8"}:
                raise ValueError(f"Unsupported MOSS attention descriptor: {key}")
            consumed.add(key)
    for key, entry in tensors.items():
        dtype = entry["dtype"]
        if dtype not in {"F8_E4M3", "I8"}:
            continue
        if not key.endswith(".weight"):
            continue  # A declared W6A8 scale can itself have quantized storage.
        if len(entry["shape"]) != 2:
            raise ValueError(f"Unsupported quantized MOSS tensor: {key}")
        stem = key.removesuffix(".weight")
        desc, scale = stem + ".comfy_quant", stem + ".weight_scale"
        descriptors = []
        relative = stem.removeprefix(prefix)
        for ns in namespaces:
            layer = ns + relative
            inline = layer + ".comfy_quant"
            if inline in tensors:
                descriptors.append(_descriptor(source, inline))
                consumed.add(inline)
            if layer in central:
                descriptors.append(central.pop(layer))
        spec = tensors.get(scale, {})
        if not descriptors:
            raise ValueError(f"Missing MOSS descriptor: {desc}")
        if any(isinstance(d, dict) and d.get("format") == "w6a8_int8" for d in descriptors):
            rel, channel = stem + ".weight_s_rel", stem + ".weight_s_channel"
            layouts = {_w6_layout(d, key, entry, tensors.get(rel, {}), tensors.get(channel, {}))
                       for d in descriptors}
            if len(layouts) != 1:
                raise ValueError(f"Conflicting MOSS W6A8 descriptors: {desc}")
            w6[key] = layouts.pop()
            consumed.update((rel, channel))
            continue
        if dtype == "F8_E4M3":
            if any(d != {"format": "float8_e4m3fn"} for d in descriptors):
                raise ValueError(f"Unsupported MOSS descriptor: {desc}")
            if spec.get("dtype") not in {"BF16", "F32"} or spec.get("shape") not in ([], [1]):
                raise ValueError(f"Expected one BF16 or FP32 weight scale: {scale}")
        else:
            rows, columns = entry["shape"]
            sizes = {_convrot_group(d, desc, columns) for d in descriptors}
            if len(sizes) != 1:
                raise ValueError(f"Conflicting ConvRot group sizes {sorted(sizes)} in MOSS descriptor: {desc}")
            groups[key] = sizes.pop()
            if spec.get("dtype") != "F32" or spec.get("shape") != [rows, 1]:
                raise ValueError(f"Invalid MOSS INT8-ConvRot row scales: {key}")
        scales[key] = source.array(scale)
        consumed.add(scale)
    if central:
        raise ValueError(f"Unmatched MOSS quantization metadata: {next(iter(central))}")

    layout = {}
    end = 0
    for key, entry in sorted(tensors.items(), key=lambda item: item[1]["data_offsets"][0]):
        if key in consumed:
            continue
        start, stop = entry["data_offsets"]
        size = (stop - start) * (2 if key in scales else 1)
        shape = entry["shape"]
        if key in w6:
            shape = [shape[0], w6[key].columns]
            size = shape[0] * shape[1] * 2
        elif key not in scales and entry["dtype"] in {"F8_E4M3", "I8"}:
            raise ValueError(f"Unsupported quantized MOSS tensor: {key}")
        layout[key] = dict(dtype="BF16" if key in scales or key in w6 else entry["dtype"],
                           shape=shape, data_offsets=[end, end + size])
        end += size
    admit_transformer(layout, config)
    return layout, scales, groups, w6, len(consumed.intersection(attention))


def _scaled_table(scale):
    # Round both operands and the product like Comfy Kitchen eager. Only 256
    # possible codes per matrix, so the lookup and conversion stay on the CPU.
    import torch
    values = torch.from_numpy(fp8(np.arange(256, dtype=np.uint8))).to(torch.bfloat16)
    factor = torch.tensor(scale, dtype=torch.bfloat16, device="cpu")
    result = values * factor
    return result.view(torch.uint16).numpy(), (~result.isfinite()).numpy()


def _int8_rows(data, row_scales, columns, rotation):
    import torch
    codes = torch.from_numpy(np.frombuffer(data, dtype=np.int8).copy()).reshape(-1, columns)
    weights = codes.float() * torch.from_numpy(row_scales)
    dense = (weights.reshape(len(codes), -1, rotation.shape[0]) @ rotation.T).reshape_as(weights).bfloat16()
    if not dense.isfinite().all():
        raise ValueError("Nonfinite MOSS INT8-ConvRot weight")
    return dense.view(torch.uint16).numpy()


def _w6_rows(data, rel, channel, spec, rotation):
    import torch
    rows, columns = len(channel), spec.columns
    packed = np.frombuffer(data, dtype=np.uint8).reshape(rows, -1)
    low = packed[:, :columns // 2]
    high = packed[:, columns // 2:]
    codes = np.empty((rows, columns), dtype=np.uint8)
    codes[:, 0::2] = low & 15
    codes[:, 1::2] = low >> 4
    for lane in range(4):
        codes[:, lane::4] |= ((high >> (2 * lane)) & 3) << 4
    relative = torch.from_numpy(np.frombuffer(rel, dtype=np.uint8).copy()).view(torch.float8_e4m3fn).float()
    values = (torch.from_numpy(codes).float() - 32).reshape(-1, spec.group)
    grid = (values * relative[:, None]).round().clamp(-127, 127).reshape(rows, columns)
    weights = (grid * torch.from_numpy(channel)[:, None]).bfloat16()
    dense = (weights.reshape(rows, -1, spec.rotation) @ rotation.T).reshape(rows, columns)
    if not dense.isfinite().all():
        raise ValueError("Nonfinite MOSS W6A8 weight")
    return dense.view(torch.uint16).numpy()


def _write_w6(source, key, inp, out, spec, rotation):
    rows, packed_width = source.header[key]["shape"]
    rel = key + "_s_rel"
    channel = source.array(key + "_s_channel")
    row_groups = spec.columns // spec.group
    chunk_rows = max(1, _CHUNK_BYTES // spec.columns)
    with source.path.open("rb") as scales:
        scales.seek(source.start + source.header[rel]["data_offsets"][0])
        for row in range(0, rows, chunk_rows):
            count = min(chunk_rows, rows - row)
            data = inp.read(count * packed_width)
            relative = scales.read(count * row_groups)
            out.write(_w6_rows(data, relative, channel[row:row + count], spec, rotation))


def convert(source_path, target, config=Config()):
    source = TensorFile(source_path)
    layout, scales, groups, w6, attention_count = _import_plan(source, config)
    if groups or w6:
        import torch
        rotations = {size: torch.from_numpy(regular_hadamard(size)) for size in set(groups.values())}
        w6_rotations = {size: torch.from_numpy(regular_hadamard(size)).bfloat16()
                        for size in {spec.rotation for spec in w6.values()}}
    encoded = json.dumps(layout, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    target.parent.mkdir(parents=True, exist_ok=True)
    required = 8 + len(encoded) + max(entry["data_offsets"][1] for entry in layout.values())
    free = shutil.disk_usage(target.parent).free
    if required > free:
        raise OSError(f"MOSS BF16 import needs {required:,} bytes; {free:,} bytes available.")
    with source.path.open("rb") as inp, target.open("xb") as out:
        out.write(struct.pack("<Q", len(encoded)))
        out.write(encoded)
        for key in layout:
            start, end = source.header[key]["data_offsets"]
            inp.seek(source.start + start)
            if key in w6:
                spec = w6[key]
                _write_w6(source, key, inp, out, spec, w6_rotations[spec.rotation])
                continue
            remaining = end - start
            chunk_size = _CHUNK_BYTES
            row = 0
            if key in groups:
                rotation = rotations[groups[key]]
                columns = layout[key]["shape"][1]
                chunk_size = max(1, chunk_size // columns) * columns
            elif key in scales:
                table, invalid = _scaled_table(scales[key].item())
            while remaining:
                data = inp.read(min(remaining, chunk_size))
                if not data:
                    raise ValueError(f"Truncated MOSS tensor: {key}")
                remaining -= len(data)
                if key in groups:
                    rows = len(data) // columns
                    out.write(_int8_rows(data, scales[key][row:row + rows], columns, rotation))
                    row += rows
                elif key in scales:
                    indices = np.frombuffer(data, dtype=np.uint8)
                    if invalid[indices].any():
                        raise ValueError(f"Nonfinite MOSS FP8 weight: {key}")
                    out.write(table[indices])
                else:
                    out.write(data)
    source_format = "comfy_float8_e4m3fn"
    if groups:
        source_format = "comfy_int8_convrot" if len(groups) == len(scales) else "comfy_mixed_fp8_int8_convrot"
    if w6:
        source_format = "comfy_mixed_w6a8_" + source_format.removeprefix("comfy_") if scales else "comfy_w6a8_int8"
    return {"source_format": source_format, "converted_matrices": len(scales) + len(w6),
            "comfy_kitchen_int8_attention_preferences": attention_count}
