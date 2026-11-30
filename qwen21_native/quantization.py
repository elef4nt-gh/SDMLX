"""Comfy 8-bit source-format contracts. No model/tensor runtime imports."""
import hashlib
import json
import math
import struct

DENSE = {"BF16": 2, "F16": 2, "F32": 4}
BYTE_DTYPES = {"I8", "U8", "F8_E4M3", "F8_E4M3FN", "F8_E5M2"}
FORMATS = {"float8_e4m3fn": {"F8_E4M3", "F8_E4M3FN", "U8"},
           "float8_e5m2": {"F8_E5M2", "U8"}, "int8_tensorwise": {"I8"}}
PLAIN_FP8 = {"F8_E4M3": "float8_e4m3fn", "F8_E4M3FN": "float8_e4m3fn",
             "F8_E5M2": "float8_e5m2"}


def validate_layout(header):
    end = 0
    for key, info in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
        shape, offsets, dtype = info["shape"], info["data_offsets"], info["dtype"]
        if not isinstance(shape, list) or any(type(d) is not int or d < 1 for d in shape):
            raise ValueError(f"Invalid tensor shape: {key}")
        if len(offsets) != 2 or any(type(d) is not int for d in offsets):
            raise ValueError(f"Invalid tensor offsets: {key}")
        start, stop = offsets
        size = DENSE.get(dtype, 1 if dtype in BYTE_DTYPES else None)
        if size is None or start != end or stop-start != math.prod(shape)*size:
            raise ValueError(f"Invalid tensor layout/byte count: {key}")
        end = stop


def read_quantization(path, header):
    """Read bounded descriptors/scales only; return weight-keyed verified plans."""
    validate_layout(header)
    plans = {}
    with open(path, "rb") as stream:
        base = 8 + struct.unpack("<Q", stream.read(8))[0]

        def payload(key, limit):
            info = header[key]
            start, end = info["data_offsets"]
            if end-start > limit:
                raise ValueError(f"Oversized quantization sidecar: {key}")
            stream.seek(base+start)
            raw = stream.read(end-start)
            if len(raw) != end-start:
                raise ValueError(f"Truncated quantization sidecar: {key}")
            return raw

        for key, info in header.items():
            if not key.endswith(".comfy_quant"):
                continue
            if info["dtype"] != "U8" or len(info["shape"]) != 1:
                raise ValueError(f"Invalid Comfy quantization descriptor: {key}")
            raw = payload(key, 4096)
            try:
                config = json.loads(raw)
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f"Malformed Comfy quantization descriptor: {key}") from exc
            if not isinstance(config, dict) or config.get("format") not in FORMATS:
                raise ValueError(f"Unsupported Comfy quantization format: {key}")
            fmt = config["format"]
            allowed = {"format", "params", "full_precision_matrix_mult"}
            options = {"convrot", "convrot_groupsize"} if fmt == "int8_tensorwise" else set()
            nested = config.get("params", {})
            if not isinstance(nested, dict) or set(nested)-options or set(config)-(allowed | options):
                raise ValueError(f"Unsupported Comfy quantization options: {key}")
            if type(config.get("full_precision_matrix_mult", False)) is not bool:
                raise ValueError(f"Invalid full_precision_matrix_mult: {key}")
            settings = {**nested, **{k: config[k] for k in options if k in config}}
            rotate = settings.get("convrot", False)
            group = settings.get("convrot_groupsize", 256)
            if type(rotate) is not bool or type(group) is not int or group < 4 or \
                    group & (group-1) or (group.bit_length()-1) % 2:
                raise ValueError(f"Invalid ConvRot group/options: {key}")
            stem = key.removesuffix(".comfy_quant")
            weight, scale = stem+".weight", stem+".weight_scale"
            if weight not in header or scale not in header:
                raise ValueError(f"Missing quantized weight/scale: {key}")
            shape = header[weight]["shape"]
            if len(shape) != 2 or header[weight]["dtype"] not in FORMATS[fmt] or \
                    (rotate and shape[1] % group):
                raise ValueError(f"Invalid quantized Linear weight: {weight}")
            scale_info = header[scale]
            scale_shapes = ([], [1], [shape[0], 1])
            if scale_info["dtype"] != "F32" or scale_info["shape"] not in scale_shapes:
                raise ValueError(f"Invalid scalar/per-row weight scale: {scale}")
            raw_scale = payload(scale, 4*shape[0])
            if any(not math.isfinite(v) or v <= 0 for (v,) in struct.iter_unpack("<f", raw_scale)):
                raise ValueError(f"Nonpositive/nonfinite weight scale: {scale}")
            sidecars = [key, scale]
            input_scale = stem+".input_scale"
            if input_scale in header and fmt != "int8_tensorwise":
                si = header[input_scale]
                if si["dtype"] != "F32" or si["shape"] not in ([], [1]):
                    raise ValueError(f"Invalid input scale: {input_scale}")
                values = payload(input_scale, 4)
                if any(not math.isfinite(v) or v <= 0 for (v,) in struct.iter_unpack("<f", values)):
                    raise ValueError(f"Invalid input scale: {input_scale}")
                sidecars.append(input_scale)  # Unused by Comfy's full-precision Mac route.
            plans[weight] = {"format": fmt, "convrot": rotate, "convrot_groupsize": group,
                             "scale_key": scale, "sidecars": sidecars,
                             "descriptor_sha256": hashlib.sha256(raw).hexdigest()}
    for key, info in header.items():
        if info["dtype"] not in PLAIN_FP8 or key in plans:
            continue
        stem = key.removesuffix(".weight")
        # Never reinterpret an incomplete scaled payload as an unscaled cast.
        if any(stem+suffix in header for suffix in
               (".weight_scale", ".input_scale", ".scale_weight", ".scale_input", ".comfy_quant")):
            raise ValueError(f"Unannotated scaled FP8 weight: {key}")
        plans[key] = {"format": PLAIN_FP8[info["dtype"]], "convrot": False,
                      "convrot_groupsize": 256, "scale_key": None, "sidecars": [],
                      "plain_fp8": True}
    return plans
