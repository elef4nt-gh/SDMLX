"""Strict LTX25 community source inspection; no MLX/Comfy initialization.

Comfy-kitchen0.2.36 is the format reference. This is deliberately separate
from the protected LTX23 converter and its integer-format exclusions.
"""
from collections import Counter
import json
from pathlib import Path

from .ltx2_conversion.mapping import sanitize_ltx_key, strip_model_prefix
from .ltx2_conversion.safetensors_io import read_header, read_json_bytes

DENSE = {"F16", "BF16", "F32"}
FORMATS = {"int8_tensorwise", "asym_w4a8_int8"}


def explicit_version(path):
    if Path(path).suffix.lower() != ".safetensors":
        return None
    try:
        return read_header(path).metadata.get("model_version")
    except (OSError, ValueError):
        # A detection probe must not replace other families' format handling.
        return None


def _rotation_size(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 4:
        raise ValueError("LTX25 ConvRot group must be a power of four.")
    while value > 1:
        if value % 4:
            raise ValueError("LTX25 ConvRot group must be a power of four.")
        value //= 4


def quant_descriptors(records, metadata):
    """Comfy convert_old_quants header normalization, without loading weights."""
    descriptors = {}
    for key, record in records.items():
        if not key.endswith('.comfy_quant'):
            continue
        if record.dtype != 'U8' or len(record.shape) != 1 or record.elements > 4096:
            raise ValueError(f'Invalid LTX25 quant descriptor: {key}')
        descriptors[key] = read_json_bytes(record)
    legacy = '_quantization_metadata' in metadata
    if legacy:
        data = json.loads(metadata['_quantization_metadata'])
        if (not isinstance(data, dict) or data.get('format_version') != '1.0'
                or set(data) != {'format_version', 'layers'}
                or not isinstance(data['layers'], dict) or not data['layers']):
            raise ValueError('Invalid LTX25 legacy quantization metadata')
        for name, raw in data['layers'].items():
            if not isinstance(name, str) or not name or not isinstance(raw, dict):
                raise ValueError('Invalid LTX25 legacy quant layer')
            key = name + '.comfy_quant'
            if key in descriptors:
                raise ValueError(f'Duplicate LTX25 inline/legacy quant descriptor: {name}')
            config = dict(raw)
            # These describe already stored quantization, not inference work.
            if 'symmetric' in config and config.pop('symmetric') is not True:
                raise ValueError('Unsupported LTX25 legacy asymmetric encoding')
            if 'scale_dtype' in config and config.pop('scale_dtype') not in {'fp8_e4m3fn', 'float32', 'fp32'}:
                raise ValueError('Unsupported LTX25 legacy scale dtype')
            if 'codebook' in config:
                flag = config.pop('codebook')
                if not isinstance(flag, bool) or flag != (name + '.weight_codebook' in records):
                    raise ValueError('LTX25 legacy codebook metadata disagrees with its tensor')
            if 'stochastic_rounding' in config and not isinstance(config.pop('stochastic_rounding'), bool):
                raise ValueError('Invalid LTX25 offline rounding flag')
            if 'stochastic_rounding_seed' in config:
                seed = config.pop('stochastic_rounding_seed')
                if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                    raise ValueError('Invalid LTX25 offline rounding seed')
            descriptors[key] = config
    return descriptors, legacy


class CommunitySource:
    def __init__(self, path):
        self.path = Path(path).resolve()
        header = read_header(self.path)
        self.metadata = header.metadata
        if self.metadata.get("model_version") != "2.5.0":
            raise ValueError("Community import requires explicit LTX model_version=2.5.0.")
        self.config = json.loads(self.metadata.get("config", "null"))
        if not isinstance(self.config, dict) or not isinstance(self.config.get("transformer"), dict):
            raise ValueError("LTX25 community source needs its embedded transformer config.")
        self.records = {r.key: r for r in header.records}
        cursor = 8 + header.header_length
        for record in sorted(header.records, key=lambda r: r.data_start):
            if any(d < 0 for d in record.shape) or record.data_start != cursor:
                raise ValueError("LTX25 source has invalid or overlapping tensor ranges.")
            cursor = record.data_end
        if not self.records or cursor != self.path.stat().st_size:
            raise ValueError("LTX25 source has missing or trailing tensor data.")

        self.layers = {}
        auxiliary = set()
        descriptors, legacy = quant_descriptors(self.records, self.metadata)
        for key, raw in descriptors.items():
            config = dict(raw.get("params") or {})
            config.update({k: v for k, v in raw.items() if k != "params"})
            if set(config) - {"format", "convrot", "convrot_groupsize", "group_size", "full_precision_matrix_mult"}:
                raise ValueError(f"Unknown LTX25 quant parameters: {key}")
            fmt = config.get("format")
            if fmt not in FORMATS:
                raise ValueError(f"Unsupported LTX25 community quantization: {fmt}")
            prefix = key[:-len("comfy_quant")]
            weight = self.records.get(prefix + "weight")
            if weight is None or weight.dtype != "I8" or len(weight.shape) != 2:
                raise ValueError(f"LTX25 {fmt} needs a signed I8 matrix: {prefix}")
            n, packed_k = weight.shape
            if min(n, packed_k) <= 0:
                raise ValueError("Empty quantized matrix.")
            required = {"weight_scale"} if fmt == "int8_tensorwise" else {"weight_s_rel", "weight_s_channel"}
            optional = set() if fmt == "int8_tensorwise" else {"weight_codebook", "weight_correction"}
            sidecars = {}
            for suffix in required | optional:
                side = self.records.get(prefix + suffix)
                if side is None:
                    if suffix in required:
                        raise ValueError(f"Missing LTX25 quant sidecar: {prefix + suffix}")
                    continue
                sidecars[suffix] = side
                auxiliary.add(side.key)
            if fmt == "int8_tensorwise":
                k = packed_k
                scale = sidecars["weight_scale"]
                if scale.dtype != "F32" or scale.shape not in ((), (1,), (n, 1)):
                    raise ValueError(f"Unsupported INT8 scale layout: {prefix}")
                if not isinstance(config.get("convrot", False), bool):
                    raise ValueError("ConvRot flag must be boolean.")
            else:
                k = packed_k * 2
                group = config.get("group_size", 16)
                if isinstance(group, bool) or not isinstance(group, int) or group < 4 or (16 % group and group % 16) or k % group or k % 16:
                    raise ValueError(f"Unsupported W4A8 group geometry: {prefix}")
                rel, channel = sidecars["weight_s_rel"], sidecars["weight_s_channel"]
                if rel.shape != (n, k // group) or rel.dtype not in {"F8_E4M3", "F8_E4M3FN", "U8", "F32"} or channel.shape != (n,) or channel.dtype != "F32":
                    raise ValueError(f"Invalid W4A8 scale layout: {prefix}")
                for suffix, shape in (("weight_codebook", (16,)), ("weight_correction", (k // group, n))):
                    side = sidecars.get(suffix)
                    if side and (side.shape != shape or side.dtype != "F32"):
                        raise ValueError(f"Invalid W4A8 {suffix}: {prefix}")
            if fmt == "asym_w4a8_int8" or config.get("convrot", False):
                size = config.get("convrot_groupsize", 256)
                _rotation_size(size)
                if k % size:
                    raise ValueError(f"ConvRot group does not divide input width: {prefix}")
            self.layers[weight.key] = {"format": fmt, "config": config, "sidecars": sidecars, "shape": (n, k)}
            auxiliary.add(key)

        self.plan = {}
        for key, record in self.records.items():
            if key in auxiliary:
                continue
            bare = strip_model_prefix(key)
            if bare == key and not legacy:
                raise ValueError(f"LTX25 source needs a recognized diffusion prefix: {key}")
            component = "connector" if bare.startswith(("video_embeddings_connector.", "audio_embeddings_connector.")) else "transformer"
            target = component + "." + sanitize_ltx_key(key, component)
            if target in self.plan:
                raise ValueError(f"Duplicate LTX25 target: {target}")
            layer = self.layers.get(key)
            if not layer and record.dtype not in DENSE:
                raise ValueError(f"LTX25 tensor lacks a supported quant descriptor: {key}")
            self.plan[target] = {"record": record, "layer": layer, "shape": layer["shape"] if layer else record.shape}
        self.formats = dict(Counter(layer["format"] for layer in self.layers.values()))

    def validate_against(self, donor):
        """Exact learned target coverage against the independently verified native pack."""
        donor = Path(donor)
        reference = json.loads((donor / "embedded_config.json").read_text())
        actual_config = dict(self.config["transformer"])
        expected_config = dict(reference["transformer"])
        for config in (actual_config, expected_config):
            if "text_encoder_norm_type" in config:
                config["text_encoder_norm_type"] = config["text_encoder_norm_type"].lower()
        if actual_config != expected_config:
            keys = sorted(k for k in actual_config.keys() | expected_config.keys() if actual_config.get(k) != expected_config.get(k))
            raise ValueError(f"LTX25 source architecture differs from supported native geometry: {keys}")
        expected = {}
        for name in ("transformer-distilled.safetensors", "connector.safetensors"):
            for record in read_header(donor / name).records:
                if record.key.endswith((".scales", ".biases")):
                    continue
                shape = record.shape
                if record.dtype == "U32":
                    if len(shape) != 2:
                        raise ValueError("Invalid Q8 donor tensor.")
                    shape = (shape[0], shape[1] * 4)
                expected[record.key] = shape
        missing, extra = expected.keys() - self.plan.keys(), self.plan.keys() - expected.keys()
        if missing or extra:
            raise ValueError(f"LTX25 incomplete/unknown targets: missing={sorted(missing)[:5]}, extra={sorted(extra)[:5]}")
        for key, shape in expected.items():
            if self.plan[key]["shape"] != shape:
                raise ValueError(f"LTX25 target shape mismatch: {key}: {self.plan[key]['shape']} vs {shape}")
        return self
