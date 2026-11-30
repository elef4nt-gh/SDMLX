"""Read-only admission of local dense and quantized Qwen3.5 vision models.

No weights are allocated, downloaded, converted, or repaired here. Complete
parameter coverage is additionally enforced by the isolated worker's strict load.
"""
import hashlib
import json
import math
import os
from pathlib import Path

from .qwen21_assets import roots
from .qwen21_native.contract import read_header

MENU_PREFIX = "Qwen3.5-9B PE / "
ORCA_FORMAT = "mlx-qwen38-27b-affine-q4-v1"
MXFP4_FORMAT = "mlx-qwen35-4b-mxfp4-v1"
TEXT_GEOMETRY = {
    "hidden_size": 4096, "intermediate_size": 12288, "num_hidden_layers": 32,
    "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 256,
    "linear_num_key_heads": 16, "linear_num_value_heads": 32,
    "linear_key_head_dim": 128, "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4, "vocab_size": 248320,
}
VISION_GEOMETRY = {
    "depth": 27, "hidden_size": 1152, "intermediate_size": 4304,
    "num_heads": 16, "out_hidden_size": 4096, "patch_size": 16,
    "temporal_patch_size": 2, "spatial_merge_size": 2, "in_channels": 3,
    "num_position_embeddings": 2304,
}
TOKEN_IDS = {"<|im_start|>": 248045, "<|im_end|>": 248046,
             "<|vision_start|>": 248053, "<|vision_end|>": 248054,
             "<|image_pad|>": 248056, "<think>": 248068, "</think>": 248069}


def weight_format(config):
    """Identify the weight layout separately from checking its model geometry."""
    sections = (config.get('text_config', {}), config.get('vision_config', {}))
    if any(section.get(k) for section in sections for k in ('quantization', 'quantization_config')):
        raise ValueError('Qwen3.5 PE: nested quantized packages are not supported')
    quant = config.get('quantization')
    alternate = config.get('quantization_config')
    if config.get("text_config", {}).get("hidden_size") == 2560:
        if quant == {"bits": 4, "group_size": 32, "mode": "mxfp4"} and alternate in (None, quant):
            return MXFP4_FORMAT
        raise ValueError("Qwen3.5 PE: expected 4B MXFP4/group32 or a supported 9B model")
    if config.get("text_config", {}).get("hidden_size") == 5120:
        if quant == {"bits": 4, "group_size": 64, "mode": "affine"} and alternate in (None, quant):
            return ORCA_FORMAT
        raise ValueError("Qwen3.8 27B: expected MLX affine 4-bit/group64")
    if not quant and not alternate:
        return 'hf-qwen35-9b-dense-v1'
    if (not isinstance(quant, dict) or set(quant) - {'bits', 'group_size', 'mode'}
            or type(quant.get('bits')) is not int or quant['bits'] != 8
            or type(quant.get('group_size')) is not int or quant['group_size'] != 64
            or quant.get('mode', 'affine') != 'affine'
            or alternate is not None and alternate != quant):
        raise ValueError('Qwen3.5 PE: quantized packages require uniform MLX affine Q8/group64')
    return 'mlx-qwen35-9b-q8-v1'


def read_json(path):
    try:
        data = json.loads(Path(path).read_text())
        if not isinstance(data, dict):
            raise ValueError("expected an object")
        return data
    except (OSError, ValueError) as exc:
        raise ValueError(f"Qwen3.5 PE: missing/invalid {path}: {exc}") from exc


def validate_config(config):
    if config.get("model_type") != "qwen3_5":
        raise ValueError("Qwen3.5 PE requires a complete Qwen3.5 vision model")
    text, vision = config.get("text_config", {}), config.get("vision_config", {})
    if not isinstance(text, dict) or not isinstance(vision, dict):
        raise ValueError("Qwen3.5 PE requires both text_config and vision_config objects")
    layout = weight_format(config)
    is_4b = layout == MXFP4_FORMAT
    text_geometry = dict(TEXT_GEOMETRY, hidden_size=2560, intermediate_size=9216) if is_4b else TEXT_GEOMETRY
    vision_geometry = dict(VISION_GEOMETRY, depth=24, hidden_size=1024, intermediate_size=4096,
                           out_hidden_size=2560) if is_4b else VISION_GEOMETRY
    if layout == ORCA_FORMAT:
        text_geometry = dict(TEXT_GEOMETRY, hidden_size=5120, intermediate_size=17408,
                             num_hidden_layers=64, num_attention_heads=24, linear_num_value_heads=48)
        vision_geometry = dict(VISION_GEOMETRY, out_hidden_size=5120)
    for section, expected in ((text, text_geometry), (vision, vision_geometry)):
        if any(section.get(k) != v for k, v in expected.items()):
            raise ValueError("Qwen3.5 PE: model geometry does not match the selected vision architecture")
    layers = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(text_geometry["num_hidden_layers"])]
    rope = text.get("rope_parameters", {})
    if not isinstance(rope, dict):
        raise ValueError("Qwen3.5 PE: invalid rotary configuration")
    if (text.get("layer_types", layers) != layers or text.get("full_attention_interval", 4) != 4
            or rope.get("mrope_section") != [11, 11, 10]
            or rope.get("rope_theta") != 10000000 or rope.get("rope_type", "default") != "default"
            or rope.get("partial_rotary_factor", text.get("partial_rotary_factor")) != .25
            or not rope.get("mrope_interleaved")
            or config.get("image_token_id") != 248056
            or config.get("vision_start_token_id") != 248053
            or config.get("vision_end_token_id") != 248054
            or text.get("tie_word_embeddings", config.get("tie_word_embeddings", False)) != is_4b
            or text.get("hidden_act", "silu") != "silu"
            or text.get("attention_bias", False) or not text.get("attn_output_gate", True)
            or text.get("rms_norm_eps", 1e-6) != 1e-6
            or vision.get("hidden_act", "gelu_pytorch_tanh") != "gelu_pytorch_tanh"
            or vision.get("deepstack_visual_indexes", [])):
        raise ValueError("Qwen3.5 PE: incompatible attention, rotary, vision or token contract")
    return layout


def local_options():
    """Discover model folders including nested folders and links, without cycles.

    Read config only in the menu; malformed/incomplete qwen3_5 candidates stay
    selectable so execution can explain exactly which asset is missing.
    """
    found, visited = {}, set()
    for library in roots("text_encoders"):
        for directory, children, _ in os.walk(library, followlinks=True):
            root = Path(directory)
            real = root.resolve()
            if real in visited:
                children[:] = []
                continue
            visited.add(real)
            children[:] = sorted(n for n in children if not n.startswith("."))
            config_path = root / "config.json"
            if not config_path.is_file():
                continue
            try:
                config = read_json(config_path)
            except ValueError:
                continue
            if config.get("model_type") == "qwen3_5":
                relative = root.relative_to(library).as_posix()
                geometry = config.get("text_config")
                prefix = "Qwen3.5-4B PE / " if isinstance(geometry, dict) and geometry.get("hidden_size") == 2560 else MENU_PREFIX
                if isinstance(geometry, dict) and geometry.get("hidden_size") == 5120:
                    prefix = "Qwen3.8-27B / "
                label = prefix + (relative if relative != "." else root.name)
                if label in found and found[label] != str(real):
                    label += f" [{Path(library).resolve()}]"
                found[label] = str(real)
                children[:] = []
    return dict(sorted(found.items()))


def validate_tokenizer(tokenizer):
    try:
        vocab = dict(tokenizer.get("model", {}).get("vocab", {}))
        vocab.update({t["content"]: t["id"] for t in tokenizer.get("added_tokens", [])})
        valid = all(vocab.get(token) == token_id for token, token_id in TOKEN_IDS.items())
    except (AttributeError, TypeError, ValueError, KeyError):
        valid = False
    if not valid:
        raise ValueError("Qwen3.5 PE: tokenizer does not match the Comfy Qwen3.5 token contract")


def inspect_model(path):
    root = Path(path).resolve()
    config = read_json(root / "config.json")
    layout = validate_config(config)
    for name in ("tokenizer_config.json",):
        read_json(root / name)
    processor = root / "processor_config.json"
    if not processor.is_file():
        processor = root / "preprocessor_config.json"
    read_json(processor)
    validate_tokenizer(read_json(root / "tokenizer.json"))

    index = root / "model.safetensors.index.json"
    weight_map = read_json(index).get("weight_map") if index.is_file() else None
    if index.is_file() and (not isinstance(weight_map, dict) or not weight_map):
        raise ValueError("Qwen3.5 PE: empty/invalid shard index")
    names = set(weight_map.values()) if weight_map else {"model.safetensors"}
    if any(not isinstance(n, str) or Path(n).name != n or not n.endswith(".safetensors") for n in names):
        raise ValueError("Qwen3.5 PE: shard index must reference local Safetensors filenames")
    # MLX-VLM loads *.safetensors; reject stale/extra shards rather than merge them.
    if {p.name for p in root.glob("*.safetensors")} != names:
        raise ValueError("Qwen3.5 PE: missing or extra shards; use a complete, separate HF model folder")
    tensors, digest = {}, hashlib.sha256()
    for name in sorted(names):
        header = read_header(root / name)
        if tensors.keys() & header.keys():
            raise ValueError("Qwen3.5 PE: duplicate tensors across shards")
        allowed = {"BF16", "F16", "F32", "U32"} if layout in ('mlx-qwen35-9b-q8-v1', ORCA_FORMAT) else {"BF16", "F16", "F32"}
        if layout == MXFP4_FORMAT:
            allowed = {"BF16", "F16", "F32", "U32", "U8"}
        if any(v.get("dtype") not in allowed for v in header.values()):
            raise ValueError(f"Qwen3.5 PE: {layout} expects tensor types {'/'.join(sorted(allowed))}")
        end = 0
        for tensor in sorted(header.values(), key=lambda t: t["data_offsets"]):
            shape, offsets = tensor["shape"], tensor["data_offsets"]
            width = {"U8": 1, "BF16": 2, "F16": 2, "F32": 4, "U32": 4}[tensor["dtype"]]
            if (any(not isinstance(d, int) or d < 0 for d in shape)
                    or offsets[0] != end or offsets[1] - offsets[0] != math.prod(shape) * width):
                raise ValueError("Qwen3.5 PE: invalid tensor byte layout")
            end = offsets[1]
        if weight_map and any(weight_map.get(k) != name for k in header):
            raise ValueError("Qwen3.5 PE: shard contents disagree with the index")
        tensors.update(header)
        digest.update(json.dumps(header, sort_keys=True).encode())
    if weight_map and set(weight_map) != set(tensors):
        raise ValueError("Qwen3.5 PE: index references missing tensors")
    if layout == 'mlx-qwen35-9b-q8-v1':
        validate_q8_tensors(tensors)
    elif layout == ORCA_FORMAT:
        validate_affine_tensors(tensors, bits=4, anchors=required_shapes(
            hidden=5120, intermediate=17408, layers=64, q_proj=12288, linear_qkv=10240),
            dense_embeddings=True)
    elif layout == MXFP4_FORMAT:
        validate_mxfp4_tensors(tensors)
    else:
        for key, shape in required_shapes().items():
            if tensors.get(key, {}).get("shape") != shape:
                raise ValueError(f"Qwen3.5 PE: missing/incompatible original HF tensor {key}")
    # JSON/tokenizer/template changes and weight replacement invalidate Comfy's
    # descriptor cache. No multi-GB payload hash or persistent model allocation.
    for file in sorted(root.iterdir()):
        if file.is_file() and file.suffix in {".json", ".jinja", ".txt", ".safetensors"}:
            stat = file.stat()
            digest.update(str((file.name, str(file.resolve()), stat.st_size, stat.st_mtime_ns,
                               stat.st_ctime_ns)).encode())
            if file.suffix != ".safetensors":
                digest.update(file.read_bytes())
    return {"path": str(root), "identity": digest.hexdigest(), "format": layout}


def mlx_key(key):
    for before, after in (('model.language_model', 'language_model.model'),
                          ('model.visual', 'vision_tower'), ('lm_head', 'language_model.lm_head')):
        if key == before or key.startswith(before + '.'):
            return after + key[len(before):]
    return key


def validate_q8_tensors(tensors):
    validate_affine_tensors(tensors, bits=8, anchors=required_shapes(), dense_embeddings=False)


def validate_affine_tensors(tensors, *, bits, anchors, dense_embeddings):
    """Validate packing/triplets and the same architecture anchors without data loads."""
    label = f"Qwen3.5 PE Q{bits}" if bits == 8 else "Qwen3.8 PE Q4"
    per_word = 32 // bits
    packed = set()
    for key, tensor in tensors.items():
        if key.startswith(('model.', 'lm_head.', 'mtp.')):
            raise ValueError(f'{label}: use converted MLX keys, not original HF keys')
        if tensor['dtype'] == 'U32':
            shape = tensor['shape']
            if (not key.startswith('language_model.') or not key.endswith('.weight')
                    or len(shape) != 2 or shape[1] * per_word % 64):
                raise ValueError(f'{label}: invalid packed language matrix {key}')
            prefix = key[:-len('.weight')]
            expected = [shape[0], shape[1] * per_word // 64]
            for suffix in ('.scales', '.biases'):
                companion = tensors.get(prefix + suffix, {})
                if companion.get('shape') != expected or companion.get('dtype') not in {'BF16', 'F16', 'F32'}:
                    raise ValueError(f'{label}: missing/incompatible quantization companion {prefix + suffix}')
            packed.add(prefix)
        elif key.endswith(('.scales', '.biases')):
            prefix = key.rsplit('.', 1)[0]
            if tensors.get(prefix + '.weight', {}).get('dtype') != 'U32':
                raise ValueError(f'{label}: orphan quantization companion {key}')
    if not packed:
        raise ValueError(f'{label}: package contains no packed language matrices')
    for original_key, original_shape in anchors.items():
        key, shape = mlx_key(original_key), list(original_shape)
        quantized = key.startswith('language_model.') and len(shape) == 2
        if dense_embeddings and key == 'language_model.model.embed_tokens.weight':
            quantized = False
        if quantized:
            shape[-1] //= per_word
        elif 'conv1d.weight' in key:
            shape = [shape[0], shape[2], shape[1]]
        elif key.endswith('patch_embed.proj.weight'):
            shape = [shape[0], shape[2], shape[3], shape[4], shape[1]]
        tensor = tensors.get(key, {})
        if tensor.get('shape') != shape or (tensor.get('dtype') == 'U32') != quantized:
            raise ValueError(f'{label}: missing/incompatible MLX tensor {key}')


def validate_mxfp4_tensors(tensors):
    for key, value in tensors.items():
        if not key.startswith(('language_model.model.', 'vision_tower.')) or key.endswith('.biases'):
            raise ValueError(f'Unexpected MXFP4 tensor: {key}')
        dtype, shape = value['dtype'], value['shape']
        if key.endswith('.scales'):
            weight = tensors.get(key.removesuffix('.scales') + '.weight', {})
            if dtype != 'U8' or weight.get('dtype') != 'U32':
                raise ValueError(f'Invalid MXFP4 scale: {key}')
        elif dtype == 'U32':
            scales = tensors.get(key.removesuffix('.weight') + '.scales', {})
            if (not key.endswith('.weight') or len(shape) != 2 or shape[1] % 4
                    or scales.get('shape') != [shape[0], shape[1] // 4] or scales.get('dtype') != 'U8'):
                raise ValueError(f'Invalid MXFP4 matrix or group scales: {key}')
        elif dtype == 'U8':
            raise ValueError(f'Unexpected byte tensor in MXFP4 model: {key}')
    for original, shape in required_shapes(hidden=2560, intermediate=9216, vision=1024, depth=24, tied=True).items():
        key = mlx_key(original)
        if len(shape) == 2:
            shape = [shape[0], shape[1] // 8]
            dtype = 'U32'
        else:
            dtype = 'BF16'
            if original.endswith('conv1d.weight'):
                shape = [shape[0], shape[2], shape[1]]
            elif original.endswith('patch_embed.proj.weight'):
                shape = [shape[0], *shape[2:], shape[1]]
        tensor = tensors.get(key, {})
        if tensor.get('shape') != shape or tensor.get('dtype') != dtype:
            raise ValueError(f'Missing or incompatible MXFP4 tensor: {key}')


def required_shapes(*, hidden=4096, intermediate=12288, vision=1152, depth=27, tied=False,
                    layers=32, q_proj=8192, linear_qkv=8192):
    shapes = {"model.language_model.embed_tokens.weight": [248320, hidden],
              "model.language_model.norm.weight": [hidden],
              "model.visual.patch_embed.proj.weight": [vision, 3, 2, 16, 16]}
    if not tied:
        shapes["lm_head.weight"] = [248320, hidden]
    for i in range(layers):
        prefix = f"model.language_model.layers.{i}."
        shapes[prefix + "mlp.gate_proj.weight"] = [intermediate, hidden]
        shapes[prefix + "mlp.up_proj.weight"] = [intermediate, hidden]
        shapes[prefix + "mlp.down_proj.weight"] = [hidden, intermediate]
        if (i + 1) % 4 == 0:
            shapes[prefix + "self_attn.q_proj.weight"] = [q_proj, hidden]
            shapes[prefix + "self_attn.k_proj.weight"] = [1024, hidden]
            shapes[prefix + "self_attn.v_proj.weight"] = [1024, hidden]
        else:
            shapes[prefix + "linear_attn.in_proj_qkv.weight"] = [linear_qkv, hidden]
            shapes[prefix + "linear_attn.conv1d.weight"] = [linear_qkv, 1, 4]
    for i in range(depth):
        shapes[f"model.visual.blocks.{i}.attn.qkv.weight"] = [3 * vision, vision]
    return shapes
