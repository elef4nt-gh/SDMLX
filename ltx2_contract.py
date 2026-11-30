from __future__ import annotations

import json
import math
import re
import struct
from collections import Counter
from pathlib import Path
from typing import Any


MODEL_FAMILY = "ltx2"
RUNTIME_VERSION = "0.14.19"
DMD_STRENGTH = 0.5
TRANSIENT_DMD_PIPELINE_CONTRACT = "transient_merged_distilled"
KEYFRAME_PIPELINE_CONTRACT = "keyframe_interpolation"
NORMAL_LORA_KINDS = frozenset({"standard_video", "standard_audio_video"})
WORKFLOW_PIPELINE_CONTRACT = "workflow_selected"
UNCLASSIFIED_VARIANT = "unclassified"
EXECUTABLE_PIPELINE_CONTRACTS = frozenset(
    {"dev_cfg", "native_distilled", "merged_distilled", WORKFLOW_PIPELINE_CONTRACT}
)
DISTILLED_PIPELINE_CONTRACTS = frozenset({"native_distilled", "merged_distilled"})

# Recognition/admission is shared; experimental MSR execution stays optional.
MSR_CONTRACT = "ltx23-licon-msr-v2-author"
MSR_HYBRID_CONTRACT = "ltx23-msr-faceid-single-person-v1"
MSR_CONDITIONING_PROFILE = "MSR conditioning (experimental)"
MSR_FACEID_PROFILE = "MSR + FaceID single person (experimental)"
MSR_WEIGHT_SIZE = 654443392
MSR_WEIGHT_SHA = "6f61d3b5c61b160c409b45ebaa72fd7ab9bb38bf3bf7f09edaddc87762d5fa98"


def is_workflow_source(model):
    """Structurally admitted weights, without a claim about training variant."""
    return (isinstance(model, dict) and model.get("model_family") == MODEL_FAMILY
            and str(model.get("model_version") or "").startswith("2.3")
            and model.get("pipeline_contract") == WORKFLOW_PIPELINE_CONTRACT
            and model.get("variant") == UNCLASSIFIED_VARIANT)


def supports_distilled_base(model):
    """Matching native/baked source and execution metadata; never runtime DMD."""
    pipeline = model.get("pipeline_contract")
    return (model.get("model_family") == "ltx2" and model.get("model_version") != "2.5"
            and pipeline in DISTILLED_PIPELINE_CONTRACTS
            and model.get("execution_pipeline_contract", pipeline) == pipeline
            and model.get("runtime_dmd") is None)


def msr_weight_requirement(path, pair_count):
    # Retain exact recognition even in releases without the experimental nodes.
    # Never silently turn the known specialized adapter into an ordinary LoRA.
    if pair_count != 480 or Path(path).stat().st_size != MSR_WEIGHT_SIZE:
        return None
    from .ltx2_identity import identity, _digest
    return MSR_CONTRACT if _digest(str(Path(path).resolve()), identity(path)) == MSR_WEIGHT_SHA else None


def require_msr_lab():
    if not Path(__file__).with_name("ltx2_lab_nodes.py").is_file():
        raise ValueError("Licon MSR is Lab-only and is not included in this release. "
                         "Use the separate SDMLX Lab for MSR workflows.")

_TRANSFORMER_FILES = {
    UNCLASSIFIED_VARIANT: "transformer.safetensors",
    "dev": "transformer-dev.safetensors",
    "distilled": "transformer-distilled.safetensors",
    "distilled-1.1": "transformer-distilled-1.1.safetensors",
}
_PIPELINE_VARIANTS = {
    WORKFLOW_PIPELINE_CONTRACT: frozenset({UNCLASSIFIED_VARIANT}),
    "dev_cfg": frozenset({"dev"}),
    "dev_plus_dmd": frozenset({"dev"}),
    "native_distilled": frozenset({"distilled", "distilled-1.1"}),
    "merged_distilled": frozenset({"distilled", "distilled-1.1"}),
    "custom": frozenset({"dev", "distilled", "distilled-1.1"}),
}
_COMPONENT_FILES = {
    "connector": "connector.safetensors",
    "vae_encoder": "vae_encoder.safetensors",
    "vae_decoder": "vae_decoder.safetensors",
    "audio_vae": "audio_vae.safetensors",
    "vocoder": "vocoder.safetensors",
    "spatial_upscaler_x2_v1_1": "spatial_upscaler_x2_v1_1.safetensors",
}
_UPSCALER_CONFIG_FILE = "spatial_upscaler_x2_v1_1_config.json"
_BASE_RUNTIME_COMPONENTS = (
    "connector",
    "vae_encoder",
    "vae_decoder",
    "audio_vae",
    "vocoder",
)

_LORA_PAIR_SUFFIXES = {
    ".lora_A.weight": ("A", "ab"),
    ".lora_B.weight": ("B", "ab"),
    ".lora_down.weight": ("A", "down_up"),
    ".lora_up.weight": ("B", "down_up"),
}
_LORA_ALPHA_SUFFIX = ".alpha"
_LORA_FLOAT_DTYPES = frozenset({"F16", "BF16", "F32", "F64"})
_CONNECTOR_ROOTS = frozenset({"audio_embeddings_connector", "video_embeddings_connector"})
# These are learned parameters, not Linear modules with a `.weight` child.
# Exact model-defined names only; package coverage/shape checks remain mandatory.
_DIRECT_LORA_TARGET = re.compile(
    r"(?:audio_scale_shift_table|scale_shift_table|transformer_blocks\.\d+\."
    r"(?:audio_scale_shift_table|scale_shift_table|audio_prompt_scale_shift_table|"
    r"prompt_scale_shift_table|scale_shift_table_a2v_ca_audio|scale_shift_table_a2v_ca_video))"
)
_TRANSFORMER_ROOTS = frozenset(
    {
        "adaln_single",
        "audio_adaln_single",
        "audio_patchify_proj",
        "audio_proj_out",
        "audio_prompt_adaln_single",
        "av_ca_a2v_gate_adaln_single",
        "av_ca_audio_scale_shift_adaln_single",
        "av_ca_v2a_gate_adaln_single",
        "av_ca_video_scale_shift_adaln_single",
        "patchify_proj",
        "proj_out",
        "prompt_adaln_single",
        "transformer_blocks",
    }
)
_MAX_HEADER_BYTES = 64 * 1024 * 1024
_SPECIALIZED_FILENAME = re.compile(r"(?:^|[-_.])(ic|id)[-_.]?lora(?:$|[-_.])", re.IGNORECASE)
_DISTILLATION_FILENAME = re.compile(r"(?:^|[-_.])dmd(?:$|[-_.0-9])", re.IGNORECASE)
_KEY_REPLACEMENTS = (
    (".to_out.0.", ".to_out."),
    (".ff.net.0.proj.", ".ff.proj_in."),
    (".ff.net.2.", ".ff.proj_out."),
    (".linear_1.", ".linear1."),
    (".linear_2.", ".linear2."),
    ("audio_ff.net.0.proj.", "audio_ff.proj_in."),
    ("audio_ff.net.2.", "audio_ff.proj_out."),
)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"LTX-2 package is missing {path.name}: {path.parent}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"LTX-2 package has an unreadable {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"LTX-2 package {path.name} must contain a JSON object.")
    return value


def manifest_declares_ltx2(manifest: dict[str, Any] | None) -> bool:
    if not isinstance(manifest, dict):
        return False
    family = str(manifest.get("model_family") or manifest.get("base_model_family") or "").strip().lower()
    package_format = str(manifest.get("package_format") or manifest.get("format") or "").strip().lower()
    return family == MODEL_FAMILY or package_format == "sdmlx-ltx2-package-v1"


def looks_like_ltx2_package(path: str | Path, manifest: dict[str, Any] | None = None) -> bool:
    if manifest_declares_ltx2(manifest):
        return True
    root = Path(path).expanduser()
    if not root.is_dir():
        return False
    try:
        config = _read_json(root / "config.json")
        split = _read_json(root / "split_model.json")
    except ValueError:
        source_path = root / "source_contract.json"
        if not source_path.is_file():
            return False
        try:
            return str(_read_json(source_path).get("family") or "").strip().lower() == MODEL_FAMILY
        except ValueError:
            return False
    return (
        str(config.get("model_version") or "").startswith("2.3")
        and config.get("model_type") == "AudioVideo"
        and (
            split.get("source") == "Lightricks/LTX-2.3"
            or str(split.get("recipe") or "").startswith("sdmlx-ltx-2.3")
            or (root / "source_contract.json").is_file()
        )
    )


def _latest_distilled_transformer(model_dir: Path) -> Path:
    candidates = sorted(model_dir.glob("transformer-distilled-*.safetensors"))
    exact = model_dir / "transformer-distilled.safetensors"
    if candidates:
        return candidates[-1]
    if exact.is_file():
        return exact
    raise ValueError(
        "LTX-2.3 requires an explicit Distilled transformer "
        f"(transformer-distilled*.safetensors): {model_dir}"
    )


def _validate_ltx23_config(config: dict[str, Any]) -> str:
    model_version = str(config.get("model_version") or "")
    if not model_version.startswith("2.3"):
        raise ValueError(
            f"SDMLX supports LTX-2.3 packages only; package reports {model_version or 'unknown'}."
        )
    if config.get("model_type") != "AudioVideo":
        raise ValueError("LTX-2.3 package must declare model_type=AudioVideo.")
    if int(config.get("num_layers") or 0) != 48:
        raise ValueError("LTX-2.3 package must contain the 48-block transformer contract.")
    return model_version


def validate_ltx2_upscaler_model_dir(model_path: str | Path) -> str:
    model_dir = Path(model_path).expanduser().resolve()
    weight = model_dir / _COMPONENT_FILES["spatial_upscaler_x2_v1_1"]
    config_path = model_dir / _UPSCALER_CONFIG_FILE
    if not weight.is_file() or not config_path.is_file():
        raise ValueError(
            "LTX-2 transient DMD requires the v1.1 spatial upscaler weight and config."
        )
    payload = _read_json(config_path)
    config = payload.get("config") if isinstance(payload.get("config"), dict) else payload
    if int(config.get("in_channels") or 0) != 128 or int(config.get("mid_channels") or 0) != 1024:
        raise ValueError(
            "LTX-2 transient DMD requires the v1.1 spatial upscaler contract "
            "in_channels=128, mid_channels=1024."
        )
    return str(model_dir)


def _manifest_variant(variant: str) -> str:
    if variant == UNCLASSIFIED_VARIANT:
        return variant
    return "dev" if variant == "dev" else "distilled"


def _validate_missing_components(
    model_dir: Path,
    split: dict[str, Any],
    source_contract: dict[str, Any],
    required_components: tuple[str, ...],
) -> None:
    split_missing = set(split.get("missing_components") or ())
    source_missing = set(source_contract.get("missing_runtime_components") or ())
    if split_missing != source_missing:
        raise ValueError(
            "LTX-2 package manifests disagree about missing runtime components: "
            f"split={sorted(split_missing)}, source={sorted(source_missing)}."
        )
    actual_missing = {
        component
        for component in required_components
        if not (model_dir / _COMPONENT_FILES[component]).is_file()
    }
    declared_relevant = split_missing.intersection(required_components)
    if actual_missing != declared_relevant:
        raise ValueError(
            "LTX-2 package files disagree with the missing-component manifest: "
            f"actual={sorted(actual_missing)}, declared={sorted(declared_relevant)}."
        )
    if split_missing:
        raise ValueError(
            "LTX-2 converted package is not runtime-complete; missing: "
            + ", ".join(sorted(split_missing))
        )


def inspect_ltx2_package(model_path: str | Path) -> dict[str, Any]:
    model_dir = Path(model_path).expanduser().resolve()
    if not model_dir.is_dir():
        raise ValueError(f"LTX-2 model directory does not exist: {model_dir}")

    config = _read_json(model_dir / "config.json")
    model_version = _validate_ltx23_config(config)
    split = _read_json(model_dir / "split_model.json")
    split_version = str(split.get("model_version") or model_version)
    if not split_version.startswith("2.3") or split_version.split(".")[:2] != model_version.split(".")[:2]:
        raise ValueError(
            "LTX-2 config.json and split_model.json disagree about the model version: "
            f"{model_version!r} vs {split_version!r}."
        )

    source_path = model_dir / "source_contract.json"
    if source_path.is_file():
        source_contract = _read_json(source_path)
        if source_contract.get("family") != MODEL_FAMILY:
            raise ValueError("LTX-2 source_contract.json must declare family=ltx2.")
        source_version = str(source_contract.get("model_version") or "")
        if not source_version.startswith("2.3"):
            raise ValueError("LTX-2 source_contract.json must declare an LTX-2.3 model version.")
        variant = str(source_contract.get("target_variant") or "")
        pipeline_contract = str(source_contract.get("pipeline_contract") or "")
        split_pipeline = str(split.get("pipeline_contract") or "")
        if not variant or not pipeline_contract or not split_pipeline:
            raise ValueError(
                "LTX-2 converted community package requires target_variant and "
                "pipeline_contract in both manifests."
            )
        if pipeline_contract != split_pipeline:
            raise ValueError(
                "LTX-2 package manifests disagree about pipeline_contract: "
                f"{pipeline_contract!r} vs {split_pipeline!r}."
            )
        package_origin = "sdmlx_converted"
    else:
        is_official_legacy = (
            split.get("source") == "Lightricks/LTX-2.3"
            and split.get("recipe") == "ltx-2.3"
            and "distilled" in set(split.get("transformer_variants") or ())
        )
        if not is_official_legacy:
            raise ValueError(
                "LTX-2 community package has no explicit runtime contract; reconvert it first."
            )
        source_contract = {"missing_runtime_components": split.get("missing_components") or ()}
        variant = "distilled"
        pipeline_contract = "native_distilled"
        package_origin = "official_legacy"

    allowed_variants = _PIPELINE_VARIANTS.get(pipeline_contract)
    if allowed_variants is None or variant not in allowed_variants:
        raise ValueError(
            f"LTX-2 pipeline_contract {pipeline_contract!r} is incompatible with variant {variant!r}."
        )
    if pipeline_contract in {"dev_plus_dmd", "custom"}:
        raise ValueError(
            f"LTX-2 pipeline_contract {pipeline_contract!r} is recorded but not executable."
        )

    if package_origin == "official_legacy":
        transformer = _latest_distilled_transformer(model_dir)
    else:
        transformer_name = str(split.get("transformer_file") or "")
        expected_transformer = _TRANSFORMER_FILES[variant]
        if transformer_name != expected_transformer:
            raise ValueError(
                "LTX-2 converted package transformer_file disagrees with target_variant: "
                f"{transformer_name!r} vs {expected_transformer!r}."
            )
        advertised_variants = set(split.get("transformer_variants") or ())
        expected_manifest_variant = _manifest_variant(variant)
        if advertised_variants != {expected_manifest_variant}:
            raise ValueError(
                "LTX-2 converted package transformer_variants disagree with target_variant: "
                f"{sorted(advertised_variants)} vs {[expected_manifest_variant]}."
            )
        transformer = model_dir / transformer_name
        if not transformer.is_file():
            raise ValueError(f"LTX-2 package is missing its declared transformer: {transformer}")

    if pipeline_contract in DISTILLED_PIPELINE_CONTRACTS:
        generic_transformer = model_dir / "transformer.safetensors"
        runtime_transformer = generic_transformer if generic_transformer.is_file() else _latest_distilled_transformer(model_dir)
        if runtime_transformer != transformer:
            raise ValueError(
                "LTX-2 Distilled runtime would load a different transformer than the package manifest: "
                f"runtime={runtime_transformer.name!r}, manifest={transformer.name!r}."
            )

    required_components = _BASE_RUNTIME_COMPONENTS
    if pipeline_contract in DISTILLED_PIPELINE_CONTRACTS:
        required_components += ("spatial_upscaler_x2_v1_1",)
    _validate_missing_components(model_dir, split, source_contract, required_components)

    return {
        "model_dir": str(model_dir),
        "model_version": model_version,
        "variant": variant,
        "pipeline_contract": pipeline_contract,
        "transformer": str(transformer),
        "package_origin": package_origin,
        "distilled_sampler_compatible": pipeline_contract in DISTILLED_PIPELINE_CONTRACTS,
        "requires_runtime_patch": False,
        "quantized": bool(split.get("quantized", False)),
        "quantization_bits": split.get("quantization_bits"),
        "source_quant_contract": split.get("source_quant_contract"),
    }


def load_ltx2_package_handles(
    package_path: str | Path,
    *,
    preload: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if preload:
        raise ValueError(
            "LTX-2.3 max_performance preload is not promoted yet; use memory_assist=auto."
        )
    package = inspect_ltx2_package(package_path)
    common = {
        "model_family": MODEL_FAMILY,
        "backend": "ltx-2-mlx",
        "runtime_version": RUNTIME_VERSION,
        "model_dir": package["model_dir"],
    }
    model = {
        **common,
        **package,
        "low_memory": True,
        "loras": [],
    }
    clip = {
        **common,
        "type": MODEL_FAMILY,
        "external_text_encoder_required": True,
        "unused": True,
    }
    vae = {
        **common,
        "type": MODEL_FAMILY,
        "codec_contract": "ltx2_audio_video",
    }
    return model, clip, vae


def _require_ltx2_conditioning(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("model_family") != MODEL_FAMILY:
        raise ValueError(f"{label} must be LTX-2 conditioning.")
    return value


def snap_ltx2_two_stage_dimensions(width: int, height: int) -> tuple[int, int]:
    return max(64, (int(width) // 64) * 64), max(64, (int(height) // 64) * 64)


def validate_ltx2_frame_count(frames: int) -> int:
    frames = int(frames)
    if frames < 1 or (frames - 1) % 8 != 0:
        raise ValueError("LTX-2 frame count must satisfy (frames - 1) % 8 == 0.")
    return frames


def build_ltx2_video_conditioning(
    positive: dict[str, Any],
    negative: dict[str, Any] | None,
    width: int,
    height: int,
    frames: int,
    frame_rate: float,
    image_strength: float,
    *,
    image: Any = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    positive = _require_ltx2_conditioning(positive, "positive")
    if negative is None:
        negative = {"model_family": MODEL_FAMILY, "text": ""}
    else:
        negative = _require_ltx2_conditioning(negative, "negative")

    requested_width = int(width)
    requested_height = int(height)
    width, height = snap_ltx2_two_stage_dimensions(requested_width, requested_height)
    frames = validate_ltx2_frame_count(frames)
    frame_rate = float(frame_rate)
    if frame_rate <= 0.0:
        raise ValueError("LTX-2 frame_rate must be greater than zero.")

    video = {
        "width": width,
        "height": height,
        "requested_width": requested_width,
        "requested_height": requested_height,
        "frames": frames,
        "frame_rate": frame_rate,
        "image_strength": max(0.0, min(1.0, float(image_strength))),
        "image": image,
    }
    return (
        {**positive, "ltx2_video": video},
        {**negative, "ltx2_video": video},
        {
            "type": MODEL_FAMILY,
            "model_family": MODEL_FAMILY,
            "pipeline_contract": "native_distilled",
            **video,
        },
    )


def _keyframe_strength(value: Any, label: str) -> float:
    strength = float(value)
    if not math.isfinite(strength):
        raise ValueError(f"LTX-2 {label} strength must be finite.")
    return max(0.0, min(1.0, strength))


def build_ltx2_keyframe_conditioning(
    positive: dict[str, Any],
    negative: dict[str, Any] | None,
    *,
    width: int,
    height: int,
    frames: int,
    frame_rate: float,
    start_image: Any,
    end_image: Any,
    start_strength: float,
    end_strength: float,
    keyframe_slots: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    positive = _require_ltx2_conditioning(positive, "positive")
    if negative is None:
        negative = {"model_family": MODEL_FAMILY, "type": MODEL_FAMILY, "text": ""}
    else:
        negative = _require_ltx2_conditioning(negative, "negative")
    if start_image is None or end_image is None:
        raise ValueError("LTX-2 Keyframe Conditioning requires start_image and end_image.")

    requested_width = int(width)
    requested_height = int(height)
    width, height = snap_ltx2_two_stage_dimensions(requested_width, requested_height)
    frames = validate_ltx2_frame_count(frames)
    frame_rate = float(frame_rate)
    if not math.isfinite(frame_rate) or frame_rate <= 0.0:
        raise ValueError("LTX-2 frame_rate must be a finite value greater than zero.")

    anchors = [
        {
            "source_slot": "start",
            "frame_index": 0,
            "strength": _keyframe_strength(start_strength, "start"),
            "image": start_image,
        },
        {
            "source_slot": "end",
            "frame_index": frames - 1,
            "strength": _keyframe_strength(end_strength, "end"),
            "image": end_image,
        },
    ]
    seen_slots: set[int] = set()
    seen_indices: set[int] = set()
    for item in keyframe_slots:
        if not isinstance(item, dict) or item.get("image") is None:
            continue
        slot = int(item.get("slot", 0))
        if slot < 1 or slot > 6 or slot in seen_slots:
            raise ValueError("LTX-2 intermediate keyframe source slots must be unique values from 1 to 6.")
        frame_index = int(item.get("frame_index", -1))
        if not 0 < frame_index < frames - 1:
            raise ValueError(
                "LTX-2 intermediate keyframe indices must lie strictly between "
                f"0 and {frames - 1}."
            )
        if frame_index in seen_indices:
            raise ValueError("LTX-2 intermediate keyframe indices must be unique.")
        seen_slots.add(slot)
        seen_indices.add(frame_index)
        anchors.append(
            {
                "source_slot": slot,
                "frame_index": frame_index,
                "strength": _keyframe_strength(item.get("strength", 1.0), f"slot {slot}"),
                "image": item["image"],
            }
        )
    anchors.sort(key=lambda item: int(item["frame_index"]))

    video = {
        "pipeline_contract": KEYFRAME_PIPELINE_CONTRACT,
        "width": width,
        "height": height,
        "requested_width": requested_width,
        "requested_height": requested_height,
        "frames": frames,
        "frame_rate": frame_rate,
        "keyframes": anchors,
    }
    return (
        {**positive, "ltx2_video": video},
        {**negative, "ltx2_video": video},
        {
            "type": MODEL_FAMILY,
            "model_family": MODEL_FAMILY,
            "pipeline_contract": KEYFRAME_PIPELINE_CONTRACT,
            **video,
        },
    )


def _read_safetensors_header(path: Path) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    size = path.stat().st_size
    with path.open("rb") as handle:
        length_raw = handle.read(8)
        if len(length_raw) != 8:
            raise ValueError(f"Invalid Safetensors header in {path}")
        header_length = struct.unpack("<Q", length_raw)[0]
        if header_length <= 0 or header_length > min(_MAX_HEADER_BYTES, size - 8):
            raise ValueError(f"Invalid Safetensors header length in {path}: {header_length}")
        raw = handle.read(header_length)
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unreadable Safetensors header in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Safetensors header must be an object: {path}")

    metadata = {
        str(key): str(value)
        for key, value in dict(payload.pop("__metadata__", {}) or {}).items()
    }
    tensors: dict[str, dict[str, Any]] = {}
    data_size = size - 8 - header_length
    for key, value in payload.items():
        if not isinstance(value, dict):
            raise ValueError(f"Invalid Safetensors tensor entry {key!r} in {path}")
        try:
            shape = tuple(int(item) for item in value["shape"])
            start, end = (int(item) for item in value["data_offsets"])
            dtype = str(value["dtype"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid Safetensors tensor entry {key!r} in {path}") from exc
        if any(dimension < 0 for dimension in shape) or start < 0 or end < start or end > data_size:
            raise ValueError(f"Invalid Safetensors tensor bounds for {key!r} in {path}")
        tensors[str(key)] = {
            "shape": shape,
            "dtype": dtype,
            "data_offsets": (start, end),
            "data_start": 8 + header_length,
        }
    return metadata, tensors


def _read_lora_alpha_scales(
    path: Path,
    tensors: dict[str, dict[str, Any]],
    pairs: dict[str, dict[str, Any]],
) -> list[float]:
    scales: list[float] = []
    with path.open("rb") as handle:
        for target, pair in pairs.items():
            alpha_key = pair.get("alpha_key")
            if alpha_key is None:
                continue
            spec = tensors[alpha_key]
            start, end = spec["data_offsets"]
            handle.seek(int(spec["data_start"]) + int(start))
            raw = handle.read(int(end) - int(start))
            dtype = str(spec["dtype"]).upper()
            if dtype == "F16":
                alpha = float(struct.unpack("<e", raw)[0])
            elif dtype == "BF16":
                bits = struct.unpack("<H", raw)[0] << 16
                alpha = float(struct.unpack("<f", struct.pack("<I", bits))[0])
            elif dtype == "F32":
                alpha = float(struct.unpack("<f", raw)[0])
            elif dtype == "F64":
                alpha = float(struct.unpack("<d", raw)[0])
            else:
                raise ValueError(f"Unsupported LTX-2 LoRA alpha dtype for {target}: {dtype}")
            rank = int(pair["A_shape"][0])
            scale = alpha / rank
            if not math.isfinite(scale):
                raise ValueError(f"LTX-2 LoRA alpha is not finite for {target}.")
            scales.append(scale)
    return scales


def _normalize_lora_base(base: str) -> tuple[str, str]:
    if not base.startswith("diffusion_model."):
        raise ValueError(f"Unsupported LTX LoRA key prefix: {base}")
    normalized = base[len("diffusion_model.") :]
    if _DIRECT_LORA_TARGET.fullmatch(normalized):
        return normalized, "transformer"
    root = normalized.split(".", 1)[0]
    if root in _CONNECTOR_ROOTS:
        return normalized + ".weight", "connector"
    if root not in _TRANSFORMER_ROOTS:
        raise ValueError(f"Unsupported LTX LoRA target root: {root}")
    normalized += "."
    for source, destination in _KEY_REPLACEMENTS:
        normalized = normalized.replace(source, destination)
    return normalized[:-1] + ".weight", "transformer"


def _collect_lora_pairs(tensors: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    pairs: dict[str, dict[str, Any]] = {}
    for key, spec in tensors.items():
        suffix = next((candidate for candidate in _LORA_PAIR_SUFFIXES if key.endswith(candidate)), None)
        if suffix is not None:
            target, component = _normalize_lora_base(key[: -len(suffix)])
            kind, layout = _LORA_PAIR_SUFFIXES[suffix]
            pair = pairs.setdefault(
                target,
                {"target": target, "component": component},
            )
            existing_layout = pair.get("layout")
            if pair["component"] != component or (
                existing_layout is not None and existing_layout != layout
            ):
                raise ValueError(f"LTX-2 LoRA mixes layouts for target {target}.")
            pair["layout"] = layout
            shape_key = f"{kind}_shape"
            tensor_key = f"{kind}_key"
            if shape_key in pair:
                raise ValueError(f"LTX-2 LoRA contains duplicate {kind} weights for {target}")
            if str(spec["dtype"]).upper() not in _LORA_FLOAT_DTYPES:
                raise ValueError(f"LTX-2 LoRA matrix {key} must use a floating dtype.")
            pair[shape_key] = tuple(spec["shape"])
            pair[tensor_key] = key
            continue

        if key.endswith(_LORA_ALPHA_SUFFIX):
            target, component = _normalize_lora_base(key[: -len(_LORA_ALPHA_SUFFIX)])
            pair = pairs.setdefault(target, {"target": target, "component": component})
            if pair["component"] != component or "alpha_key" in pair:
                raise ValueError(f"LTX-2 LoRA contains duplicate alpha for {target}")
            shape = tuple(spec["shape"])
            element_count = math.prod(shape) if shape else 1
            if element_count != 1 or str(spec["dtype"]).upper() not in _LORA_FLOAT_DTYPES:
                raise ValueError(f"LTX-2 LoRA requires scalar alpha for {target}.")
            pair["alpha_key"] = key
            pair["alpha_shape"] = shape
            continue

        raise ValueError(f"LTX-2 LoRA contains a non-LoRA tensor: {key}")

    if not pairs:
        raise ValueError("LTX-2 LoRA contains no low-rank pairs.")
    incomplete = sorted(
        target
        for target, pair in pairs.items()
        if "A_shape" not in pair or "B_shape" not in pair or "layout" not in pair
    )
    if incomplete:
        raise ValueError(
            "LTX-2 LoRA requires complete A/B pairs or complete down/up pairs; incomplete targets: "
            + ", ".join(incomplete[:8])
        )
    return pairs


def ltx2_lora_tensor_plan(path: str | Path) -> dict[str, dict[str, Any]]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"LTX-2 LoRA does not exist: {resolved}")
    _metadata, tensors = _read_safetensors_header(resolved)
    return _collect_lora_pairs(tensors)


def _lora_base_identity(metadata: dict[str, str]) -> str:
    architecture = metadata.get("modelspec.architecture", "").lower()
    if architecture and "ltx" not in architecture:
        raise ValueError(
            "LoRA metadata identifies an incompatible architecture: "
            f"{metadata['modelspec.architecture']}"
        )
    evidence = " ".join(
        metadata.get(key, "")
        for key in (
            "model_version",
            "modelspec.architecture",
            "ss_base_model_version",
            "ss_sd_model_name",
            "ss_vae_name",
            "ss_ltx_version",
        )
    ).lower()
    if any(marker in evidence for marker in ("sdxl", "stable-diffusion", "flux", "qwen", "wan", "hunyuan")):
        raise ValueError("LoRA metadata identifies a non-LTX base model.")
    if "2.3" in evidence or "ltx2_v1" in evidence:
        return "ltx2.3"
    if "ltx" in evidence:
        return "ltx2"
    return "unknown_ltx2"


def _specialized_lora_kind(metadata: dict[str, str], path: Path) -> tuple[str | None, str | None]:
    lowered = {str(key).lower(): str(value).lower() for key, value in metadata.items()}
    if "reference_downscale_factor" in lowered:
        return "ic_lora", "metadata"
    for key in ("adapter_type", "training_type", "lora_type", "modelspec.architecture"):
        value = lowered.get(key, "")
        if any(marker in value for marker in ("ic-lora", "ic_lora", "in-context lora")):
            return "ic_lora", "metadata"
        if any(marker in value for marker in ("id-lora", "id_lora", "identity lora")):
            return "id_lora", "metadata"
    if _SPECIALIZED_FILENAME.search(path.stem):
        return "specialized_unknown", "filename_rejection_fallback"
    if _DISTILLATION_FILENAME.search(path.stem):
        return "distillation", "filename_rejection_fallback"
    return None, None


def _is_distillation_lora(metadata: dict[str, str], targets: set[str]) -> bool:
    try:
        rank = int(metadata.get("lora_rank", ""))
        alpha = int(metadata.get("lora_alpha", ""))
    except ValueError:
        return False
    version = metadata.get("model_version", "")
    has_video_adaln = any(target.startswith("adaln_single.") for target in targets)
    has_audio_adaln = any(target.startswith("audio_adaln_single.") for target in targets)
    return version.startswith("2.3") and rank == 384 and alpha == 384 and has_video_adaln and has_audio_adaln


def _is_declared_distillation_lora(metadata, targets):
    """Community admission needs provenance AND compatible target structure."""
    declaration = " ".join(str(metadata.get(k, "")).lower() for k in
                           ("adapter_type", "training_type", "lora_type", "rerank_source"))
    return (str(metadata.get("model_version", "")).startswith("2.3")
            and any(word in declaration for word in ("distill", "dmd"))
            and any(t.startswith("adaln_single.") for t in targets)
            and any(t.startswith("audio_adaln_single.") for t in targets))


def _component_base_weights(path: str | Path, prefix: str) -> dict[str, dict[str, Any]]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"LTX-2 model component does not exist: {resolved}")
    _metadata, tensors = _read_safetensors_header(resolved)
    weights: dict[str, dict[str, Any]] = {}
    for key, spec in tensors.items():
        normalized = key[len(prefix) :] if key.startswith(prefix) else key
        if not key.endswith(".weight") and not (
            prefix == "transformer." and _DIRECT_LORA_TARGET.fullmatch(normalized)
        ):
            continue
        weights[normalized] = spec
    return weights


def _validate_lora_target_coverage(
    pairs: dict[str, dict[str, Any]],
    transformer_path: str | Path,
    connector_path: str | Path | None,
    quantization_bits: int | None,
) -> int:
    base_weights = {
        "transformer": _component_base_weights(transformer_path, "transformer."),
    }
    if any(pair["component"] == "connector" for pair in pairs.values()):
        if connector_path is None:
            raise ValueError("LTX-2 full-model LoRA requires the package connector component.")
        base_weights["connector"] = _component_base_weights(connector_path, "connector.")

    missing = sorted(
        target
        for target, pair in pairs.items()
        if target not in base_weights.get(pair["component"], {})
    )
    if missing:
        raise ValueError(
            "LTX-2 LoRA targets are not present in the resolved package components: "
            + ", ".join(missing[:8])
        )

    mismatches: list[str] = []
    for target, pair in pairs.items():
        base = base_weights[pair["component"]][target]
        base_shape = tuple(base["shape"])
        a_shape = pair["A_shape"]
        b_shape = pair["B_shape"]
        if _DIRECT_LORA_TARGET.fullmatch(target) and str(base["dtype"]).upper() not in _LORA_FLOAT_DTYPES:
            mismatches.append(f"{target}: direct table must be floating, got {base['dtype']}")
            continue
        if len(base_shape) != 2 or b_shape[0] != base_shape[0]:
            mismatches.append(f"{target}: base={base_shape}, A={a_shape}, B={b_shape}")
            continue
        if pair["component"] == "transformer" and str(base["dtype"]).upper() == "U32":
            bits = int(quantization_bits or 0)
            if bits in (4, 8):
                values_per_word = 32 // bits
                if a_shape[1] != base_shape[1] * values_per_word:
                    mismatches.append(f"{target}: base={base_shape}, A={a_shape}, bits={bits}")
        elif a_shape[1] != base_shape[1]:
            mismatches.append(f"{target}: base={base_shape}, A={a_shape}, B={b_shape}")
    if mismatches:
        raise ValueError("LTX-2 LoRA target shape mismatch: " + "; ".join(mismatches[:8]))
    return len(pairs)


def inspect_ltx2_lora(
    path: str | Path,
    *,
    transformer_path: str | Path | None = None,
    connector_path: str | Path | None = None,
    quantization_bits: int | None = None,
) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"LTX-2 LoRA does not exist: {resolved}")
    metadata, tensors = _read_safetensors_header(resolved)
    base_identity = _lora_base_identity(metadata)
    from .ltx2_identity import tass_requirement
    required_conditioning = tass_requirement(metadata)

    pairs = _collect_lora_pairs(tensors)

    ranks: Counter[int] = Counter()
    if required_conditioning is None:
        required_conditioning = msr_weight_requirement(resolved, len(pairs))
    layouts: Counter[str] = Counter()
    components: Counter[str] = Counter()
    shape_errors: list[str] = []
    for target, pair in pairs.items():
        a_shape = pair["A_shape"]
        b_shape = pair["B_shape"]
        if len(a_shape) != 2 or len(b_shape) != 2 or a_shape[0] <= 0 or a_shape[0] != b_shape[1]:
            shape_errors.append(f"{target}: A={a_shape}, B={b_shape}")
        else:
            ranks[a_shape[0]] += 1
        layouts[pair["layout"]] += 1
        components[pair["component"]] += 1
    if shape_errors:
        raise ValueError("LTX-2 LoRA rank/shape mismatch: " + "; ".join(shape_errors[:8]))
    alpha_scales = _read_lora_alpha_scales(resolved, tensors, pairs)

    targets = set(pairs)
    specialized, classification_source = _specialized_lora_kind(metadata, resolved)
    structural_dmd = _is_distillation_lora(metadata, targets)
    if specialized in (None, "distillation") and not structural_dmd and _is_declared_distillation_lora(metadata, targets):
        kind = "distillation"
        normal_compatible = False
        classification_source = "declared_distillation_and_target_signature"
    elif specialized == "distillation" and structural_dmd:
        kind = "distillation"
        normal_compatible = False
        classification_source = "metadata_and_target_signature"
    elif specialized is not None:
        kind = specialized
        normal_compatible = False
    elif structural_dmd:
        kind = "distillation"
        normal_compatible = False
        classification_source = "metadata_and_target_signature"
    else:
        has_audio = any(target.startswith("audio_") for target in targets) or any(
            marker in target
            for target in targets
            for marker in (".audio_", ".audio_to_video_", ".video_to_audio_", ".audio_ff.")
        )
        kind = "standard_audio_video" if has_audio else "standard_video"
        normal_compatible = True
        classification_source = "header_structure"

    mapped_target_count = None
    if transformer_path is not None and (normal_compatible or kind == "distillation"):
        mapped_target_count = _validate_lora_target_coverage(
            pairs,
            transformer_path,
            connector_path,
            quantization_bits,
        )
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "kind": kind,
        "normal_stack_compatible": normal_compatible,
        "required_conditioning": required_conditioning,
        "classification_source": classification_source,
        "base_identity": base_identity,
        "pair_count": len(pairs),
        "direct_parameter_count": sum(bool(_DIRECT_LORA_TARGET.fullmatch(t)) for t in targets),
        "mapped_target_count": mapped_target_count,
        "rank_distribution": dict(sorted(ranks.items())),
        "layout_counts": dict(sorted(layouts.items())),
        "alpha_count": sum(1 for pair in pairs.values() if "alpha_key" in pair),
        "alpha_scale_range": [min(alpha_scales), max(alpha_scales)] if alpha_scales else None,
        "component_pair_counts": dict(sorted(components.items())),
        "has_audio_targets": kind == "standard_audio_video",
        "file_identity": {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns},
    }


def append_ltx2_lora(model: dict[str, Any], path: str | Path, strength: float) -> dict[str, Any]:
    if not isinstance(model, dict) or model.get("model_family") != MODEL_FAMILY:
        raise ValueError("LTX-2 LoRA requires an LTX-2 model handle.")
    if model.get("model_version") == "2.5":
        from .ltx25_lora import append_lora
        return append_lora(model, path, strength)
    pipeline_contract = str(model.get("pipeline_contract") or "")
    if pipeline_contract not in EXECUTABLE_PIPELINE_CONTRACTS:
        raise ValueError(
            f"LTX-2 LoRA cannot attach to pipeline_contract={pipeline_contract or 'unknown'}."
        )
    strength = float(strength)
    if not math.isfinite(strength):
        raise ValueError("LTX-2 LoRA strength must be finite.")
    if strength == 0.0:
        return model

    transformer = model.get("transformer")
    if not transformer:
        raise ValueError("LTX-2 model handle is missing its manifest-resolved transformer.")
    connector = model.get("connector") or str(Path(str(model.get("model_dir") or "")) / "connector.safetensors")
    contract = inspect_ltx2_lora(
        path,
        transformer_path=transformer,
        connector_path=connector,
        quantization_bits=model.get("quantization_bits"),
    )
    kind = contract["kind"]
    if kind == "distillation":
        if contract.get("component_pair_counts", {}).get("connector"):
            raise ValueError("Transient Distill adapters currently target the transformer, not Gemma/connectors.")
        if pipeline_contract != "dev_cfg" and not is_workflow_source(model):
            raise ValueError(
                "LTX-2 distillation LoRA requires an unpatched dev_cfg base; "
                f"model declares {pipeline_contract or 'unknown'}."
            )
        if contract.get("classification_source") not in {
            "metadata_and_target_signature", "declared_distillation_and_target_signature"
        }:
            raise ValueError(
                "LTX-2 transient DMD requires declared LTX-2.3 distillation "
                "metadata and compatible audio/video AdaLN targets."
            )
        if model.get("runtime_dmd") is not None:
            raise ValueError("LTX-2 distillation LoRA is already attached to this model handle.")
        clone = dict(model)
        clone["runtime_dmd"] = {**contract, "strength": strength}
        clone["execution_pipeline_contract"] = TRANSIENT_DMD_PIPELINE_CONTRACT
        clone["distilled_sampler_compatible"] = True
        return clone
    if kind not in NORMAL_LORA_KINDS:
        raise ValueError(
            f"LTX-2 specialized adapter kind={kind} requires its dedicated conditioning contract."
        )

    existing = list(model.get("loras") or ())
    if any(entry.get("path") == contract["path"] for entry in existing):
        raise ValueError(f"LTX-2 LoRA is already attached: {contract['path']}")
    clone = dict(model)
    clone["loras"] = [*existing, {**contract, "strength": strength}]
    return clone


def runtime_dmd_path(model: dict[str, Any]) -> tuple[str, float] | None:
    if not isinstance(model, dict) or model.get("model_family") != MODEL_FAMILY:
        raise ValueError("LTX-2 runtime DMD resolution requires an LTX-2 model handle.")
    entry = model.get("runtime_dmd")
    if entry is None:
        return None
    if not isinstance(entry, dict) or entry.get("kind") != "distillation":
        raise ValueError("LTX-2 runtime DMD descriptor is invalid.")
    if model.get("pipeline_contract") != "dev_cfg" and not is_workflow_source(model):
        raise ValueError("LTX-2 runtime DMD requires an unpatched dev_cfg source package.")
    if model.get("execution_pipeline_contract") != TRANSIENT_DMD_PIPELINE_CONTRACT:
        raise ValueError("LTX-2 runtime DMD execution contract is missing or contradictory.")
    strength = float(entry.get("strength", float("nan")))
    if not math.isfinite(strength):
        raise ValueError("LTX-2 runtime DMD strength must be finite.")
    path = Path(str(entry.get("path") or "")).resolve()
    if not path.is_file():
        raise ValueError(f"Attached LTX-2 distillation LoRA no longer exists: {path}")
    stat = path.stat()
    identity = dict(entry.get("file_identity") or {})
    if identity != {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}:
        raise ValueError(f"Attached LTX-2 distillation LoRA changed after inspection: {path}")
    return str(path), strength


def runtime_lora_paths(model: dict[str, Any]) -> list[tuple[str, float]]:
    if not isinstance(model, dict) or model.get("model_family") != MODEL_FAMILY:
        raise ValueError("LTX-2 runtime LoRA resolution requires an LTX-2 model handle.")
    resolved: list[tuple[str, float]] = []
    for entry in model.get("loras") or ():
        if entry.get("required_conditioning"):
            from .ltx2_identity import CONTRACT, DISTILLED_PROFILES
            hybrid = (model.get("msr_faceid_contract") == MSR_HYBRID_CONTRACT
                      and model.get("msr_contract") == MSR_CONTRACT
                      and supports_distilled_base(model))
            if entry["required_conditioning"] == MSR_CONTRACT:
                require_msr_lab()
                if model.get("msr_contract") != MSR_CONTRACT or not supports_distilled_base(model):
                    raise ValueError("This LTX LoRA needs Licon MSR Reference (Lab), not ordinary T2V/I2V.")
            elif (entry["required_conditioning"] != CONTRACT
                    or model.get("model_version") == "2.5"
                    or not (hybrid or (model.get("best_faceid_contract") == CONTRACT
                                       and (model.get("pipeline_contract") == "dev_cfg"
                                            or (is_workflow_source(model)
                                                and model.get("best_faceid_profile") == "portrait conditioning (experimental)")
                                            or (supports_distilled_base(model)
                                                and model.get("best_faceid_profile") in DISTILLED_PROFILES))))):
                raise ValueError("This LTX LoRA needs LTX FaceID Conditioning / Best-FaceID Reference, not ordinary T2V/I2V.")
        path = Path(str(entry.get("path") or "")).resolve()
        if not path.is_file():
            raise ValueError(f"Attached LTX-2 LoRA no longer exists: {path}")
        stat = path.stat()
        identity = dict(entry.get("file_identity") or {})
        if identity != {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}:
            raise ValueError(f"Attached LTX-2 LoRA changed after inspection: {path}")
        if entry.get("kind") not in NORMAL_LORA_KINDS:
            raise ValueError(f"Non-normal LTX-2 adapter reached the runtime stack: {path}")
        resolved.append((str(path), float(entry["strength"])))
    return resolved
