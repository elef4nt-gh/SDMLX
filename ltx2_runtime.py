from __future__ import annotations

import gc
from functools import partial
import json
import math
import os
import shutil
import tempfile
import threading
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .ltx2_contract import (
    DISTILLED_PIPELINE_CONTRACTS,
    KEYFRAME_PIPELINE_CONTRACT,
    MODEL_FAMILY,
    WORKFLOW_PIPELINE_CONTRACT,
    is_workflow_source,
    TRANSIENT_DMD_PIPELINE_CONTRACT,
    ltx2_lora_tensor_plan,
    runtime_dmd_path,
    runtime_lora_paths,
    validate_ltx2_frame_count,
)
from .ltx2_runtime_bootstrap import validate_ltx2_runtime


RIFE_MODEL_REPO = "mlx-community/RIFE-4.25"
RIFE_MODEL_REVISION = "6b650eaa5664aab280119511fe944861491aa15e"
RIFE_MODEL_FILES = ("config.json", "model.safetensors", "README.md")
RIFE_REQUIRED_FILES = ("config.json", "model.safetensors")

_PROGRESS_LOCK = threading.Lock()
_RIFE_MODEL_LOCK = threading.Lock()
_RIFE_MODEL = None
_COMPONENT_FILES = {
    "spatial_upscaler_x2_v1_1": "spatial_upscaler_x2_v1_1.safetensors",
}
_UPSCALER_CONFIG_FILE = "spatial_upscaler_x2_v1_1_config.json"
_NUMPY_DTYPES = {
    "U32": np.dtype("<u4"),
    "F16": np.dtype("<f2"),
    "F32": np.dtype("<f4"),
    "F64": np.dtype("<f8"),
    "BF16": np.dtype("<u2"),
}

LTX2_SAMPLING_MODE_STANDARD = "model standard"
LTX2_SAMPLING_MODE_DEV_CUSTOM = "dev custom"
LTX2_SAMPLING_MODE_DISTILLED_CUSTOM = "distilled custom"
LTX2_SAMPLING_MODE_DISTILLED_COMFY = "distilled comfy"
LTX2_DEV_DEFAULT_STEPS = 30
LTX2_DEV_DEFAULT_CFG_SCALE = 3.0
LTX2_DEV_DEFAULT_STG_SCALE = 1.0
LTX2_KEYFRAME_STAGE1_STEPS = 20
LTX2_KEYFRAME_STAGE2_STEPS = 3


def _resolve_path(value: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(value)))).resolve()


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


def validate_runtime_versions(version_getter=None) -> None:
    validate_ltx2_runtime(version_getter)


def snap_one_stage_dimensions(width: int, height: int) -> tuple[int, int]:
    width = max(32, (int(width) // 32) * 32)
    height = max(32, (int(height) // 32) * 32)
    return width, height


def interpolate_rife_frame_array(
    frames: Any,
    multiplier: int,
    scale: float,
    interpolate_pair,
    progress_update=None,
):
    source = np.asarray(frames)
    if source.ndim != 4 or source.shape[-1] < 3:
        raise ValueError(f"RIFE input must be an NxHxWxRGB image batch, got {source.shape}.")
    if source.shape[0] < 2:
        raise ValueError("RIFE interpolation requires at least two frames.")

    multiplier = int(multiplier)
    if multiplier < 2:
        raise ValueError("RIFE multiplier must be at least 2.")
    scale = float(scale)
    if scale not in (0.25, 0.5, 1.0, 2.0, 4.0):
        raise ValueError(f"Unsupported RIFE scale: {scale}.")

    source = np.clip(source[..., :3], 0.0, 1.0).astype(np.float32, copy=False)
    count, height, width, _ = source.shape
    output = np.empty(((count - 1) * multiplier + 1, height, width, 3), dtype=np.float32)
    output[::multiplier] = source

    frame0 = np.rint(source[0] * 255.0).astype(np.uint8)
    for pair_index in range(count - 1):
        frame1 = np.rint(source[pair_index + 1] * 255.0).astype(np.uint8)
        for step in range(1, multiplier):
            middle = np.asarray(
                interpolate_pair(frame0, frame1, step / multiplier, scale)
            )
            if middle.shape != (height, width, 3) or middle.dtype != np.uint8:
                raise RuntimeError(
                    "RIFE returned an invalid intermediate frame: "
                    f"shape={middle.shape}, dtype={middle.dtype}."
                )
            output[pair_index * multiplier + step] = middle.astype(np.float32) / 255.0
            if progress_update is not None:
                progress_update()
        frame0 = frame1

    if not np.isfinite(output).all():
        raise RuntimeError("RIFE returned NaN or Inf pixels.")
    return output


def resolve_rife_weights_dir(snapshot_download_fn=None) -> str:
    if snapshot_download_fn is None:
        from huggingface_hub import snapshot_download as snapshot_download_fn
    from huggingface_hub.errors import LocalEntryNotFoundError

    download_args = {
        "repo_id": RIFE_MODEL_REPO,
        "revision": RIFE_MODEL_REVISION,
        "allow_patterns": RIFE_MODEL_FILES,
    }
    try:
        weights_dir = snapshot_download_fn(**download_args, local_files_only=True)
    except LocalEntryNotFoundError:
        weights_dir = None
    if weights_dir is not None:
        root = Path(weights_dir)
        if all((root / name).is_file() for name in RIFE_REQUIRED_FILES):
            return str(root)
    return snapshot_download_fn(**download_args)


def resolve_ltx_ffmpeg(system_lookup=None, bundled_lookup=None) -> str:
    if system_lookup is None:
        system_lookup = shutil.which
    path = system_lookup("ffmpeg")
    if path:
        return str(path)

    if bundled_lookup is None:
        try:
            import imageio_ffmpeg
        except Exception:
            bundled_lookup = lambda: None
        else:
            bundled_lookup = imageio_ffmpeg.get_ffmpeg_exe
    path = bundled_lookup()
    if path:
        return str(path)
    raise RuntimeError(
        "LTX-2 image conditioning requires ffmpeg with libx264. "
        "Install the declared imageio-ffmpeg dependency."
    )


def configure_ltx_image_ffmpeg(media_io_module=None, resolver=None) -> str:
    if media_io_module is None:
        import ltx_pipelines_mlx.utils.media_io as media_io_module
    if resolver is None:
        resolver = resolve_ltx_ffmpeg
    path = resolver()
    media_io_module.find_ffmpeg = lambda: path
    return path


def _prepare_keyframe_images(keyframes: list[dict[str, Any]]) -> list[Any]:
    # Comfy Desktop may not expose Homebrew in PATH. Resolve the declared
    # imageio-ffmpeg fallback before the keyframe pipeline performs CRF-33.
    configure_ltx_image_ffmpeg()
    return [
        _comfy_image_to_pil(item["image"], f"keyframe {item['source_slot']}")
        for item in keyframes
    ]


def _get_rife_model():
    global _RIFE_MODEL
    with _RIFE_MODEL_LOCK:
        if _RIFE_MODEL is None:
            from ._vendor.rife_mlx.utils.weights import build_model

            weights_dir = resolve_rife_weights_dir()
            _RIFE_MODEL = build_model("4.25", weights_dir=weights_dir)
    return _RIFE_MODEL


def run_rife_interpolation(images: Any, multiplier: int, scale: float):
    import torch

    try:
        images_cpu = images.detach().cpu()
    except Exception as exc:
        raise ValueError(f"RIFE input is not a Comfy IMAGE tensor: {exc}") from exc
    if images_cpu.dtype != torch.float32:
        images_cpu = images_cpu.float()
    source = np.asarray(images_cpu.numpy())

    model = _get_rife_model()
    from ._vendor.rife_mlx.pipeline_mlx import interpolate_pair

    total = (int(source.shape[0]) - 1) * (int(multiplier) - 1)
    try:
        import comfy.utils

        progress = comfy.utils.ProgressBar(total)
        progress_update = lambda: progress.update(1)
    except Exception:
        progress_update = None

    output = interpolate_rife_frame_array(
        source,
        multiplier,
        scale,
        lambda frame0, frame1, timestep, pyramid_scale: interpolate_pair(
            model,
            frame0,
            frame1,
            timestep=timestep,
            scale=pyramid_scale,
        ),
        progress_update=progress_update,
    )
    return torch.from_numpy(np.ascontiguousarray(output))


class _SafetensorsReader:
    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        self._handle = None
        self._data_start = 0
        self._tensors: dict[str, dict[str, Any]] = {}

    def __enter__(self):
        self._handle = self.path.open("rb")
        header_length = int.from_bytes(self._handle.read(8), "little")
        header = json.loads(self._handle.read(header_length))
        header.pop("__metadata__", None)
        self._data_start = 8 + header_length
        self._tensors = header
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._handle is not None:
            self._handle.close()
        self._handle = None

    def numpy(self, key: str) -> np.ndarray:
        if self._handle is None:
            raise RuntimeError("Safetensors reader is not open.")
        try:
            spec = self._tensors[key]
            dtype_name = str(spec["dtype"]).upper()
            dtype = _NUMPY_DTYPES[dtype_name]
            shape = tuple(int(item) for item in spec["shape"])
            start, end = (int(item) for item in spec["data_offsets"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid LTX-2 LoRA tensor entry {key!r} in {self.path}") from exc

        element_count = math.prod(shape) if shape else 1
        expected_bytes = element_count * dtype.itemsize
        if end - start != expected_bytes:
            raise ValueError(f"Invalid LTX-2 LoRA tensor size for {key!r} in {self.path}")
        self._handle.seek(self._data_start + start)
        raw = self._handle.read(expected_bytes)
        if len(raw) != expected_bytes:
            raise ValueError(f"Truncated LTX-2 LoRA tensor {key!r} in {self.path}")
        array = np.frombuffer(raw, dtype=dtype, count=element_count).reshape(shape)
        if dtype_name == "BF16":
            array = (array.astype(np.uint32) << 16).view(np.float32)
        elif dtype_name == "F64":
            array = array.astype(np.float32)
        return np.array(array, copy=True)

    def scalar(self, key: str) -> float:
        value = float(self.numpy(key).reshape(-1)[0])
        if not math.isfinite(value):
            raise ValueError(f"LTX-2 LoRA alpha is not finite: {key}")
        return value


def _normalized_component_state(path: str, component: str):
    import mlx.core as mx
    from ltx_core_mlx.loader.primitives import StateDict

    plan = ltx2_lora_tensor_plan(path)
    selected = [pair for pair in plan.values() if pair["component"] == component]
    if not selected:
        return None

    state: dict[str, Any] = {}
    size = 0
    dtypes = set()
    with _SafetensorsReader(path) as reader:
        for pair in selected:
            target = str(pair["target"])
            prefix = target.removesuffix(".weight")
            matrix_a = mx.array(reader.numpy(str(pair["A_key"])))
            matrix_b = mx.array(reader.numpy(str(pair["B_key"])))
            alpha_key = pair.get("alpha_key")
            if alpha_key is not None:
                rank = int(pair["A_shape"][0])
                alpha_scale = reader.scalar(str(alpha_key)) / rank
                matrix_b = matrix_b.astype(mx.float32) * alpha_scale
            state[f"{prefix}.lora_A.weight"] = matrix_a
            state[f"{prefix}.lora_B.weight"] = matrix_b
            size += matrix_a.nbytes + matrix_b.nbytes
            dtypes.update((matrix_a.dtype, matrix_b.dtype))
    return StateDict(sd=state, size=size, dtype=dtypes)


def fuse_ltx2_component_loras(
    base_weights: dict[str, Any],
    pending_loras: list[tuple[str, float]],
    component: str,
) -> dict[str, Any]:
    if component not in {"transformer", "connector"}:
        raise ValueError(f"Unsupported LTX-2 LoRA component: {component}")

    from ltx_core_mlx.loader.fuse_loras import apply_loras
    from ltx_core_mlx.loader.primitives import LoraStateDictWithStrength, StateDict

    lora_states = []
    for path, strength in pending_loras:
        state = _normalized_component_state(path, component)
        if state is not None:
            lora_states.append(LoraStateDictWithStrength(state_dict=state, strength=float(strength)))
    if not lora_states:
        return base_weights

    size = sum(value.nbytes for value in base_weights.values() if value is not None)
    dtypes = {value.dtype for value in base_weights.values() if value is not None}
    model_state = StateDict(sd=base_weights, size=size, dtype=dtypes)
    return apply_loras(model_sd=model_state, lora_sd_and_strengths=lora_states).sd


def _merge_connector_supplement(
    base_weights: dict[str, Any],
    donor_weights: dict[str, Any],
    supplement_keys: tuple[str, ...] | list[str],
) -> dict[str, Any]:
    combined = dict(base_weights)
    for full_key in supplement_keys:
        key = str(full_key).removeprefix("connector.")
        if key in combined:
            raise ValueError(f"LTX-2 connector supplement would replace a base tensor: {full_key}")
        if key not in donor_weights:
            raise ValueError(f"LTX-2 connector donor is missing the declared tensor: {full_key}")
        combined[key] = donor_weights[key]
    return combined


def _load_connector_supplement_weights(
    donor_connector: str | Path,
    supplement_keys: tuple[str, ...] | list[str],
) -> dict[str, Any]:
    import mlx.core as mx

    raw = mx.load(str(donor_connector))
    selected: dict[str, Any] = {}
    for full_key in supplement_keys:
        full_key = str(full_key)
        if full_key not in raw:
            raise ValueError(f"LTX-2 connector donor is missing the declared tensor: {full_key}")
        selected[full_key.removeprefix("connector.")] = raw[full_key]
    return selected


def _runtime_connector_supplement(model: dict[str, Any]) -> dict[str, Any] | None:
    contract = model.get("connector_runtime_contract")
    if contract is None:
        if not isinstance(model.get("runtime_dmd"), dict):
            return None
        base_connector = _resolve_path(str(model.get("model_dir") or "")) / "connector.safetensors"
        donor_connector = _transient_dmd_upscaler_dir(model) / "connector.safetensors"
        expected_keys = None
    elif not isinstance(contract, dict):
        raise ValueError("LTX-2 connector runtime contract must be a mapping.")
    elif contract.get("mode") == "base_complete":
        return None
    elif contract.get("mode") == "base_plus_ltx23_aggregates":
        base_connector = Path(
            str(
                contract.get("base_connector")
                or (_resolve_path(str(model.get("model_dir") or "")) / "connector.safetensors")
            )
        ).expanduser().resolve()
        donor_connector = Path(str(contract.get("donor_connector") or "")).expanduser().resolve()
        expected_keys = tuple(contract.get("supplement_keys") or ())
        if not expected_keys:
            raise ValueError("LTX-2 connector supplement contract has no declared tensors.")
    else:
        raise ValueError(
            "Unsupported LTX-2 connector runtime contract: "
            f"{contract.get('mode') or 'unknown'}."
        )
    from .ltx2_conversion.dmd import distilled_connector_plan

    plan = distilled_connector_plan(base_connector, donor_connector)
    if expected_keys is not None and tuple(plan["supplement_keys"]) != expected_keys:
        raise ValueError(
            "LTX-2 connector supplement changed after model load: "
            f"expected={list(expected_keys)}, actual={list(plan['supplement_keys'])}."
        )
    return plan if plan["supplement_keys"] else None


def _install_connector_lora_loader(
    pipeline: Any,
    pending_loras: list[tuple[str, float]],
    *,
    connector_supplement: dict[str, Any] | None = None,
) -> None:
    prompt_encoder = pipeline.prompt_encoder
    if prompt_encoder._feature_extractor is not None:
        raise RuntimeError("LTX-2 connector LoRA must be configured before prompt encoding.")

    def load_with_connector_loras() -> None:
        import mlx.core as mx
        from ltx_core_mlx.text_encoders.gemma.encoders.base_encoder import GemmaLanguageModel
        from ltx_core_mlx.text_encoders.gemma.feature_extractor import GemmaFeaturesExtractorV2
        from ltx_core_mlx.utils.memory import aggressive_cleanup
        from ltx_core_mlx.utils.weights import load_split_safetensors

        if prompt_encoder._text_encoder is None:
            prompt_encoder._text_encoder = GemmaLanguageModel()
            prompt_encoder._text_encoder.load(prompt_encoder.gemma_model_id)
            aggressive_cleanup()

        if prompt_encoder._feature_extractor is None:
            feature_extractor = GemmaFeaturesExtractorV2()
            connector_weights = load_split_safetensors(
                prompt_encoder.model_dir / "connector.safetensors",
                prefix="connector.",
            )
            if connector_supplement is not None:
                donor_weights = _load_connector_supplement_weights(
                    connector_supplement["donor_connector"],
                    connector_supplement["supplement_keys"],
                )
                connector_weights = _merge_connector_supplement(
                    connector_weights,
                    donor_weights,
                    connector_supplement["supplement_keys"],
                )
            connector_weights = fuse_ltx2_component_loras(
                connector_weights,
                pending_loras,
                "connector",
            )
            feature_extractor.connector.load_weights(list(connector_weights.items()))
            mx.eval(feature_extractor.connector.parameters())
            prompt_encoder._feature_extractor = feature_extractor
            aggressive_cleanup()

    prompt_encoder.load = load_with_connector_loras


def configure_ltx2_runtime_loras(pipeline: Any, model: dict[str, Any]) -> list[tuple[str, float]]:
    pending = runtime_lora_paths(model)
    connector_supplement = _runtime_connector_supplement(model)
    from .ltx2_prompt_cache import encode
    entries = list(model.get("loras") or ())
    patch_connector = bool(connector_supplement) or any(
        entry.get("component_pair_counts", {}).get("connector") for entry in entries)
    pipeline.text_context_cache = partial(
        encode, adapters=tuple(pending) if patch_connector else (), supplement=connector_supplement)
    if not pending and connector_supplement is None:
        return pending

    compatibility_required = any(
        entry.get("alpha_count")
        or entry.get("layout_counts", {}).get("down_up")
        or entry.get("component_pair_counts", {}).get("connector")
        or entry.get("direct_parameter_count")
        for entry in entries
    )
    pipeline._pending_loras = pending
    if compatibility_required:
        if bool(getattr(pipeline, "low_ram_streaming", False)):
            raise ValueError(
                "LTX-2 down/up, alpha, connector, and direct-parameter LoRAs are not yet supported "
                "with low-RAM streaming."
            )

        def fuse_transformer(weights: dict[str, Any], active_loras: list[tuple[str, float]]):
            return fuse_ltx2_component_loras(weights, active_loras, "transformer")

        pipeline._fuse_pending_loras = fuse_transformer
    if patch_connector:
        _install_connector_lora_loader(
            pipeline,
            pending,
            connector_supplement=connector_supplement,
        )
    return pending


def require_ltx2_handle(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("model_family") != MODEL_FAMILY:
        raise ValueError(f"{label} must be an LTX-2 handle.")
    return value


def is_workflow_execution(model, route=None):
    execution = model.get("execution_pipeline_contract") if isinstance(model, dict) else None
    return (isinstance(model, dict) and model.get("model_family") == MODEL_FAMILY
            and str(model.get("model_version") or "").startswith("2.3")
            and model.get("pipeline_contract") in {WORKFLOW_PIPELINE_CONTRACT, "dev_cfg", "native_distilled", "merged_distilled"}
            and model.get("runtime_dmd") is None
            and execution in ({"workflow_" + route} if route else {"workflow_dev", "workflow_distilled"}))


def select_workflow_execution(model, sampling_mode):
    """Choose an execution recipe, without relabeling the checkpoint's training.

    Previously working typed combinations and legacy aliases stay untouched.
    Neutral imports / explicit public cross-recipes bind execution only; that
    choice also joins the existing session identity, never the source package.
    """
    mode = str(sampling_mode or "").strip().lower()
    if not is_workflow_source(model):
        # Public explicit recipes can run compatible known weights too. Keep
        # every previously working combination and all legacy aliases exact.
        if (not isinstance(model, dict) or model.get("model_family") != MODEL_FAMILY
                or not str(model.get("model_version") or "").startswith("2.3")
                or model.get("runtime_dmd") is not None):
            return model
        source = model.get("pipeline_contract")
        current = model.get("execution_pipeline_contract", source)
        if source not in {"dev_cfg", *DISTILLED_PIPELINE_CONTRACTS} or current not in {
                source, "workflow_dev", "workflow_distilled"}:
            return model  # Existing contradiction checks remain authoritative.
        if mode in {"distilled", "custom distilled"} and source == "dev_cfg":
            raise ValueError("LTX Dev checkpoint selected with a distilled sampler profile but no DMD LoRA. "
                             "Connect a compatible DMD LoRA for distilled sampling, or select dev or custom dev in the sampler.")
        if mode in {"dev", "custom dev"} and source in DISTILLED_PIPELINE_CONTRACTS:
            return {**model, "execution_pipeline_contract": "workflow_dev"}
        if current.startswith("workflow_") and mode in {"dev", "custom dev", "distilled", "custom distilled"}:
            # A newly selected recipe matching the original source no longer
            # needs an override. Never persist this rebinding in the package.
            clone = dict(model);clone.pop("execution_pipeline_contract", None)
            return clone
        return model
    if mode in {"dev", "custom dev", LTX2_SAMPLING_MODE_DEV_CUSTOM}:
        execution = "workflow_dev"
        if model.get("runtime_dmd") is not None:
            raise ValueError("Dev execution with an attached Distill adapter is not implemented; select distilled or remove the adapter.")
    elif mode in {"distilled", "standard", "custom", "custom distilled",
                  LTX2_SAMPLING_MODE_STANDARD, LTX2_SAMPLING_MODE_DISTILLED_CUSTOM,
                  LTX2_SAMPLING_MODE_DISTILLED_COMFY}:
        execution = (TRANSIENT_DMD_PIPELINE_CONTRACT if model.get("runtime_dmd") is not None
                     else "workflow_distilled")
    else:
        raise ValueError(f"Unsupported LTX workflow sampling recipe: {sampling_mode!r}")
    current = model.get("execution_pipeline_contract", WORKFLOW_PIPELINE_CONTRACT)
    if current not in {WORKFLOW_PIPELINE_CONTRACT, "workflow_dev", "workflow_distilled",
                       TRANSIENT_DMD_PIPELINE_CONTRACT}:
        raise ValueError("Neutral LTX source received contradictory execution metadata.")
    return model if current == execution else {**model, "execution_pipeline_contract": execution}


def validate_workflow_capabilities(model, plan):
    if (not (is_workflow_source(model) or is_workflow_execution(model))
            or plan.get("resolution_mode", "Half → Full") == "Full"):
        return
    if model.get("runtime_dmd") is not None:
        _transient_dmd_upscaler_dir(model)
    else:
        from .ltx2_contract import validate_ltx2_upscaler_model_dir
        try:
            validate_ltx2_upscaler_model_dir(model["model_dir"])
        except (OSError, ValueError) as exc:
            raise ValueError("LTX Half → Full could not use spatial upscaler 1.1 in the selected model package. "
                             "Without a DMD LoRA, this route checks the model package itself; "
                             "a DMD LoRA can use its separately assigned upscaler donor. "
                             "Check the package's upscaler weights and configuration, or select Full. "
                             "The checkpoint's training variant is not the blocker.") from exc


def resolve_ltx2_sampler_request(
    model: dict[str, Any],
    sampling_mode: str,
    steps: int,
    cfg_scale: float,
    stg_scale: float,
) -> dict[str, Any]:
    model = require_ltx2_handle(model, "sdmlx_model")
    sampling_mode = str(sampling_mode or "").strip().lower()
    if sampling_mode not in {
        LTX2_SAMPLING_MODE_STANDARD,
        LTX2_SAMPLING_MODE_DEV_CUSTOM,
        LTX2_SAMPLING_MODE_DISTILLED_CUSTOM,
        LTX2_SAMPLING_MODE_DISTILLED_COMFY,
    }:
        raise ValueError(
            "LTX-2 sampling_mode must be model standard, dev custom, distilled custom or distilled comfy."
        )

    source_contract = str(model.get("pipeline_contract") or "")
    execution_contract = str(
        model.get("execution_pipeline_contract") or source_contract
    )
    if is_workflow_source(model):
        model = select_workflow_execution(model, sampling_mode)
        execution_contract = model["execution_pipeline_contract"]
        if execution_contract in {"workflow_distilled", TRANSIENT_DMD_PIPELINE_CONTRACT}:
            return {"route": "distilled", "source_contract": source_contract,
                    "execution_contract": execution_contract}
    if is_workflow_execution(model, "distilled"):
        return {"route": "distilled", "source_contract": source_contract,
                "execution_contract": execution_contract}
    if source_contract in DISTILLED_PIPELINE_CONTRACTS and not is_workflow_execution(model, "dev"):
        if execution_contract != source_contract or model.get("runtime_dmd") is not None:
            raise ValueError(
                "LTX-2 sampler received a contradictory pipeline contract: "
                f"source={source_contract}, execution={execution_contract}."
            )
        if sampling_mode not in (LTX2_SAMPLING_MODE_STANDARD, LTX2_SAMPLING_MODE_DISTILLED_CUSTOM, LTX2_SAMPLING_MODE_DISTILLED_COMFY):
            raise ValueError(
                "LTX-2 Distilled supports model standard (fixed 8+3) or distilled custom, not dev custom."
            )
        return {
            "route": "distilled",
            "source_contract": source_contract,
            "execution_contract": execution_contract,
        }

    if execution_contract == TRANSIENT_DMD_PIPELINE_CONTRACT:
        if source_contract != "dev_cfg" or not isinstance(model.get("runtime_dmd"), dict):
            raise ValueError(
                "LTX-2 sampler received a contradictory pipeline contract: "
                f"source={source_contract or 'unknown'}, "
                f"execution={execution_contract}."
            )
        if sampling_mode not in (LTX2_SAMPLING_MODE_STANDARD, LTX2_SAMPLING_MODE_DISTILLED_CUSTOM, LTX2_SAMPLING_MODE_DISTILLED_COMFY):
            raise ValueError(
                "LTX-2 Distilled supports model standard (fixed 8+3) or distilled custom, not dev custom."
            )
        return {
            "route": "distilled",
            "source_contract": source_contract,
            "execution_contract": execution_contract,
        }

    if ((source_contract != "dev_cfg" or execution_contract != "dev_cfg")
            and not is_workflow_execution(model, "dev")):
        raise ValueError(
            "LTX-2 sampler received an unsupported or contradictory pipeline contract: "
            f"source={source_contract or 'unknown'}, "
            f"execution={execution_contract or 'unknown'}."
        )

    if sampling_mode in (LTX2_SAMPLING_MODE_DISTILLED_CUSTOM, LTX2_SAMPLING_MODE_DISTILLED_COMFY):
        raise ValueError(f"{sampling_mode} needs a Distilled package or Dev plus official DMD0.5; a normal LoRA alone does not select Distilled execution.")
    if sampling_mode == LTX2_SAMPLING_MODE_STANDARD:
        steps = LTX2_DEV_DEFAULT_STEPS
        cfg_scale = LTX2_DEV_DEFAULT_CFG_SCALE
        stg_scale = LTX2_DEV_DEFAULT_STG_SCALE
    else:
        steps = int(steps)
        cfg_scale = float(cfg_scale)
        stg_scale = float(stg_scale)
        if steps < 1:
            raise ValueError("LTX-2 Dev steps must be at least 1.")
        if not math.isfinite(cfg_scale) or not math.isfinite(stg_scale):
            raise ValueError("LTX-2 Dev CFG and STG scales must be finite.")
        if cfg_scale < 0.0 or stg_scale < 0.0:
            raise ValueError("LTX-2 Dev CFG and STG scales must be non-negative.")

    return {
        "route": "dev",
        "source_contract": source_contract,
        "execution_contract": execution_contract,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "stg_scale": stg_scale,
    }


def resolve_ltx2_keyframe_sampler_request(
    model: dict[str, Any],
    sampling_mode: str,
) -> dict[str, Any]:
    model = require_ltx2_handle(model, "sdmlx_model")
    if str(sampling_mode or "").strip().lower() != LTX2_SAMPLING_MODE_STANDARD:
        raise ValueError("LTX-2 Keyframe Interpolation supports only model standard.")
    source_contract = str(model.get("pipeline_contract") or "")
    execution_contract = str(
        model.get("execution_pipeline_contract") or source_contract
    )
    if (
        source_contract != "dev_cfg"
        or execution_contract != TRANSIENT_DMD_PIPELINE_CONTRACT
        or not isinstance(model.get("runtime_dmd"), dict)
    ):
        raise ValueError(
            "LTX-2 Keyframe Interpolation requires an unmodified dev_cfg model "
            "with the validated transient DMD attached through SDMLX LoRA Loader."
        )
    return {
        "route": KEYFRAME_PIPELINE_CONTRACT,
        "stage1_steps": LTX2_KEYFRAME_STAGE1_STEPS,
        "stage2_steps": LTX2_KEYFRAME_STAGE2_STEPS,
        "cfg_scale": 3.0,
        "stg_scale": 1.0,
    }


def _conditioning_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        for key in ("text", "prompt"):
            text = value.get(key)
            if isinstance(text, str):
                return text
    raise ValueError("LTX-2 conditioning does not contain a text prompt.")


def resolve_gemma_model_id(model: dict[str, Any], positive: dict[str, Any]) -> str:
    model = require_ltx2_handle(model, "sdmlx_model")
    positive = require_ltx2_handle(positive, "positive")

    model_gemma = str(model.get("gemma_model_id") or "").strip()
    clip = positive.get("clip")
    conditioning_gemma = ""
    if isinstance(clip, dict):
        conditioning_gemma = str(clip.get("gemma_model_id") or "").strip()

    if model_gemma and conditioning_gemma:
        model_identity = os.path.realpath(os.path.expanduser(model_gemma))
        conditioning_identity = os.path.realpath(os.path.expanduser(conditioning_gemma))
        if model_identity != conditioning_identity:
            raise ValueError(
                "LTX-2 model and positive conditioning resolve different Gemma text encoders."
            )

    resolved = conditioning_gemma or model_gemma
    if not resolved:
        raise ValueError(
            "LTX-2 sampler requires a resolved Gemma text encoder. Connect SDMLX CLIP "
            "Loader with type=ltx2 through SDMLX CLIP Text Encode."
        )
    return resolved


@contextmanager
def _temporary_reference_image(image: Any) -> Iterator[str | None]:
    if image is None:
        yield None
        return

    from PIL import Image

    try:
        pixels = image[0].detach().cpu().float().numpy()
    except Exception as exc:
        raise ValueError(f"LTX-2 image input is not a Comfy IMAGE tensor: {exc}") from exc
    if pixels.ndim != 3 or pixels.shape[-1] < 3:
        raise ValueError(f"LTX-2 image input must be HxWxRGB, got {pixels.shape}.")
    pixels = np.rint(np.clip(pixels[..., :3], 0.0, 1.0) * 255.0).astype(np.uint8)

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            temp_path = handle.name
        Image.fromarray(pixels, mode="RGB").save(temp_path, format="PNG")
        yield temp_path
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)


def _comfy_image_to_pil(image: Any, label: str):
    from PIL import Image

    try:
        pixels = image[0].detach().cpu().float().numpy()
    except Exception as exc:
        raise ValueError(f"LTX-2 {label} is not a Comfy IMAGE tensor: {exc}") from exc
    if pixels.ndim != 3 or pixels.shape[-1] < 3:
        raise ValueError(f"LTX-2 {label} must be HxWxRGB, got {pixels.shape}.")
    pixels = np.rint(np.clip(pixels[..., :3], 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(pixels, mode="RGB")


@contextmanager
def _comfy_progress(total: int = 11) -> Iterator[None]:
    try:
        import comfy.utils
        import ltx_pipelines_mlx.utils.samplers as sampler_module
    except Exception:
        yield
        return

    progress = comfy.utils.ProgressBar(total)
    completed = 0

    def progress_iterator(iterable, *args, **kwargs):
        nonlocal completed
        for item in iterable:
            yield item
            completed += 1
            progress.update(1)

    with _PROGRESS_LOCK:
        original = sampler_module.tqdm
        sampler_module.tqdm = progress_iterator
        try:
            yield
        finally:
            sampler_module.tqdm = original


def _release_generation_components(pipeline: Any) -> None:
    try:
        pipeline.prompt_encoder.free()
    except Exception:
        pass
    try:
        pipeline.image_conditioner.free()
    except Exception:
        pass
    try:
        pipeline.upsampler = None
    except Exception:
        pass
    try:
        pipeline.dit = None
        pipeline._loaded = False
    except Exception:
        pass
    gc.collect()
    try:
        from ltx_core_mlx.utils.memory import aggressive_cleanup

        aggressive_cleanup()
    except Exception:
        pass


def _transient_dmd_upscaler_dir(model: dict[str, Any]) -> Path:
    entry = model.get("runtime_dmd")
    donor = _resolve_path(str(entry.get("upscaler_model_dir") or "")) if isinstance(entry, dict) else None
    if donor is None:
        raise ValueError("LTX-2 transient DMD handle is missing its explicit upscaler donor.")
    weight = donor / _COMPONENT_FILES["spatial_upscaler_x2_v1_1"]
    config_path = donor / _UPSCALER_CONFIG_FILE
    if not weight.is_file() or not config_path.is_file():
        raise ValueError(
            "LTX-2 transient DMD upscaler donor is missing the v1.1 weight or config."
        )
    payload = _read_json(config_path)
    config = payload.get("config") if isinstance(payload.get("config"), dict) else payload
    if int(config.get("in_channels") or 0) != 128 or int(config.get("mid_channels") or 0) != 1024:
        raise ValueError(
            "LTX-2 transient DMD requires the v1.1 spatial upscaler contract "
            "in_channels=128, mid_channels=1024."
        )
    return donor


def _install_transient_dmd_loader(pipeline: Any, model: dict[str, Any]) -> None:
    if bool(getattr(pipeline, "low_ram_streaming", False)):
        raise ValueError("LTX-2 transient DMD is not supported with low-RAM streaming.")
    transformer = _resolve_path(str(model.get("transformer") or ""))
    if not transformer.is_file():
        raise ValueError(f"LTX-2 transient DMD base transformer does not exist: {transformer}")
    upscaler_dir = _transient_dmd_upscaler_dir(model)

    def load_transient(self, *, full_resolution=False) -> None:
        # Match DistilledPipeline.load, including a warm Full -> Half switch
        # and reloading the donor upscaler after low-memory release. Never
        # reload the resident transformer or re-fuse adapters for this switch.
        if not self._loaded:
            if self.dit is None:
                self.dit = self._load_transformer_with_optional_streaming(transformer)
            self._load_vae_encoder()
        if not full_resolution and self.upsampler is None:
            original_model_dir = self.model_dir
            self.model_dir = upscaler_dir
            try:
                self._load_upsampler()
            finally:
                self.model_dir = original_model_dir
        self._loaded = True

    pipeline.load = types.MethodType(load_transient, pipeline)
    pipeline._sdmlx_transient_dmd = True


def _install_transient_dmd_upscaler_loader(pipeline: Any, model: dict[str, Any]) -> None:
    upscaler_dir = _transient_dmd_upscaler_dir(model)
    original_loader = pipeline._load_upsampler

    def load_upscaler_from_donor(self) -> None:
        original_model_dir = self.model_dir
        self.model_dir = upscaler_dir
        try:
            original_loader()
        finally:
            self.model_dir = original_model_dir

    pipeline._load_upsampler = types.MethodType(load_upscaler_from_donor, pipeline)


def _install_workflow_transformer_loader(pipeline, model):
    """Native Distilled load lifecycle, with the manifest-selected weight file."""
    transformer = _resolve_path(model["transformer"])
    if not transformer.is_file():
        raise ValueError(f"Missing manifest-resolved LTX transformer: {transformer}")
    def load_selected(self, *, full_resolution=False):
        if self._loaded:
            if not full_resolution and self.upsampler is None:
                self._load_upsampler()
            return
        if self.dit is None:
            self.dit = self._load_transformer_with_optional_streaming(transformer)
        self._load_vae_encoder()
        if self.upsampler is None and not full_resolution:
            self._load_upsampler()
        self._loaded = True
    pipeline.load = types.MethodType(load_selected, pipeline)


def configure_ltx2_pipeline_loras(pipeline: Any, model: dict[str, Any]) -> list[tuple[str, float]]:
    pending = configure_ltx2_runtime_loras(pipeline, model)
    dmd = runtime_dmd_path(model)
    if dmd is None:
        if is_workflow_execution(model, "distilled"):
            _install_workflow_transformer_loader(pipeline, model)
        return pending
    combined = [*pending, dmd]
    pipeline._pending_loras = combined
    # Community DMDs may use down/up keys, scalar alpha or reduced ranks.
    # Use the same normalization as ordinary adapters when actually needed.
    entry = model["runtime_dmd"]
    if entry.get("alpha_count") or entry.get("layout_counts", {}).get("down_up") or entry.get("direct_parameter_count"):
        pipeline._fuse_pending_loras = lambda weights, active: fuse_ltx2_component_loras(weights, active, "transformer")
    _install_transient_dmd_loader(pipeline, model)
    return combined


def _decode_outputs(pipeline: Any, video_latent: Any, audio_latent: Any, frame_rate: float):
    import mlx.core as mx
    import torch

    waveform = pipeline.audio_decoder_block(audio_latent)
    mx.eval(waveform)
    waveform_np = np.array(waveform.astype(mx.float32), dtype=np.float32, copy=True)
    if waveform_np.ndim != 3 or waveform_np.shape[1] != 2 or waveform_np.shape[2] == 0:
        raise RuntimeError(f"LTX-2 audio decoder returned an invalid stereo layout: {waveform_np.shape}")
    if not np.isfinite(waveform_np).all():
        raise RuntimeError("LTX-2 audio decoder returned NaN or Inf samples.")
    audio = {
        "waveform": torch.from_numpy(waveform_np),
        "sample_rate": 48000,
    }
    pipeline.audio_decoder_block.free()

    decoder = pipeline.video_decoder_block.load()
    try:
        from ltx_core_mlx.model.video_vae.video_vae import _compute_decode_tiling

        tiling = _compute_decode_tiling(video_latent.shape, frame_rate=frame_rate)
    except Exception:
        tiling = None

    frame_batches = []
    for chunk in decoder.tiled_decode(video_latent, tiling_config=tiling):
        mx.eval(chunk)
        chunk_np = np.array(chunk.astype(mx.float32), dtype=np.float32, copy=True)
        if not np.isfinite(chunk_np).all():
            raise RuntimeError("LTX-2 video decoder returned NaN or Inf pixels.")
        chunk_np = np.clip((chunk_np + 1.0) * 0.5, 0.0, 1.0)
        chunk_np = np.transpose(chunk_np[0], (1, 2, 3, 0))
        frame_batches.append(torch.from_numpy(np.ascontiguousarray(chunk_np)))
    pipeline.video_decoder_block.free()
    if not frame_batches:
        raise RuntimeError("LTX-2 video decoder returned no frames.")
    frames = torch.cat(frame_batches, dim=0)
    return frames, audio


def build_keyframe_run_contract(
    model: dict[str, Any],
    positive: dict[str, Any],
    negative: dict[str, Any],
    latent: dict[str, Any],
    vae: dict[str, Any],
    *,
    seed: int,
) -> dict[str, Any]:
    model = require_ltx2_handle(model, "sdmlx_model")
    positive = require_ltx2_handle(positive, "positive")
    negative = require_ltx2_handle(negative, "negative")
    latent = require_ltx2_handle(latent, "latent_image")
    vae = require_ltx2_handle(vae, "mlx_vae")
    resolve_ltx2_keyframe_sampler_request(model, LTX2_SAMPLING_MODE_STANDARD)
    dmd_path, dmd_strength = runtime_dmd_path(model) or (None, None)
    if dmd_path is None:
        raise ValueError("LTX-2 Keyframe Interpolation is missing its validated transient DMD.")
    if dmd_strength != 0.5:
        raise ValueError("Keyframe Interpolation retains its validated DMD strength=0.5 contract.")
    if latent.get("pipeline_contract") != KEYFRAME_PIPELINE_CONTRACT:
        raise ValueError("LTX-2 Keyframe runtime requires a keyframe_interpolation latent.")
    if vae.get("model_dir") != model.get("model_dir"):
        raise ValueError("LTX-2 requires model and codec components from the same package.")

    prompt = _conditioning_text(positive)
    if not prompt.strip():
        raise ValueError("LTX-2 prompt must not be empty.")
    negative_prompt = _conditioning_text(negative)
    frames = validate_ltx2_frame_count(int(latent["frames"]))
    frame_rate = float(latent["frame_rate"])
    if not math.isfinite(frame_rate) or frame_rate <= 0.0:
        raise ValueError("LTX-2 frame_rate must be a finite value greater than zero.")

    keyframes = list(latent.get("keyframes") or ())
    if len(keyframes) < 2:
        raise ValueError("LTX-2 Keyframe Interpolation requires at least start and end anchors.")
    expected_indices = [int(item.get("frame_index", -1)) for item in keyframes]
    if expected_indices != sorted(expected_indices) or len(set(expected_indices)) != len(expected_indices):
        raise ValueError("LTX-2 keyframe indices must be unique and chronologically sorted.")
    if expected_indices[0] != 0 or expected_indices[-1] != frames - 1:
        raise ValueError("LTX-2 keyframe anchors must cover pixel frames 0 through frames - 1.")
    if any(item.get("image") is None for item in keyframes):
        raise ValueError("LTX-2 keyframe anchors must contain connected images.")

    transformer_name = Path(str(model.get("transformer") or "")).name
    if not transformer_name:
        raise ValueError("LTX-2 Keyframe package is missing its manifest-resolved Dev transformer.")
    return {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "width": int(latent["width"]),
        "height": int(latent["height"]),
        "frames": frames,
        "frame_rate": frame_rate,
        "keyframes": keyframes,
        "seed": int(seed),
        "stage1_steps": LTX2_KEYFRAME_STAGE1_STEPS,
        "stage2_steps": LTX2_KEYFRAME_STAGE2_STEPS,
        "video_cfg_scale": 3.0,
        "audio_cfg_scale": 7.0,
        "stg_scale": 1.0,
        "rescale_scale": 0.7,
        "modality_scale": 3.0,
        "stg_blocks": [28],
        "transformer_name": transformer_name,
        "dmd_path": dmd_path,
        "dmd_strength": float(dmd_strength),
    }


def run_keyframe_pipeline(
    model: dict[str, Any],
    positive: dict[str, Any],
    negative: dict[str, Any],
    latent: dict[str, Any],
    vae: dict[str, Any],
    seed: int,
):
    gemma_model_id = resolve_gemma_model_id(model, positive)
    contract = build_keyframe_run_contract(
        model,
        positive,
        negative,
        latent,
        vae,
        seed=seed,
    )
    validate_runtime_versions()
    try:
        import mlx.core as mx
        from ltx_core_mlx.components.guiders import MultiModalGuiderParams
        from ltx_pipelines_mlx import KeyframeInterpolationPipeline
    except Exception as exc:
        raise RuntimeError(
            "The pinned LTX-2 MLX keyframe runtime bundled with SDMLX could not be loaded. "
            "Check the SDMLX installation and its declared Python dependencies."
        ) from exc

    keyframe_images = _prepare_keyframe_images(contract["keyframes"])
    pipeline = KeyframeInterpolationPipeline(
        model["model_dir"],
        gemma_model_id=gemma_model_id,
        low_memory=bool(model.get("low_memory", True)),
        low_ram_streaming=False,
        dev_transformer=contract["transformer_name"],
        distilled_lora=contract["dmd_path"],
        distilled_lora_strength=contract["dmd_strength"],
    )
    pipeline.verbose = False
    pipeline.video_decoder_block.verbose = False
    configure_ltx2_runtime_loras(pipeline, model)
    _install_transient_dmd_upscaler_loader(pipeline, model)

    keyframe_indices = [int(item["frame_index"]) for item in contract["keyframes"]]
    keyframe_strengths = [float(item["strength"]) for item in contract["keyframes"]]
    video_params = MultiModalGuiderParams(
        cfg_scale=contract["video_cfg_scale"],
        stg_scale=contract["stg_scale"],
        stg_blocks=contract["stg_blocks"],
        rescale_scale=contract["rescale_scale"],
        modality_scale=contract["modality_scale"],
    )
    audio_params = MultiModalGuiderParams(
        cfg_scale=contract["audio_cfg_scale"],
        stg_scale=contract["stg_scale"],
        stg_blocks=contract["stg_blocks"],
        rescale_scale=contract["rescale_scale"],
        modality_scale=contract["modality_scale"],
    )

    video_latent = None
    audio_latent = None
    try:
        with _comfy_progress(total=contract["stage1_steps"] + contract["stage2_steps"]):
            video_latent, audio_latent = pipeline.interpolate(
                prompt=contract["prompt"],
                negative_prompt=contract["negative_prompt"],
                keyframe_images=keyframe_images,
                keyframe_indices=keyframe_indices,
                keyframe_strengths=keyframe_strengths,
                height=contract["height"],
                width=contract["width"],
                num_frames=contract["frames"],
                frame_rate=contract["frame_rate"],
                seed=contract["seed"],
                stage1_steps=contract["stage1_steps"],
                stage2_steps=contract["stage2_steps"],
                cfg_scale=contract["video_cfg_scale"],
                video_guider_params=video_params,
                audio_guider_params=audio_params,
            )
        mx.eval(video_latent, audio_latent)
        _release_generation_components(pipeline)
        frames, audio = _decode_outputs(
            pipeline,
            video_latent,
            audio_latent,
            contract["frame_rate"],
        )
        generated = {
            "type": MODEL_FAMILY,
            "model_family": MODEL_FAMILY,
            "pipeline_contract": KEYFRAME_PIPELINE_CONTRACT,
            "source_pipeline_contract": model["pipeline_contract"],
            "execution_pipeline_contract": model["execution_pipeline_contract"],
            "video_latent": video_latent,
            "audio_latent": audio_latent,
            "width": int(frames.shape[2]),
            "height": int(frames.shape[1]),
            "frames": int(frames.shape[0]),
            "frame_rate": contract["frame_rate"],
            "seed": contract["seed"],
            "keyframe_indices": keyframe_indices,
        }
        if generated["frames"] != contract["frames"]:
            raise RuntimeError(
                f"LTX-2 decoded {generated['frames']} frames; expected {contract['frames']}."
            )
        if generated["width"] != contract["width"] or generated["height"] != contract["height"]:
            raise RuntimeError(
                "LTX-2 decoded geometry does not match the Keyframe Conditioning contract: "
                f"{generated['width']}x{generated['height']} vs "
                f"{contract['width']}x{contract['height']}."
            )
        return frames, audio, generated
    finally:
        _release_generation_components(pipeline)
        try:
            pipeline.audio_decoder_block.free()
            pipeline.video_decoder_block.free()
        except Exception:
            pass


def build_dev_run_contract(
    model: dict[str, Any],
    positive: dict[str, Any],
    negative: dict[str, Any],
    latent: dict[str, Any],
    vae: dict[str, Any],
    *,
    seed: int,
    steps: int,
    cfg_scale: float,
    stg_scale: float,
) -> dict[str, Any]:
    model = select_workflow_execution(require_ltx2_handle(model, "sdmlx_model"), LTX2_SAMPLING_MODE_DEV_CUSTOM)
    positive = require_ltx2_handle(positive, "positive")
    negative = require_ltx2_handle(negative, "negative")
    latent = require_ltx2_handle(latent, "latent_image")
    vae = require_ltx2_handle(vae, "mlx_vae")

    if (model.get("pipeline_contract") != "dev_cfg"
            and not is_workflow_source(model) and not is_workflow_execution(model, "dev")):
        raise ValueError(
            "LTX-2 Dev sampler requires pipeline_contract=dev_cfg; "
            f"package declares {model.get('pipeline_contract')!r}."
        )
    if vae.get("model_dir") != model.get("model_dir"):
        raise ValueError("LTX-2 requires model and codec components from the same package.")

    prompt = _conditioning_text(positive)
    if not prompt.strip():
        raise ValueError("LTX-2 prompt must not be empty.")
    if _conditioning_text(negative).strip():
        raise ValueError(
            "LTX-2 Dev custom negative text is not supported by the pinned 0.14.19 "
            "one-stage API; leave negative conditioning empty so the runtime uses its "
            "validated DEFAULT_NEGATIVE_PROMPT."
        )

    steps = int(steps)
    cfg_scale = float(cfg_scale)
    stg_scale = float(stg_scale)
    if steps < 1:
        raise ValueError("LTX-2 Dev steps must be at least 1.")
    if cfg_scale < 0.0 or stg_scale < 0.0:
        raise ValueError("LTX-2 Dev CFG and STG scales must be non-negative.")

    requested_width = int(latent.get("requested_width", latent["width"]))
    requested_height = int(latent.get("requested_height", latent["height"]))
    width, height = snap_one_stage_dimensions(requested_width, requested_height)
    frames = validate_ltx2_frame_count(int(latent["frames"]))
    frame_rate = float(latent["frame_rate"])
    if frame_rate <= 0.0:
        raise ValueError("LTX-2 frame_rate must be greater than zero.")

    transformer_name = Path(str(model.get("transformer") or "")).name
    if not transformer_name:
        raise ValueError("LTX-2 Dev package is missing its manifest-resolved transformer.")

    return {
        "prompt": prompt,
        "negative_prompt_contract": "runtime_default",
        "width": width,
        "height": height,
        "frames": frames,
        "frame_rate": frame_rate,
        "image": latent.get("image"),
        "image_strength": max(0.0, min(1.0, float(latent["image_strength"]))),
        "seed": int(seed),
        "steps": steps,
        "cfg_scale": cfg_scale,
        "stg_scale": stg_scale,
        "audio_cfg_scale": 7.0,
        "transformer_name": transformer_name,
    }


def run_dev_pipeline(
    model: dict[str, Any],
    positive: dict[str, Any],
    negative: dict[str, Any],
    latent: dict[str, Any],
    vae: dict[str, Any],
    seed: int,
    steps: int,
    cfg_scale: float,
    stg_scale: float,
    *,
    sigmas=None,
):
    from .ltx2_sampling import external_sigmas
    sigmas = external_sigmas(sigmas)
    if sigmas is not None:
        steps = len(sigmas) - 1
    gemma_model_id = resolve_gemma_model_id(model, positive)
    contract = build_dev_run_contract(
        model,
        positive,
        negative,
        latent,
        vae,
        seed=seed,
        steps=steps,
        cfg_scale=cfg_scale,
        stg_scale=stg_scale,
    )

    validate_runtime_versions()
    try:
        import mlx.core as mx
        from ltx_pipelines_mlx import TI2VidOneStagePipeline
    except Exception as exc:
        raise RuntimeError(
            "The pinned LTX-2 MLX runtime bundled with SDMLX could not be loaded. "
            "Check the SDMLX installation and its declared Python dependencies."
        ) from exc

    pipeline = TI2VidOneStagePipeline(
        model["model_dir"],
        gemma_model_id=gemma_model_id,
        low_memory=bool(model.get("low_memory", True)),
        low_ram_streaming=False,
        dev_transformer=contract["transformer_name"],
    )
    pipeline.verbose = False
    pipeline.video_decoder_block.verbose = False
    configure_ltx2_pipeline_loras(pipeline, model)

    video_latent = None
    audio_latent = None
    try:
        with _temporary_reference_image(contract["image"]) as image_path:
            image_inputs = None
            if image_path is not None:
                from ltx_pipelines_mlx.utils.args import ImageConditioningInput

                configure_ltx_image_ffmpeg()
                image_inputs = [
                    ImageConditioningInput(
                        path=image_path,
                        frame_idx=0,
                        strength=contract["image_strength"],
                    )
                ]
            with _comfy_progress(total=contract["steps"]):
                video_latent, audio_latent = pipeline.generate_one_stage_dev(
                    prompt=contract["prompt"],
                    height=contract["height"],
                    width=contract["width"],
                    num_frames=contract["frames"],
                    frame_rate=contract["frame_rate"],
                    seed=contract["seed"],
                    num_steps=contract["steps"],
                    **({"sigmas": sigmas} if sigmas is not None else {}),
                    cfg_scale=contract["cfg_scale"],
                    stg_scale=contract["stg_scale"],
                    images=image_inputs,
                )
        mx.eval(video_latent, audio_latent)
        _release_generation_components(pipeline)
        frames, audio = _decode_outputs(
            pipeline,
            video_latent,
            audio_latent,
            contract["frame_rate"],
        )
        generated = {
            "type": MODEL_FAMILY,
            "model_family": MODEL_FAMILY,
            "pipeline_contract": "dev_cfg",
            "video_latent": video_latent,
            "audio_latent": audio_latent,
            "width": int(frames.shape[2]),
            "height": int(frames.shape[1]),
            "frames": int(frames.shape[0]),
            "frame_rate": contract["frame_rate"],
            "seed": contract["seed"],
            "steps": contract["steps"],
            "cfg_scale": contract["cfg_scale"],
            "stg_scale": contract["stg_scale"],
        }
        if generated["frames"] != contract["frames"]:
            raise RuntimeError(
                f"LTX-2 decoded {generated['frames']} frames; expected {contract['frames']}."
            )
        if generated["width"] != contract["width"] or generated["height"] != contract["height"]:
            raise RuntimeError(
                "LTX-2 decoded geometry does not match the Dev conditioning contract: "
                f"{generated['width']}x{generated['height']} vs "
                f"{contract['width']}x{contract['height']}."
            )
        return frames, audio, generated
    finally:
        _release_generation_components(pipeline)
        try:
            pipeline.audio_decoder_block.free()
            pipeline.video_decoder_block.free()
        except Exception:
            pass


def run_distilled_pipeline(model, positive, latent, vae, seed, *, negative=None, sampling=None):
    from . import ltx2_identity_session as sessions
    with sessions.LOCK:
        try:
            return _run_distilled_pipeline(model, positive, latent, vae, seed,
                                           negative=negative, sampling=sampling)
        except BaseException:
            sessions.release()
            raise


def _run_distilled_pipeline(
    model: dict[str, Any],
    positive: dict[str, Any],
    latent: dict[str, Any],
    vae: dict[str, Any],
    seed: int,
    *,
    negative=None,
    sampling=None,
):
    from time import perf_counter
    started = perf_counter()
    model = select_workflow_execution(require_ltx2_handle(model, "sdmlx_model"), LTX2_SAMPLING_MODE_DISTILLED_COMFY)
    positive = require_ltx2_handle(positive, "positive")
    latent = require_ltx2_handle(latent, "latent_image")
    vae = require_ltx2_handle(vae, "mlx_vae")
    execution_contract = str(
        model.get("execution_pipeline_contract") or model.get("pipeline_contract") or ""
    )
    transient_dmd = execution_contract == TRANSIENT_DMD_PIPELINE_CONTRACT
    if (model.get("pipeline_contract") not in DISTILLED_PIPELINE_CONTRACTS
            and not transient_dmd and not is_workflow_source(model) and not is_workflow_execution(model, "distilled")):
        raise ValueError(
            "LTX-2 sampler Distilled route supports native_distilled, merged_distilled, "
            "or a validated transient DMD handle; "
            f"model declares source={model.get('pipeline_contract')!r}, "
            f"execution={execution_contract!r}."
        )
    if transient_dmd:
        runtime_dmd_path(model)
    if vae.get("model_dir") != model.get("model_dir"):
        raise ValueError("LTX-2 requires model and codec components from the same package.")

    recipe = latent.get("best_faceid")
    msr_recipe = latent.get("msr")
    if msr_recipe:
        from .ltx2_msr import CONDITIONING_ONLY as MSR_CONDITIONING, SINGLE_FACEID, validate as validate_msr
        if msr_recipe.get("profile") not in (MSR_CONDITIONING, SINGLE_FACEID):
            raise ValueError("Use MSR conditioning (experimental) for the shared Distilled route.")
        validate_msr(model, latent, vae)
    if recipe:
        from .ltx2_identity import CONDITIONING_ONLY, validate_request
        from .ltx2_identity_runtime import check_assets
        if recipe.get("profile") != CONDITIONING_ONLY:
            raise ValueError("Use portrait conditioning (experimental) for the shared Distilled route.")
        validate_request(model, latent, vae)
        check_assets(model, recipe)
    elif not msr_recipe and (model.get("best_faceid_contract") or model.get("msr_contract") or
                            any(e.get("required_conditioning") for e in model.get("loras", ()))):
        raise ValueError("Specialized FaceID/MSR weights need their reference node's model AND latent outputs.")
    from .ltx2_sampling import sampling_plan, needs_negative, DistilledControl
    plan = sampling or (sampling_plan("model standard") if recipe or msr_recipe else None)
    if is_workflow_source(model) or is_workflow_execution(model):
        validate_workflow_capabilities(model, plan or sampling_plan("model standard"))
    if msr_recipe or (plan and needs_negative(plan)):
        require_ltx2_handle(negative, "negative")
    if plan and needs_negative(plan) and latent.get("image") is not None and not plan.get("masked_cfgpp"):
        raise ValueError("Custom CFG++ supports T2V/FaceID only; choose Euler for I2V.")

    prompt = _conditioning_text(positive)
    if not prompt.strip():
        raise ValueError("LTX-2 prompt must not be empty.")
    if (recipe or (msr_recipe and msr_recipe.get("faceid_reference") is not None)) and not prompt.lstrip().startswith("ref_t2v:"):
        raise ValueError("FaceID prompt must start with ref_t2v:.")
    gemma_model_id = resolve_gemma_model_id(model, positive)

    validate_runtime_versions()
    try:
        import mlx.core as mx
        from ltx_pipelines_mlx import DistilledPipeline
    except Exception as exc:
        raise RuntimeError(
            "The pinned LTX-2 MLX runtime bundled with SDMLX could not be loaded. "
            "Check the SDMLX installation and its declared Python dependencies."
        ) from exc

    from . import ltx2_identity_session as sessions
    key = cached = None
    negative_text = _conditioning_text(negative) if msr_recipe or (plan and needs_negative(plan)) else ""
    if recipe or msr_recipe:
        sessions.install_lifecycle_hooks()
        # Distinguish positive-only contexts from CFG++ contexts even when
        # the actual negative text is empty. Steps/seeds do not affect weights.
        cache_negative = ("msr-nag:" if msr_recipe else "cfg++:" if needs_negative(plan) else "euler:") + negative_text
        cache_recipe = recipe or msr_recipe
        if plan and plan.get("resolution_mode"):
            cache_recipe = {**cache_recipe, "sampling_resolution": plan["resolution_mode"]}
        key = sessions.session_key(model, gemma_model_id, cache_recipe, prompt, cache_negative,
                                   latent["width"], latent["height"], latent["frame_rate"],
                                   start_image=latent.get("image"), image_strength=latent.get("image_strength"))
        cached = sessions.acquire(key)
    pipeline = cached["pipeline"] if cached else DistilledPipeline(
        model["model_dir"],
        gemma_model_id=gemma_model_id,
        low_memory=bool(model.get("low_memory", True)),
        low_ram_streaming=False,
    )
    pipeline.verbose = False
    pipeline.video_decoder_block.verbose = False
    if not cached:
        configure_ltx2_pipeline_loras(pipeline, model)

    video_latent = None
    audio_latent = None
    keep = False
    control = DistilledControl(plan, latent, seed, prompt, negative_text, cached) if plan else None
    if msr_recipe:
        from .ltx2_msr_runtime import MSRControl
        control = MSRControl(plan, latent, seed, prompt, negative_text, cached)
    if control and transient_dmd and "stage2_strength" in model["runtime_dmd"]:
        from .ltx2_distill_control import StageDistillation
        control.stage_weights = StageDistillation(pipeline, model)
    try:
        if control:
            control.prepare(pipeline)
        image_options = {}
        if plan and plan.get("image_preparation") == "comfy-i2v" and latent.get("image") is not None:
            from .ltx2_comfy_image import ComfyImagePreparation
            image_options = dict(image_preprocessor=ComfyImagePreparation(
                latent["image"], int(latent.get("requested_width", latent["width"])),
                int(latent.get("requested_height", latent["height"]))),
                stage2_image_strength=plan["stage2_image_strength"])
        with _temporary_reference_image(latent.get("image")) as image_path:
            image_inputs = None
            if image_path is not None:
                from ltx_pipelines_mlx.utils.args import ImageConditioningInput

                configure_ltx_image_ffmpeg()
                image_inputs = [
                    ImageConditioningInput(
                        path=image_path,
                        frame_idx=0,
                        strength=float(latent["image_strength"]),
                    )
                ]
            full_resolution = bool(plan and plan.get("resolution_mode") == "Full")
            total_steps = sum(len(plan[k])-1 for k in ("stage1_sigmas", "stage2_sigmas")) if plan else 11
            with _comfy_progress(total=total_steps):
                video_latent, audio_latent = pipeline.generate_two_stage(
                    prompt=prompt,
                    height=int(latent["height"]),
                    width=int(latent["width"]),
                    num_frames=int(latent["frames"]),
                    frame_rate=float(latent["frame_rate"]),
                    seed=int(seed),
                    images=image_inputs,
                    **image_options,
                    **({"full_resolution": True} if full_resolution else {}),
                    **(control.kwargs() if control else {}),
                )
        mx.eval(video_latent, audio_latent)
        if not (recipe or msr_recipe):
            _release_generation_components(pipeline)
        decode_started = perf_counter()
        frames, audio = _decode_outputs(
            pipeline,
            video_latent,
            audio_latent,
            float(latent["frame_rate"]),
        )
        generated = {
            "type": MODEL_FAMILY,
            "model_family": MODEL_FAMILY,
            "pipeline_contract": execution_contract,
            "source_pipeline_contract": model["pipeline_contract"],
            "video_latent": video_latent,
            "audio_latent": audio_latent,
            "width": int(frames.shape[2]),
            "height": int(frames.shape[1]),
            "frames": int(frames.shape[0]),
            "frame_rate": float(latent["frame_rate"]),
            "seed": int(seed),
        }
        if generated["frames"] != int(latent["frames"]):
            raise RuntimeError(
                f"LTX-2 decoded {generated['frames']} frames; expected {int(latent['frames'])}."
            )
        if generated["width"] != int(latent["width"]) or generated["height"] != int(latent["height"]):
            raise RuntimeError(
                "LTX-2 decoded geometry does not match the conditioning contract: "
                f"{generated['width']}x{generated['height']} vs "
                f"{int(latent['width'])}x{int(latent['height'])}."
            )
        if control:
            import json
            control.timings["decode_seconds"] = perf_counter() - decode_started
            control.timings["total_seconds"] = perf_counter() - started
            generated.update(sampling=plan, model_calls=control.calls, cache_hit=bool(cached), timings=control.timings)
            if (recipe or msr_recipe) and sessions.retention_allowed():
                sessions.retain(key, pipeline, control.contexts, *control.refs[0],
                                refine_reference=control.refs[1],
                                faceid_references=getattr(control, "faceid_refs", None))
                keep = True
            if msr_recipe:
                generated.update(msr_profile=msr_recipe["profile"],
                                 nag=(11., .25, 2.5) if msr_recipe.get("nag_enabled", True) else None)
            print("[SDMLX Distilled] " + json.dumps(dict(faceid=bool(recipe), msr=bool(msr_recipe), cache_hit=bool(cached),
                  sampling=plan, model_calls=control.calls, timings=control.timings,
                  **({"nag_enabled": msr_recipe.get("nag_enabled", True)} if msr_recipe else {}))), flush=True)
        return frames, audio, generated
    finally:
        if not keep:
            _release_generation_components(pipeline)
            if recipe or msr_recipe:
                sessions.release()
        else:
            # Native load must restore transient VAE/upscaler on the next run,
            # while retaining only the fused DiT and prepared conditioning.
            pipeline.image_conditioner.free()
            pipeline.upsampler = None
            pipeline._loaded = False
        try:
            pipeline.audio_decoder_block.free()
            pipeline.video_decoder_block.free()
        except Exception:
            pass
