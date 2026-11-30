"""One shared in-memory Portrait/MSR Lab session; never two resident DiTs.

Seed/duration and shared-sampler step changes reuse this entry. Changed conditioning deliberately
returns to the established low-memory encode-before-DiT order.
"""
import atexit
import functools
import hashlib
import json
from pathlib import Path
import threading

from .ltx2_identity import identity

LOCK = threading.RLock()
_SESSION = None
_HOOKED = False


def _tree_identity(root):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"FaceID residency requires a local package: {root}")
    return [(str(p.relative_to(root)), identity(p)) for p in sorted(root.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts]


def session_key(model, gemma, recipe, prompt, negative, width, height, fps, *, start_image=None, image_strength=None):
    """Exact conditioning/content plus package, runtime and ordered LoRA identity."""
    image = recipe["reference"].detach().cpu().contiguous().numpy()
    image_key = (image.shape, str(image.dtype), hashlib.sha256(image.tobytes()).hexdigest())
    face_key = None
    if recipe.get("faceid_reference") is not None:
        face = recipe["faceid_reference"].detach().cpu().contiguous().numpy()
        face_key = (face.shape, str(face.dtype), hashlib.sha256(face.tobytes()).hexdigest())
    start_key = None
    if start_image is not None:
        start_pixels = start_image.detach().cpu().contiguous().numpy()
        start_key = (start_pixels.shape, str(start_pixels.dtype),
                     hashlib.sha256(start_pixels.tobytes()).hexdigest(), float(image_strength))
    paths = [model["transformer"]]
    projector_key = None
    if recipe.get("projector"):
        from .ltx2_identity_projector import verify_descriptor
        descriptor = recipe["projector"]
        verify_descriptor(descriptor)
        pixels = recipe["arcface_reference"].detach().cpu().contiguous().numpy()
        projector_key = dict(descriptor=descriptor, reference=(pixels.shape, str(pixels.dtype),
                              hashlib.sha256(pixels.tobytes()).hexdigest()))
        paths.extend(entry["path"] for entry in (descriptor, *descriptor["recognition_assets"]))
    if recipe.get("dynamic"):
        paths.append(recipe["dynamic"]["path"])
    dmd = model.get("runtime_dmd") or {}
    if dmd:
        paths.append(dmd["path"])
    if recipe.get("upscaler"):
        paths.append(recipe["upscaler"]["path"])
    paths.extend(entry["path"] for entry in model.get("loras", ()))
    connector = model.get("connector_runtime_contract") or {}
    paths.extend(connector[k] for k in ("base_connector", "donor_connector") if connector.get(k))
    package_root = Path(__file__).parent
    from . import ltx2_runtime
    from .ltx2_runtime_bootstrap import _vendored_runtime_root
    bridge_files = set(package_root.glob("ltx2*.py")) | set(Path(ltx2_runtime.__file__).parent.glob("ltx2*.py"))
    payload = {
        "model": model, "gemma": str(Path(gemma).expanduser().resolve()),
        "package_files": _tree_identity(model["model_dir"]),
        "gemma_files": _tree_identity(gemma),
        "upscaler_donor": _tree_identity(dmd["upscaler_model_dir"]) if dmd.get("upscaler_model_dir") else None,
        "external_files": [(str(Path(p).resolve()), identity(p)) for p in paths],
        "runtime": _tree_identity(_vendored_runtime_root()),
        "bridge": [(str(p), identity(p)) for p in sorted(bridge_files)],
        "profile": recipe["profile"], "reference": image_key,
        "sampling_resolution": recipe.get("sampling_resolution", "Half → Full"),
        "faceid_reference": face_key,
        "start_image": start_key,
        "projector": projector_key,
        "prompt": prompt, "negative": negative,
        "width": width, "height": height, "fps": fps,
    }
    # Absent secondary references must preserve the existing key schema.
    for name in ("reference_2", "faceid_reference_2"):
        if recipe.get(name) is not None:
            second = recipe[name].detach().cpu().contiguous().numpy()
            payload[name] = (second.shape, str(second.dtype), hashlib.sha256(second.tobytes()).hexdigest())
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def release():
    global _SESSION
    with LOCK:
        old, _SESSION = _SESSION, None
        if old is not None:
            from .ltx2_runtime import _release_generation_components
            pipeline = old.pop("pipeline")
            old.clear()
            _release_generation_components(pipeline)
            pipeline.audio_decoder_block.free()
            pipeline.video_decoder_block.free()


def acquire(key):
    with LOCK:
        if _SESSION is not None and _SESSION["key"] == key:
            return _SESSION
        release()
        return None


def retain(key, pipeline, contexts, reference_tokens, reference_positions, *, refine_reference=None, statistics=None, faceid_references=None):
    global _SESSION
    with LOCK:
        _SESSION = dict(key=key, pipeline=pipeline, contexts=contexts,
                        reference_tokens=reference_tokens, reference_positions=reference_positions)
        if refine_reference is not None:
            _SESSION.update(refine_reference=refine_reference, statistics=statistics)
        if faceid_references is not None:
            _SESSION["faceid_references"] = faceid_references


def reusable_graph(prompt):
    allowed = {"SDMLX_Loader", "SDMLX_CheckpointLoader", "SDMLX_CLIPLoader",
               "SDMLX_CLIPTextEncode", "SDMLX_LTX2Conditioning", "SDMLXLTX2Sampler",
               "SDMLXLTX2BestFaceIDReferenceLab", "SDMLXLTX2FaceID", "SDMLXLTX2FaceIDConditioning", "SDMLX_LoraLoader", "SDMLX_MultiLoraLoader",
               "CreateVideo", "SaveVideo", "LoadImage", "PreviewImage", "SaveImage"}
    classes = {n.get("class_type") for n in prompt.values()} if prompt else set()
    msr = "SDMLXLTX2MSRReferenceLab" in classes
    legacy_faceid = "SDMLXLTX2BestFaceIDReferenceLab" in classes
    compact_faceid = "SDMLXLTX2FaceID" in classes
    public_faceid = "SDMLXLTX2FaceIDConditioning" in classes
    if sum((legacy_faceid, compact_faceid, public_faceid)) > 1:
        return False
    faceid = legacy_faceid or compact_faceid or public_faceid
    if msr:
        if legacy_faceid or public_faceid:
            return False
        allowed.discard("SDMLXLTX2BestFaceIDReferenceLab")
        allowed.update(("SDMLXLTX2MSRReferenceLab", "SDMLXLiconMSRPrepare"))
    return bool(prompt) and (msr or faceid) and all(
        n.get("class_type") in allowed for n in prompt.values())


def retention_allowed():
    # The hook may be installed midway through the first Comfy prompt.
    # Inspect that running graph too; never retain through a mixed workflow.
    from comfy_execution.utils import get_executing_context
    context = get_executing_context()
    if context is None:
        return True  # Explicit standalone Suite-node validation harness.
    from server import PromptServer
    running, _ = PromptServer.instance.prompt_queue.get_current_queue_volatile()
    return any(item[1] == context.prompt_id and reusable_graph(item[2]) for item in running)


def install_lifecycle_hooks():
    """Delegate to Comfy; release our entry on other graphs, unload or failure."""
    global _HOOKED
    if _HOOKED:
        return
    import comfy.model_management as mm
    import execution
    original_execute = execution.PromptExecutor.execute_async
    original_unload = mm.unload_all_models

    @functools.wraps(original_execute)
    async def execute(executor, prompt, *args, **kwargs):
        if not reusable_graph(prompt):
            release()
        try:
            result = await original_execute(executor, prompt, *args, **kwargs)
            # Comfy can report node errors without raising out of execute_async.
            if not getattr(executor, "success", True):
                release()
            return result
        except BaseException:
            release()
            raise

    @functools.wraps(original_unload)
    def unload(*args, **kwargs):
        release()
        return original_unload(*args, **kwargs)

    execution.PromptExecutor.execute_async = execute
    mm.unload_all_models = unload
    _HOOKED = True


atexit.register(release)
