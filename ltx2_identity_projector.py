"""Optional BFS ArcFace conditioning. Not a LoRA and never a global model patch."""
from importlib.metadata import version
import logging
import math
from pathlib import Path
import re

from .ltx2_identity import identity

MODES = ("auto_adjust", "as_is", "disable")
NAME = "Best_FaceID_v1.0_ArcFace_Projector.safetensors"
LOG = logging.getLogger(__name__)


def projector_schema(path):
    """Inspect dense tensor shapes without allocating weights; reject LoRA files."""
    from safetensors import safe_open
    with safe_open(str(path), framework="numpy") as f:
        shapes = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
        if any(f.get_slice(k).get_dtype() not in ("F32", "F16", "BF16") for k in f.keys()):
            raise ValueError("ArcFace projector requires dense floating-point weights.")
    indices = sorted(int(m.group(1)) for k in shapes
                     if (m := re.fullmatch(r"proj\.(\d+)\.weight", k)))
    expected = {"norm.weight", "norm.bias"}
    expected.update(f"proj.{i}.{suffix}" for i in indices for suffix in ("weight", "bias"))
    if (not indices or indices != list(range(0, 2*len(indices), 2)) or set(shapes) != expected
            or len(shapes["norm.weight"]) != 1 or shapes["norm.bias"] != shapes["norm.weight"]):
        raise ValueError("Not a BFS ArcFace projector: select the Projector file, not a LoRA.")
    dim = shapes["norm.weight"][0]
    incoming = 512
    for i in indices:
        weight = shapes[f"proj.{i}.weight"]
        if len(weight) != 2 or weight[1] != incoming or shapes[f"proj.{i}.bias"] != (weight[0],):
            raise ValueError("ArcFace projector has inconsistent Linear shapes or is not a 512D ArcFace adapter.")
        incoming = weight[0]
    if dim < 1 or incoming % dim or incoming // dim < 1:
        raise ValueError("ArcFace projector has invalid context/token dimensions.")
    return dict(indices=indices, context_dim=dim, num_tokens=incoming // dim)


def recognition_assets():
    # Reuse the Suite's model-folder resolver, not its persistent SDXL model cache.
    from .nodes import insightface_model_root
    root = insightface_model_root()
    if root is None:
        raise ValueError("Install InsightFace buffalo_l in models/insightface/models/buffalo_l.")
    modeldir = Path(root) / "models" / "buffalo_l"
    paths = [modeldir / name for name in ("det_10g.onnx", "w600k_r50.onnx")]
    if not all(p.is_file() for p in paths):
        raise ValueError("ArcFace needs buffalo_l det_10g.onnx and w600k_r50.onnx in " + str(modeldir))
    try:
        versions = {name: version(name) for name in ("insightface", "onnxruntime", "opencv-python")}
    except Exception as exc:
        raise RuntimeError("ArcFace needs the Suite's InsightFace, ONNX Runtime and OpenCV dependencies.") from exc
    return str(Path(root).resolve()), [{"path": str(p.resolve()), "identity": identity(p)} for p in paths], versions


def describe(name, strength, mode, profile):
    if mode not in MODES:
        raise ValueError("Unknown ArcFace mode.")
    if name in (None, "", "None") or mode == "disable":
        return None
    if profile == "character sheet":
        raise ValueError("Character Sheet has no ArcFace projector; choose identity_projector=None.")
    strength = float(strength)
    if not math.isfinite(strength) or not 0 <= strength <= 50:
        raise ValueError("ArcFace id_strength must be finite and between 0 and 50.")
    import folder_paths
    path = folder_paths.get_full_path("loras", name)
    if not path:
        raise ValueError(f"Place {NAME} in models/loras and select it in Best-FaceID Reference.")
    path = str(Path(path).resolve())
    stamp = identity(path)
    schema = projector_schema(path)
    if identity(path) != stamp:
        raise ValueError("ArcFace projector changed during inspection.")
    root, assets, versions = recognition_assets()
    return dict(path=path, identity=stamp, schema=schema, strength=strength, mode=mode,
                insightface_root=root, recognition_assets=assets, dependency_versions=versions)


def verify_descriptor(descriptor):
    for entry in (descriptor, *descriptor["recognition_assets"]):
        if identity(entry["path"]) != tuple(entry["identity"]):
            raise ValueError("ArcFace asset changed after configuration; re-execute Best-FaceID Reference.")


def face_embedding(image, descriptor):
    """BFS first-image/largest-face and retry semantics; short-lived CPU ONNX."""
    import cv2
    import numpy as np
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", root=descriptor["insightface_root"],
                       allowed_modules=["detection", "recognition"], providers=["CPUExecutionProvider"])
    # Model_zoo may find an extra recognition ONNX in the same folder. Never
    # silently change embedding spaces: select the trained w600k_r50 explicitly.
    from insightface import model_zoo
    for task, asset in zip(("detection", "recognition"), descriptor["recognition_assets"]):
        if Path(str(getattr(app.models.get(task), "model_file", ""))).resolve() != Path(asset["path"]):
            app.models[task] = model_zoo.get_model(asset["path"], providers=["CPUExecutionProvider"])
    app.det_model = app.models["detection"]
    app.prepare(ctx_id=-1, det_size=(640, 640))
    rgb = image[0, :, :, :3].detach().cpu().numpy()
    img = np.ascontiguousarray((np.clip(rgb, 0, 1)*255).astype(np.uint8)[:, :, ::-1])
    attempts = [img]
    if descriptor["mode"] == "auto_adjust":
        pad = int(.4 * max(img.shape[:2]))
        attempts.extend((cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE),
                         cv2.resize(img, None, fx=2., fy=2., interpolation=cv2.INTER_CUBIC),
                         cv2.resize(img, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)))
    for pixels in attempts:
        faces = app.get(pixels)
        if faces:
            face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
            embedding = np.asarray(face.normed_embedding, dtype=np.float32)
            if embedding.shape != (512,) or not np.isfinite(embedding).all():
                raise ValueError("ArcFace returned an invalid 512D embedding.")
            return embedding
    LOG.warning("SDMLX ArcFace: NO FACE -> skipped; using existing overlap reference only.")
    return None


def project(weights, schema, embedding):
    """FP32 BFS Linear/GELU(exact)/LayerNorm(eps=1e-5) in MLX."""
    import mlx.core as mx
    import mlx.nn as nn
    if embedding.shape != (1,512):
        raise ValueError("ArcFace projector expects one 512D face embedding per call.")
    value = embedding.astype(mx.float32)
    for j, index in enumerate(schema["indices"]):
        value = value @ weights[f"proj.{index}.weight"].astype(mx.float32).T + weights[f"proj.{index}.bias"].astype(mx.float32)
        if j < len(schema["indices"])-1:
            value = nn.gelu(value)
    value = value.reshape(-1, schema["num_tokens"], schema["context_dim"])
    return mx.fast.layer_norm(value, weights["norm.weight"].astype(mx.float32),
                              weights["norm.bias"].astype(mx.float32), eps=1e-5)


def prepare_tokens(recipe):
    descriptor = recipe.get("projector")
    if not descriptor:
        return None
    verify_descriptor(descriptor)
    embedding = face_embedding(recipe["arcface_reference"], descriptor)
    if embedding is None:
        return None
    import mlx.core as mx
    weights = mx.load(descriptor["path"])
    positive = project(weights, descriptor["schema"], mx.array(embedding)[None]) * descriptor["strength"]
    negative = project(weights, descriptor["schema"], mx.zeros((1,512)))
    mx.eval(positive, negative)
    if not bool(mx.all(mx.isfinite(positive))) or not bool(mx.all(mx.isfinite(negative))):
        raise ValueError("ArcFace projector produced non-finite conditioning.")
    verify_descriptor(descriptor)
    LOG.info("SDMLX ArcFace: %d tokens, id_strength=%s, CPU recognition / MLX projector.",
             positive.shape[1], descriptor["strength"])
    return positive, negative


def encode_contexts(pipeline, prompt, negative, recipe, *, needs_negative):
    """Only enabled requests use the opt-in pre-connector token arguments."""
    tokens = prepare_tokens(recipe)
    if tokens is None:
        if needs_negative:
            return pipeline._encode_text_with_negative(prompt, negative)
        pipeline._load_text_encoder()
        pv, pa = pipeline._encode_text(prompt)
        return pv, pa, None, None
    import mlx.core as mx
    pipeline._load_text_encoder()
    pv, pa = pipeline.prompt_encoder.encode(prompt, extra_tokens=tokens[0])
    mx.eval(pv, pa)
    nv = na = None
    if needs_negative:
        nv, na = pipeline.prompt_encoder.encode(negative, extra_tokens=tokens[1])
        mx.eval(nv, na)
    return pv, pa, nv, na
