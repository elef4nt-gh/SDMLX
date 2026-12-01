"""Comfy Qwen21 image-conditioning contract; CPU transport, staged native MLX."""
from pathlib import Path
import json
import math
import time

import mlx.core as mx
import numpy as np
import torch

from .contract import FAMILY, SYSTEM_PREFIX, TEMPLATE, validate_source
from .runtime import load_component, release_memory
from . import residency

VISION_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"


def prepare_images(images, resolution):
    """Exactly the pinned Comfy conditioner canvas/order/alpha rules."""
    import comfy.utils
    rgb, rgba = [], []
    width = height = resolution or 1024
    for name in sorted(images or {}, key=lambda n: int(n.rsplit("_", 1)[-1])):
        image = images[name]
        if image is None:
            continue
        s = image[:1].detach().cpu().float()
        if s.ndim != 4 or s.shape[-1] not in (3, 4):
            raise ValueError("Qwen21 expects NHWC RGB or RGBA images")
        h, w = s.shape[1:3]
        if resolution > 0:
            ratio = w / h
            w = round(math.sqrt(resolution * resolution * ratio) / 32) * 32
            h = round(math.sqrt(resolution * resolution / ratio) / 32) * 32
        else:
            w, h = round(w / 32) * 32, round(h / 32) * 32
        w, h = max(32, w), max(32, h)
        if (w, h) != (s.shape[2], s.shape[1]):
            s = comfy.utils.common_upscale(s.movedim(-1, 1), w, h, "lanczos", "disabled").movedim(1, -1)
        if not rgb:
            width, height = w, h
        rgba.append(s)
        rgb.append(s[..., :3] * s[..., 3:] + (1. - s[..., 3:]) if s.shape[-1] == 4 else s)
    return rgb, rgba, width, height


def vision_grid(image):
    _, height, width, _ = image.shape
    h, w = round(height / 32) * 32, round(width / 32) * 32
    if h * w > 12845056:
        beta = math.sqrt(height * width / 12845056)
        h, w = max(32, math.floor(height / beta / 32) * 32), max(32, math.floor(width / beta / 32) * 32)
    elif h * w < 3136:
        beta = math.sqrt(3136 / (height * width))
        h, w = math.ceil(height * beta / 32) * 32, math.ceil(width * beta / 32) * 32
    return (1, h // 16, w // 16)


def vision_patches(image):
    """Comfy process_qwen2vl_images, patch16/mean=.5/std=.5, still images."""
    grid = vision_grid(image)
    _, gh, gw = grid
    h, w = gh * 16, gw * 16
    pixels = torch.nn.functional.interpolate(image.movedim(-1, 1), size=(h, w),
                                             mode="bilinear", align_corners=False)[0]
    pixels = (pixels - .5) / .5
    patches = pixels[None].repeat(2, 1, 1, 1).reshape(1, 2, 3, gh//2, 2, 16, gw//2, 2, 16)
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(gh*gw, 3*2*16*16)
    return patches.numpy(), grid


def prompt_layout(tokenizer, prompt, grids, keep_vision=False):
    """Expand placeholders and record both language mRoPE and DiT splice slots."""
    prompt = prompt if prompt else " "
    refs = " ".join(f"<image{i+1}>{VISION_BLOCK}" for i in range(len(grids)))
    text = prompt if prompt.startswith("<|im_start|>") else TEMPLATE.format(refs + prompt)
    raw = tokenizer(text, add_special_tokens=False)["input_ids"]
    ids, spans = [], []
    for token in raw:
        if token == 151655 and len(spans) < len(grids):
            _, h, w = grids[len(spans)]
            spans.append((len(ids), h*w//4))
            ids.extend([token] * (h*w//4))
        else:
            ids.append(token)
    if len(spans) != len(grids):
        raise ValueError("Every reference needs an ordered image_pad placeholder")
    if len(ids) > 32768:
        raise ValueError("Qwen21 lab conditioning exceeds its explicit 32768-token budget")
    positions = np.broadcast_to(np.arange(len(ids)), (3, len(ids))).copy()
    offset = 0
    vision_indices = []
    for (start, count), (_, gh, gw) in zip(spans, grids):
        h, w = gh//2, gw//2
        base = start + offset
        positions[:, start+count:] = np.arange(base+max(h,w), base+max(h,w)+len(ids)-start-count)
        positions[0, start:start+count] = base
        positions[1, start:start+count] = base + np.repeat(np.arange(h), w)
        positions[2, start:start+count] = base + np.tile(np.arange(w), h)
        offset += max(h,w) - count
        vision_indices.extend(range(start, start+count))
    starts = [i for i, token in enumerate(ids) if token == 151644]
    drop = starts[1] if len(starts) > 1 else 0
    keep = np.ones(len(ids), dtype=bool)
    keep[:drop] = False
    slots = []
    if not keep_vision:
        for start, count in spans:
            keep[start:start+count] = False
            slots.append(int(keep[:start].sum()))
    return ids, positions[:, None], vision_indices, np.flatnonzero(keep), slots


@residency.serialized
def encode_conditioning(root, prompts, rgb, rgba, use_vae, interrupt=lambda: None, vae_root=None,
                        cache_enabled=True):
    from transformers import AutoTokenizer
    from .native.qwen3_vl.qwen3_vl_vision_model import Qwen3VLVisionModel
    from .native.qwen21_text_encoder import Qwen21TextEncoder
    from .native.model.qwen21_vae.qwen21_vae import Qwen21VAE

    # Conditioning depends on encoder/VAE assets, never on the selected DiT.
    from .contract import validate_encoder_source
    root, _ = validate_encoder_source(root)
    from . import reference_cache as cache
    policy_enabled = residency._enabled()
    cache_enabled = bool(cache_enabled) and policy_enabled
    if not policy_enabled:
        cache.clear()
    generation = cache.snapshot_generation() if cache_enabled else None
    vision_id = cache.component_identity(root, 'vision') if cache_enabled and rgb else None
    vae_source = vae_root or root
    vae_id = cache.component_identity(vae_source, 'vae') if cache_enabled and use_vae and rgba else None
    pending, checked_images, pending_bytes = [], [], 0
    cache_hits = {'vae': 0, 'vision': 0}
    def stage(key, value):
        nonlocal pending_bytes
        size = sum(item.nbytes for item in value if isinstance(item, np.ndarray))
        if size > cache.MAX_BYTES:
            return
        while pending and pending_bytes + size > cache.MAX_BYTES:
            _, removed = pending.pop(0)
            pending_bytes -= sum(item.nbytes for item in removed if isinstance(item, np.ndarray))
        pending.append((key, value))
        pending_bytes += size
    timings, refs = {}, []
    model = features = deepstack = None
    began = time.perf_counter()
    try:
        if use_vae and rgba:
            started = time.perf_counter()
            model = None
            for image in rgba:
                interrupt()
                image_key = cache.image_identity(image) if cache_enabled else None
                key = ('vae-v1', vae_id, image_key) if cache_enabled else None
                if cache_enabled:
                    checked_images.append((image, image_key))
                hit = cache.get(key) if cache_enabled else None
                if hit is not None:
                    cache_hits['vae'] += 1
                    refs.append(hit[0].copy())
                    continue
                if model is None:
                    model = load_component(vae_source, "vae", Qwen21VAE(), interrupt)
                z = model.encode(mx.array(image.movedim(-1, 1).numpy()) * 2. - 1.)
                mx.eval(z)
                value = np.array(z.astype(mx.float32))
                refs.append(value)
                if cache_enabled and value.nbytes <= cache.MAX_BYTES:
                    stage(key, (value.copy(),))
                del z
            del model
            model = None
            release_memory()
            timings["reference_vae_s"] = time.perf_counter() - started
        prepare_text = time.perf_counter()
        if root.is_file():
            from .single_file import tokenizer_dir
            tokenizer_path = tokenizer_dir()
        else:
            tokenizer_path = root / "processor"
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
        text_key = residency.source_key(root, 'clip')
        grids = [vision_grid(image) for image in rgb]
        vision_inputs = tuple(cache.image_identity(image) for image in rgb) if cache_enabled else ()
        checked_images.extend(zip(rgb, vision_inputs))
        branches = []
        for prompt in prompts:
            interrupt()
            layout = prompt_layout(tokenizer, prompt, grids, keep_vision=not refs)
            key = None
            if cache_enabled:
                ids = np.asarray(layout[0], dtype=np.int32).tobytes()
                image_tokens = np.asarray(layout[2], dtype=np.int32).tobytes()
                key = ('embedding-v2', text_key, prompt, ids, image_tokens, vision_id, vision_inputs, bool(refs))
            branches.append((prompt, layout, key, cache.get(key) if cache_enabled else None))
        prepare_text_s = time.perf_counter() - prepare_text
        if rgb and any(hit is None for _, _, _, hit in branches):
            started = time.perf_counter()
            if root.is_file():
                from .single_file import vision_config
                cfg = vision_config()
            else:
                cfg = json.loads((root / "text_encoder/config.json").read_text())["vision_config"]
            names = ("patch_size", "temporal_patch_size", "in_channels", "hidden_size", "num_heads",
                     "intermediate_size", "depth", "spatial_merge_size", "num_position_embeddings",
                     "out_hidden_size", "deepstack_visual_indexes", "hidden_act")
            vision_key = residency.source_key(root, 'vision')
            vision_hit = None
            model = None
            merged, stacked = [], []
            for i, image in enumerate(rgb):
                interrupt()
                key = ('vision-v1', vision_id, vision_inputs[i]) if cache_enabled else None
                hit = cache.get(key) if cache_enabled else None
                if hit is not None:
                    cache_hits['vision'] += 1
                    f = cache.unpack_array(hit[1], hit[2])
                    ds = [cache.unpack_array(hit[i], hit[i+1]) for i in range(3, len(hit), 2)]
                else:
                    if model is None:
                        model, vision_hit = residency.get('vision', vision_key, lambda:
                            load_component(root, "vision", Qwen3VLVisionModel(**{k: cfg[k] for k in names}), interrupt))
                        model._interrupt = interrupt
                    patches, grid = vision_patches(image)
                    f, ds = model(mx.array(patches), mx.array([grid]), return_deepstack=True)
                    mx.eval(f, ds)
                    if cache_enabled and sum(value.nbytes for value in (f, *ds)) <= cache.MAX_BYTES:
                        packed = [grid, *cache.pack_array(f)]
                        for value in ds:
                            packed.extend(cache.pack_array(value))
                        stage(key, tuple(packed))
                merged.append(f)
                stacked.append(ds)
            features = mx.concatenate(merged)
            deepstack = [mx.concatenate([ds[i] for ds in stacked]) for i in range(len(stacked[0]))]
            mx.eval(features, deepstack)
            if residency.source_key(root, 'vision') != vision_key:
                raise ValueError('Qwen21 vision encoder changed during conditioning')
            timings["vision_model_reused"] = vision_hit
            del model, merged, stacked, f, ds
            model = None
            release_memory()
            timings["vision_s"] = time.perf_counter() - started
        started = time.perf_counter()
        model = None
        conditions = []
        text_cache_hits = 0
        for prompt, layout, key, hit in branches:
            interrupt()
            ids, positions, indices, keep, slots = layout
            if hit is None:
                if model is None:
                    model, timings["text_model_reused"] = residency.get('clip', text_key, lambda:
                        load_component(root, "text_encoder", Qwen21TextEncoder(), interrupt))
                    model._interrupt = interrupt
                hidden = model(mx.array([ids], dtype=mx.int32), position_ids=mx.array(positions, dtype=mx.int32),
                               vision_indices=mx.array(indices, dtype=mx.int32), image_embeds=features, deepstack=deepstack)
                embedding = np.array(hidden[:, mx.array(keep, dtype=mx.int32)].astype(mx.float32))
                del hidden
                if key is not None and embedding.nbytes <= cache.MAX_BYTES:
                    stage(key, (embedding.copy(),))
            else:
                embedding = hit[0].copy()
                text_cache_hits += 1
            conditions.append({"family": FAMILY, "source": str(root), "prompt": prompt,
                "hidden": embedding, "reference_latents": refs,
                "image_slots": slots, "language_tokens": len(ids), "vision_grids": grids})
        if residency.source_key(root, 'clip') != text_key:
            raise ValueError('Qwen21 text encoder changed during conditioning')
        timings["text_cache_hits"] = text_cache_hits
        del model, features, deepstack
        model = features = deepstack = None
        release_memory()
        timings["text_s"] = prepare_text_s + time.perf_counter() - started
        timings["conditioning_total_s"] = time.perf_counter() - began
        timings["reference_cache_hits"] = cache_hits
        if cache_enabled and (checked_images or pending):
            interrupt()
            current_vision = cache.component_identity(root, 'vision') if vision_id is not None else None
            current_vae = cache.component_identity(vae_source, 'vae') if vae_id is not None else None
            if current_vision != vision_id or current_vae != vae_id:
                raise ValueError('Qwen21 reference component changed during conditioning')
            for image, original in checked_images:
                if cache.image_identity(image) != original:
                    raise ValueError('Qwen21 reference image changed during conditioning')
            cache.publish(pending, generation)
        for condition in conditions:
            condition["timings"] = timings
        print("Qwen21 conditioning: " + json.dumps(timings), flush=True)
        return conditions
    finally:
        del model, features, deepstack
        release_memory()
