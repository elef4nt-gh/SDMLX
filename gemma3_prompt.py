"""Comfy Gemma3 TextGenerate bridge, used by the existing prompt node.

Parent-only preparation uses Comfy's CPU tokenizer/image contract. The isolated
worker loads MLX modules only; it never imports Comfy or runs Torch inference.
"""
from pathlib import Path
import json
import math


def prepare_inputs(model_path, prompt, image=None, use_default_template=True, system_prompt=""):
    import numpy as np
    from comfy.text_encoders.lt import Gemma3_12BTokenizer
    from comfy.clip_model import clip_preprocess

    tokenizer = Gemma3_12BTokenizer(tokenizer_data={
        "spiece_model": (Path(model_path) / "tokenizer.model").read_bytes()})
    template = None
    if system_prompt:
        system = system_prompt.replace("{", "{{").replace("}", "}}")
        media = "\n<image_soft_token>" if image is not None else ""
        after = "\n" if image is not None else ""
        template = (f"<start_of_turn>system\n{system}<end_of_turn>\n"
                    f"<start_of_turn>user\n{media}{{}}<end_of_turn>\n{after}<start_of_turn>model\n")
    if image is not None:
        if image.ndim != 4 or image.shape[0] < 1 or image.shape[-1] not in (3, 4):
            raise ValueError("Gemma image must be a nonempty RGB/RGBA IMAGE batch")
        image = image.detach().cpu().float()
    # Intentionally call the same entry point as TextGenerate. In current Comfy
    # Gemma ignores min_length=1 and retains its base's 1024-token left padding.
    batches = tokenizer.tokenize_with_weights(prompt, image=image,
        skip_template=not use_default_template, llama_template=template, min_length=1)
    if len(batches) != 1:
        raise ValueError("Gemma generation requires one prompt sequence")
    ids, spans, pixels = [], [], []
    for token, _weight in batches[0]:
        if isinstance(token, dict):
            if token.get("type") != "image":
                raise ValueError("Unsupported Gemma prompt embedding")
            px = clip_preprocess(token["data"], size=896, mean=[.5]*3, std=[.5]*3, crop=True)
            count = int(px.shape[0]) * 256
            spans.append([len(ids), count])
            ids.extend([0] * count)
            pixels.append(px.numpy())
        else:
            ids.append(int(token))
    return tokenizer, ids, spans, np.concatenate(pixels) if pixels else None


def scaled_embeddings(language_model, ids):
    """Comfy scales text embeddings, not the inserted projected image block."""
    import mlx.core as mx
    embeddings = language_model.model.embed_tokens(ids).astype(mx.float32)
    return embeddings * math.sqrt(embeddings.shape[-1])


def merge_embeddings(language_model, ids, spans, features=None):
    import mlx.core as mx
    embeds = scaled_embeddings(language_model, ids)
    offset = 0
    for start, count in spans:
        if features is None or start < 0 or count < 1 or start+count > embeds.shape[1]:
            raise ValueError("Invalid Gemma image span")
        embeds[:, start:start+count] = features[:, offset:offset+count].astype(mx.float32)
        offset += count
    if features is not None and offset != features.shape[1]:
        raise ValueError("Gemma image tokens do not match projected features")
    return embeds.astype(mx.bfloat16)


def penalize(logits, history, options):
    import mlx.core as mx
    if options.get("sampling_mode") != "on" or not history:
        return logits
    logits = logits.astype(mx.float32)
    indices = mx.array(sorted(set(history)), dtype=mx.int32)
    values = logits[:, indices]
    repetition = float(options.get("repetition_penalty", 1.))
    if repetition != 1.:
        values = mx.where(values < 0, values * repetition, values / repetition)
    values -= float(options.get("presence_penalty", 0.))
    logits[:, indices] = values
    return logits


def generate_tokens(model, ids, spans, pixels, options, max_tokens, sampler):
    import mlx.core as mx
    language = model.language_model
    # Only this freshly loaded worker instance changes. Passing prepared
    # embeddings bypasses the generic VLM bidirectional mask/hidden_size path.
    language.model.scale_inputs_embeds = False
    features = None
    if pixels is not None:
        vision, _, _ = model.vision_tower(mx.array(pixels).transpose(0, 2, 3, 1),
                                        output_hidden_states=False)
        features = model.multi_modal_projector(vision)
        features = features.reshape(1, -1, features.shape[-1])
    inputs = mx.array([ids], dtype=mx.int32)
    embeds = merge_embeddings(language, inputs, spans, features)
    cache = language.make_cache()
    generated = []
    for _ in range(max_tokens):
        logits = language(inputs=inputs, inputs_embeds=embeds, mask=None, cache=cache).logits[:, -1]
        token = int(sampler(penalize(logits, generated, options)).item())
        generated.append(token)
        if token == 106:  # Gemma3_12BModel.generate overrides default [1,106].
            break
        inputs = mx.array([[token]], dtype=mx.int32)
        embeds = scaled_embeddings(language, inputs).astype(mx.bfloat16)
    return generated


def run_worker(request, sampler):
    import mlx.core as mx
    import numpy as np
    from mlx_vlm.utils import load_model
    model = load_model(Path(request["model_path"]), strict=True)
    if model.vision_tower is None or model.multi_modal_projector is None:
        raise ValueError("Gemma package lacks vision weights or multimodal projector")
    # Comfy preprocess_embed runs these dense modules on float32 pixels and
    # casts their weights to the input dtype. No quantized module is converted.
    model.vision_tower.set_dtype(mx.float32)
    model.multi_modal_projector.set_dtype(mx.float32)
    pixels = None
    if request.get("image_data"):
        with np.load(request["image_data"], allow_pickle=False) as data:
            pixels = data["pixel_values"]
    mx.random.seed(int(request["sampling"].get("seed", 0)))
    result = generate_tokens(model, request["input_ids"], request["image_spans"],
        pixels, request["sampling"], request["max_tokens"], sampler)
    mx.synchronize()
    return {"token_ids": result}


def execute(clip, prompt, max_length, sampling_mode, image, use_default_template, system_prompt):
    import tempfile
    import numpy as np
    import folder_paths
    import comfy.model_management
    from .ltx2_text_encoder import inspect_ltx2_gemma_text_encoder
    from . import qwen21_prompt as shared

    if clip.get("model_version") == "2.5":
        raise ValueError("Gemma prompt generation requires the LTX-2.3 Gemma3 CLIP, not Gemma4")
    contract = inspect_ltx2_gemma_text_encoder(clip.get("gemma_model_id") or "")
    model_path = contract["package_path"]
    with shared._LOCK:
        from .qwen21_prompt_session import release
        release()  # Never retain Qwen alongside the independent Gemma worker.
        tokenizer, ids, spans, pixels = prepare_inputs(model_path, prompt, image,
                                                       use_default_template, system_prompt)
        python = shared.ensure_python()
        comfy.model_management.unload_all_models()
        logs = Path(folder_paths.get_user_directory()) / "SDMLX/logs"
        logs.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="sdmlx-gemma3-prompt-") as tmp:
            root = Path(tmp)
            image_data = None
            if pixels is not None:
                image_data = str(root / "reference.npz")
                np.savez(image_data, pixel_values=pixels)
            request = dict(family="gemma3", model_path=model_path, input_ids=ids,
                           image_spans=spans, image_data=image_data,
                           max_tokens=max_length, sampling=sampling_mode)
            (root / "request.json").write_text(json.dumps(request))
            shared.run_process([str(python), str(Path(__file__).with_name("qwen21_prompt_worker.py")), str(root)],
                               logs / "gemma3-prompt.log")
            result = json.loads((root / "result.json").read_text())
            return tokenizer.decode(result["token_ids"]), ""
