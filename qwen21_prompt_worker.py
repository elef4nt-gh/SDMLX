"""Executed only by the isolated pinned MLX-VLM interpreter."""
from pathlib import Path
import json
import sys


def expand_image_tokens(tokens, grids, image_token):
    """One ordered image-pad token becomes one token per merged vision patch."""
    result, index = [], 0
    for token in tokens:
        if token == image_token and index < len(grids):
            t, h, w = (int(x) for x in grids[index])
            if t != 1 or h <= 0 or w <= 0 or h % 2 or w % 2:
                raise ValueError("Unexpected Qwen35 image grid")
            result.extend([token] * (t * h * w // 4))
            index += 1
        else:
            result.append(token)
    if index != len(grids):
        raise ValueError("Prompt image placeholders do not match reference images")
    return result


def reference_sampler(options):
    """Comfy BaseGenerate filter order, implemented in MLX (PRNG is backend-local)."""
    import mlx.core as mx
    sampled = options.get("sampling_mode") == "on"
    def sample(logits):
        if not sampled:
            return mx.argmax(logits, axis=-1)
        values = logits.astype(mx.float32) / float(options.get("temperature", 1.))
        indices = mx.argsort(-values, axis=-1)
        top_k = int(options.get("top_k", 50))
        if top_k > 0:
            indices = indices[..., :min(top_k, values.shape[-1])]
        values = mx.take_along_axis(values, indices, axis=-1)
        min_p = float(options.get("min_p", 0.))
        if min_p > 0:
            probabilities = mx.softmax(values, axis=-1)
            values = mx.where(probabilities < min_p * mx.max(probabilities, axis=-1, keepdims=True),
                              -float("inf"), values)
        top_p = float(options.get("top_p", 1.))
        if top_p < 1.:
            remove = mx.cumsum(mx.softmax(values, axis=-1), axis=-1) > top_p
            remove = remove & (mx.arange(values.shape[-1]) > 0)
            values = mx.where(remove, -float("inf"), values)
        chosen = mx.random.categorical(values)[..., None]
        return mx.take_along_axis(indices, chosen, axis=-1).squeeze(-1)
    return sample


def penalty_options(options):
    sampled = options.get("sampling_mode") == "on"
    repetition = options.get("repetition_penalty", 1.) if sampled else 1.
    presence = options.get("presence_penalty", 0.) if sampled else 0.
    # mlx-vlm 0.7.4 slices tokens[-context_size:]; 0 means the complete
    # generated history, while None raises. Greedy Comfy skips penalties.
    return {"repetition_penalty": repetition if repetition != 1. else None,
            "presence_penalty": presence if presence != 0. else None,
            "repetition_context_size": 0, "presence_context_size": 0}


def reset_request_state(model):
    language = model.language_model
    for name in ('_position_ids', '_rope_deltas'):
        if hasattr(language, name):
            setattr(language, name, None)


def generate_qwen(model, processor, request):
    import mlx.core as mx
    from mlx_vlm.generate import generate
    reset_request_state(model)
    options = request["sampling"]
    sampled = options.get("sampling_mode") == "on"
    mx.random.seed(int(options.get("seed", 0)))
    prepared = {}
    if request.get("image_data"):
        import numpy as np
        with np.load(request["image_data"], allow_pickle=False) as data:
            grids = data["image_grid_thw"]
            tokens = processor.tokenizer.encode(request["prompt"], add_special_tokens=False)
            tokens = expand_image_tokens(tokens, grids, int(model.config.image_token_id))
            prepared = {"input_ids": mx.array([tokens]), "mask": mx.ones((1, len(tokens)), dtype=mx.int32),
                        "pixel_values": mx.array(data["pixel_values"]), "image_grid_thw": mx.array(grids)}
    try:
        result = generate(model, processor, request["prompt"],
            max_tokens=request["max_tokens"], temperature=options.get("temperature", 1.) if sampled else 0.,
            top_k=options.get("top_k", 50), top_p=options.get("top_p", 1.), min_p=options.get("min_p", 0.),
            sampler=reference_sampler(options),
            verbose=False, **penalty_options(options), **prepared)
        mx.synchronize()
        return {"text": result.text}
    finally:
        reset_request_state(model)


class ResidentQwen:
    """Model/processor only: request-local KV, images, PRNG and position state."""
    def __init__(self):
        self.key = self.model = self.processor = None

    def run(self, request, key):
        from mlx_vlm import load
        if self.model is None or self.key != key:
            self.model = self.processor = None
            import gc
            import mlx.core as mx
            gc.collect()
            mx.clear_cache()
            self.model, self.processor = load(request['model_path'], strict=True, trust_remote_code=False)
            self.key = key
        return generate_qwen(self.model, self.processor, request)


def write_result(root, result):
    temporary = root/'result.json.tmp'
    temporary.write_text(json.dumps(result))
    temporary.replace(root/'result.json')


def main(root):
    request = json.loads((root / "request.json").read_text())
    if request.get("family") == "gemma3":
        from gemma3_prompt import run_worker
        write_result(root, run_worker(request, reference_sampler(request["sampling"])))
    else:
        write_result(root, ResidentQwen().run(request, 'one-shot'))


def serve(idle_seconds):
    import os
    import select
    import threading
    import traceback
    parent = os.getppid()
    def watch_parent():
        while True:
            # stdin EOF handles ordinary exit; also exit during a running
            # generation if Comfy dies without reaching atexit/cleanup.
            threading.Event().wait(1)
            if os.getppid() != parent:
                os._exit(0)
    threading.Thread(target=watch_parent, daemon=True).start()
    resident = ResidentQwen()
    while select.select([sys.stdin], [], [], idle_seconds)[0]:
        line = sys.stdin.readline()
        if not line:
            return
        command = json.loads(line)
        root = Path(command['root'])
        try:
            request = json.loads((root/'request.json').read_text())
            if request.get('family') == 'gemma3':
                raise ValueError('Gemma remains on its one-shot worker path')
            result = resident.run(request, command['key'])
            # Do not retain last prompt/reference arrays or request-local KV.
            del request
            import gc
            import mlx.core as mx
            gc.collect()
            mx.clear_cache()
            write_result(root, result)
        except BaseException as exc:
            traceback.print_exc()
            write_result(root, {'error': f'{type(exc).__name__}: {exc}'})
            return


if __name__ == "__main__":
    if sys.argv[1] == '--serve':
        serve(float(sys.argv[2]))
    else:
        main(Path(sys.argv[1]))
