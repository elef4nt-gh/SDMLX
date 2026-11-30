"""Autoregressive Qwen3.5 for the optional MOSS prompt generator."""
import json

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten

from .comfy_text_quant import ComfyInt8Embedding, ComfyInt8Weight, ComfyW4Linear
from .contract import ASSETS
from .tensor_io import TensorSource, hadamard
from .text import comfy_token_ids, get_text_module, load_tokenizer, set_text_module


class GenerationEmbedding(ComfyInt8Embedding):
    def __call__(self, ids):
        return super().__call__(ids).astype(mx.bfloat16)


class GenerationLinear(nn.Module):
    """Exact signed INT8 codes, per-row gains and input-basis ConvRot."""
    def __init__(self, source):
        super().__init__()
        rows, width = source.qdata.shape
        # The Metal affine QMM accepts unsigned packed codes. The -128 bias
        # below restores the signed value without changing a weight code.
        self.packed = (source.qdata.view(mx.uint8) ^ 128).view(mx.uint32)
        groups = (rows, width // 64)
        self.gains = mx.ones(groups, dtype=mx.float32)
        self.offsets = mx.full(groups, -128., dtype=mx.float32)
        self.row_scale = source.scale.reshape(-1)
        desc = source._descriptor
        self.rotation = hadamard(desc.get('convrot_groupsize', 256)) if desc.get('convrot') else None
        mx.eval(self.packed, self.gains, self.offsets)

    def __call__(self, x):
        values = x.astype(mx.float32)
        if self.rotation is not None:
            values = (values.reshape(-1, self.rotation.shape[0]) @ self.rotation).reshape(x.shape)
        result = mx.quantized_matmul(values, self.packed, self.gains, self.offsets,
                                     transpose=True, group_size=64, bits=8)
        return (result * self.row_scale).astype(x.dtype)


def load_generation_model(path, *, vision):
    from mlx_vlm.models.qwen3_5 import Model, ModelConfig
    from mlx_vlm.models.qwen3_5.qwen3_5 import sanitize_key

    source = TensorSource(path)
    if 'lm_head.weight' not in source.header:
        raise ValueError('This MOSS encoder lacks the separate lm_head.weight needed for generation.')
    config = ModelConfig.from_dict(json.loads((ASSETS / 'text_encoder_config.json').read_text()))
    model = Model(config)
    expected = {key: value.shape for key, value in tree_flatten(model.parameters())
                if vision or not key.startswith('vision_tower.')}
    # Quant descriptors and sidecars are read by the owning weight operator.
    mapping = {sanitize_key(key): key for key in source.header if sanitize_key(key) in expected}
    missing = expected.keys() - mapping.keys()
    if missing:
        raise ValueError(f'MOSS generation checkpoint is missing {sorted(missing)[0]}')
    for target, key in mapping.items():
        file = source.files[source.mapping[key]]
        desc = file.descriptor(key) if key.endswith('.weight') else None
        if desc:
            module_path = target.removesuffix('.weight')
            original = get_text_module(model, module_path)
            shape = tuple(file.header[key]['shape'])
            if desc['format'] == 'asym_w4a8_int8':
                shape = (shape[0], shape[1] * 2)
            if shape != expected[target]:
                raise ValueError(f'Invalid MOSS generation weight shape for {key}')
            if desc['format'] == 'int8_tensorwise':
                if isinstance(original, nn.Embedding):
                    embedding = GenerationEmbedding(file, key, mx.bfloat16)
                    set_text_module(model, module_path, embedding)
                    continue
                weight = ComfyInt8Weight(file, key)
                if isinstance(original, nn.Linear) and 'bias' not in original and shape[1] % 64 == 0:
                    set_text_module(model, module_path, GenerationLinear(weight))
                    continue
            else:
                weight = ComfyW4Linear(file, key)
            value = weight.reconstruct().astype(mx.bfloat16)
        else:
            value = model.sanitize({key: source.tensor(key)})[target]
        if value.shape != expected[target]:
            raise ValueError(f'Invalid MOSS generation weight shape for {key}')
        mx.eval(value)
        model.load_weights([(target, value)], strict=False)
    model.eval()
    return model


def generate(request, inputs):
    if not mx.metal.is_available():
        raise RuntimeError('MOSS prompt generation requires an available Metal GPU.')
    mx.set_default_device(mx.gpu)
    from mlx_vlm.generate.ar import generate_step
    from qwen21_prompt_worker import expand_image_tokens, penalty_options, reference_sampler

    tokenizer = load_tokenizer(request['tokenizer'])
    tokens = comfy_token_ids(tokenizer, request['formatted'])
    pixels = None
    image_args = {}
    if 'grids' in inputs:
        grids = inputs['grids']
        tokens = expand_image_tokens(tokens, grids, tokenizer.convert_tokens_to_ids('<|image_pad|>'))
        pixels = mx.array(inputs['pixels'])
        image_args['image_grid_thw'] = mx.array(grids)
    model = load_generation_model(request['path'], vision=pixels is not None)
    options = request['sampling']
    mx.random.seed(int(options.get('seed', 0)))
    ids = mx.array([tokens])
    results = []
    eos = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids('<|endoftext|>')}
    for token, _ in generate_step(ids, model, pixels, mx.ones_like(ids),
                                  max_tokens=request['max_tokens'],
                                  sampler=reference_sampler(options),
                                  **penalty_options(options), **image_args):
        if token in eos:
            break
        results.append(token)
    return tokenizer.decode(results, skip_special_tokens=False)
