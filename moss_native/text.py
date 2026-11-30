"""Qwen3.5 final hidden states for MOSS, fresh unpadded forwards per prompt."""
from pathlib import Path
import json
import numpy as np
import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten
from .contract import ASSETS
from .tensor_io import TensorSource
from .arithmetic import silu, sigmoid


class ReferenceNorm(nn.Module):
    """HF Qwen norm: FP32 shifted weight/multiply, then original activation dtype."""
    def __init__(self,dim,eps=1e-6):
        super().__init__()
        self.weight=mx.ones(dim,dtype=mx.float32)
        self.eps=eps

    def __call__(self,x):
        return mx.fast.rms_norm(x.astype(mx.float32),self.weight,self.eps).astype(x.dtype)


class ReferenceGatedNorm(nn.Module):
    """HF GatedDeltaNet preserves a BF16 boundary BEFORE learned gain/gate."""
    def __init__(self,dim,eps=1e-6):
        super().__init__()
        self.weight=mx.ones(dim,dtype=mx.float32)
        self.eps=eps

    def __call__(self,x,gate=None):
        normalized=mx.fast.rms_norm(x.astype(mx.float32),None,self.eps).astype(x.dtype)
        value=normalized*self.weight
        if gate is not None:
            value=value.astype(mx.float32)*silu(gate.astype(mx.float32))
        return value.astype(x.dtype)


def validate_config(config):
    official = json.loads((ASSETS/'text_encoder_config.json').read_text())
    if config.get('model_type') != 'qwen3_5':
        raise ValueError('MOSS requires Qwen3.5-9B')
    text = config.get('text_config',{})
    for key in ('hidden_size','intermediate_size','num_hidden_layers','num_attention_heads',
                'num_key_value_heads','head_dim','vocab_size','linear_num_key_heads',
                'linear_num_value_heads','linear_key_head_dim','linear_value_head_dim',
                'linear_conv_kernel_dim','full_attention_interval','rms_norm_eps',
                'rope_parameters','layer_types','attn_output_gate','attention_bias'):
        if text.get(key) != official['text_config'].get(key):
            raise ValueError(f'Unsupported Qwen3.5 text contract: {key}')
    return text


def load_tokenizer(path):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
    for token, expected in {'<|im_start|>':248045,'<|im_end|>':248046,
                            '<think>':248068,'<|endoftext|>':248044}.items():
        if tokenizer.convert_tokens_to_ids(token) != expected:
            raise ValueError(f'MOSS tokenizer token mismatch: {token}')
    if not tokenizer.chat_template:
        raise ValueError('Official MOSS tokenizer/chat template required')
    return tokenizer


def comfy_token_ids(tokenizer, prompt, max_length=None):
    """Native MOSS caption semantics; explicit budgets reject, never truncate."""
    if not isinstance(prompt, str) or (max_length is not None and
            (type(max_length) is not int or max_length < 1)):
        raise ValueError('Invalid MOSS prompt/token budget')
    formatted = prompt if prompt.startswith('<|im_start|>') else (
        '<|im_start|>user\n' + prompt.strip() +
        '<|im_end|>\n<|im_start|>assistant\n<think>\n')
    # SDTokenizer still unescapes important parentheses with weights disabled.
    formatted = formatted.replace('\\)', '\0\1').replace('\\(', '\0\2')
    formatted = formatted.replace('\0\1', ')').replace('\0\2', '(')
    ids = tokenizer(formatted, truncation=False, return_attention_mask=False)['input_ids']
    if max_length is not None and len(ids) > max_length:
        raise ValueError(f'MOSS prompt has {len(ids)} tokens, exceeding the explicit budget {max_length}')
    return ids


def token_ids(tokenizer, prompt, max_length=None, *, execution_contract='hf'):
    if execution_contract == 'comfy':
        return comfy_token_ids(tokenizer, prompt, max_length)
    if execution_contract != 'hf':
        raise ValueError('Unknown MOSS text execution contract')
    max_length = 4096 if max_length is None else max_length
    if not isinstance(prompt,str) or type(max_length) is not int or not 1 <= max_length <= 4096:
        raise ValueError('Invalid MOSS prompt/token budget')
    formatted = tokenizer.apply_chat_template([{'role':'user','content':prompt}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=True)
    return tokenizer(formatted, truncation=True, max_length=max_length, return_attention_mask=False)['input_ids']


def comfy_attention_mask(ids, pad_token=248044):
    """SDClipModel.process_tokens mask, without running an embedding lookup."""
    result = []
    eos = left_pad = False
    for index, token in enumerate(ids):
        if index == 0 and token == pad_token:
            left_pad = True
        if eos or (left_pad and token == pad_token):
            result.append(False)
        else:
            result.append(True)
            left_pad = False
        if not eos and token == pad_token and not left_pad:
            result[-1] = False
            eos = True
    return np.asarray([result], dtype=bool)


def comfy_l2_normalize(value):
    value = value.astype(mx.float32)
    return value / mx.maximum(mx.sqrt(mx.sum(value * value, axis=-1, keepdims=True)), 1e-12)


def build_text_model(config, *, execution_contract='hf'):
    if execution_contract not in ('hf', 'comfy'):
        raise ValueError('Unknown MOSS text execution contract')
    # Pinned package. The underlying model returns the final normalized state;
    # neither vision tower nor language-generation head participates in T2I.
    from mlx_vlm.models.qwen3_5.config import TextConfig
    from mlx_vlm.models.qwen3_5.language import Qwen3_5Model,Qwen3_5GatedDeltaNet,Qwen3_5MLP,Qwen3_5Attention
    class MOSSAttention(Qwen3_5Attention):
        def __call__(self,x,mask=None,cache=None,position_ids=None,position_embeddings=None):
            if cache is not None:raise ValueError('MOSS attention requires fresh state')
            batch,length,_=x.shape
            q,k,v,gate,mask=self._prepare_projected_qkv(
                self.q_proj(x),self.k_proj(x),self.v_proj(x),None,
                position_ids,position_embeddings,mask)
            # Match the independently pinned HF eager oracle: BF16 QK output
            # BEFORE scaling, FP32 softmax, restore dtype BEFORE value matmul.
            # MLX fast's short-head256 fallback scales Q before QK instead.
            repeats=q.shape[1]//k.shape[1]
            if repeats!=1:
                k=mx.repeat(k,repeats,axis=1);v=mx.repeat(v,repeats,axis=1)
            scores=(q@k.swapaxes(-1,-2))*self.scale
            if isinstance(mask,str):
                if mask!='causal':raise ValueError('Unsupported fresh MOSS attention mask')
                allowed=mx.arange(k.shape[-2])[None,:]<=mx.arange(length)[:,None]
                scores=mx.where(allowed,scores,float('-inf'))
            elif mask is not None:
                scores=mx.where(mask,scores,float('-inf')) if mask.dtype==mx.bool_ else scores+mask
            weights=mx.softmax(scores.astype(mx.float32),axis=-1).astype(q.dtype)
            out=(weights@v).transpose(0,2,1,3).reshape(batch,length,-1)
            return self.o_proj(out*sigmoid(gate))
    class MOSSMLP(Qwen3_5MLP):
        def __call__(self,x):
            # HF rounds the COMPLETE SiLU once before the separate BF16
            # gate/up multiplication. The generic swiglu rounds sigmoid first.
            return self.down_proj(silu(self.gate_proj(x))*self.up_proj(x))
    class MOSSDeltaNet(Qwen3_5GatedDeltaNet):
        def __init__(self,args):
            super().__init__(args)
            self.norm=ReferenceGatedNorm(self.head_v_dim,self.layer_norm_epsilon)
        def _normalize_qk(self,q,k):
            d=k.shape[-1]
            if execution_contract == 'comfy':
                return comfy_l2_normalize(q)*(d**-.5), comfy_l2_normalize(k)
            def normalize(x):
                # Selected current HF d4804f9 / FLA-aligned contract: promote
                # BEFORE l2norm, then retain FP32 through query scaling and
                # recurrence. Historical 5.14 BF16-before-norm is diagnostic.
                x=x.astype(mx.float32)
                denom=mx.sum(x*x,axis=-1,keepdims=True)+1e-6
                return x*mx.rsqrt(denom)
            return normalize(q)*(d**-.5),normalize(k)

        def __call__(self,inputs,mask=None,cache=None):
            # MOSS conditioning is always a fresh unpadded forward. Reuse the
            # upstream recurrence kernel with FP32 operands, preserving HF's
            # BF16 boundary before its gated norm; no persistent decode cache.
            if cache is not None:raise ValueError('MOSS text encoding requires fresh DeltaNet state')
            from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_kernel,gated_delta_chunked,gated_delta_ops
            bsz,length,_=inputs.shape
            mixed=self.in_proj_qkv(inputs)
            z=self.in_proj_z(inputs).reshape(bsz,length,-1,self.head_v_dim)
            b,a=self._project_gates(inputs)
            if mask is not None:mixed=mx.where(mask[...,None],mixed,0)
            conv_input=mx.concatenate((mx.zeros((bsz,self.conv_kernel_size-1,self.conv_dim),dtype=inputs.dtype),mixed),1)
            if length==1 and inputs.dtype in (mx.bfloat16,mx.float16):
                conv=silu(self._causal_conv1d_decode(conv_input))
            else:conv=silu(self.conv1d(conv_input))
            q,k,v=[t.reshape(bsz,length,h,d) for t,h,d in zip(
                mx.split(conv,[self.key_dim,2*self.key_dim],-1),
                [self.num_k_heads,self.num_k_heads,self.num_v_heads],
                [self.head_k_dim,self.head_k_dim,self.head_v_dim])]
            q,k=self._normalize_qk(q,k)
            # HF explicitly promotes a BEFORE adding dt_bias and softplus.
            decay=mx.exp(-mx.exp(self.A_log.astype(mx.float32))*nn.softplus(a.astype(mx.float32)+self.dt_bias.astype(mx.float32)))
            beta=sigmoid(b).astype(mx.float32)
            state=mx.zeros((bsz,self.num_v_heads,self.head_v_dim,self.head_k_dim),dtype=mx.float32)
            args=(q,k,v.astype(mx.float32),decay,beta,state,mask)
            if not self.training and mx.default_device()==mx.gpu and mx.metal.is_available():
                out,_=gated_delta_kernel(*args)
            elif length>1:out,_=gated_delta_chunked(*args)
            else:out,_=gated_delta_ops(*args)
            out=self.norm(out.astype(conv.dtype),z)
            return self.out_proj(out.reshape(bsz,length,-1))
    args=TextConfig.from_dict(config)
    model=Qwen3_5Model(args)
    for layer in model.layers:
        layer.mlp=MOSSMLP(args.hidden_size,args.intermediate_size)
        layer.input_layernorm=ReferenceNorm(args.hidden_size,args.rms_norm_eps)
        layer.post_attention_layernorm=ReferenceNorm(args.hidden_size,args.rms_norm_eps)
        if layer.is_linear:
            layer.linear_attn=MOSSDeltaNet(args)
        else:
            layer.self_attn=MOSSAttention(args)
            # HF first stores cos/sin in the activation dtype, then separately
            # rounds both rotary products. The upstream fused Metal apply
            # retains FP32 c/s and products until its final store instead.
            # Instance-local: shared MLX-VLM/Suite rotary paths stay unchanged.
            layer.self_attn.rotary_emb.fused_apply=False
            layer.self_attn.q_norm=ReferenceNorm(args.head_dim,args.rms_norm_eps)
            layer.self_attn.k_norm=ReferenceNorm(args.head_dim,args.rms_norm_eps)
    model.norm=ReferenceNorm(args.hidden_size,args.rms_norm_eps)
    model.eval()
    return model


def text_key(key):
    if key.startswith('model.language_model.'):
        return key[len('model.language_model.'):]
    return None


def normalize_tensor(key, value, *, execution_contract='hf'):
    if execution_contract not in ('hf', 'comfy'):
        raise ValueError('Unknown MOSS text execution contract')
    if key.endswith('conv1d.weight'):
        if value.ndim != 3 or value.shape[1] != 1:
            raise ValueError('Expected HF DeltaNet convolution layout [out,1,k]')
        value = value.transpose(0,2,1)
    suffixes = ('.input_layernorm.weight','.post_attention_layernorm.weight',
                '.q_norm.weight','.k_norm.weight')
    if key == 'norm.weight' or key.endswith(suffixes):
        if execution_contract == 'comfy':
            # Native RMSNorm.scale adds in the stored norm dtype, then casts.
            return (value + mx.array(1, dtype=value.dtype)).astype(mx.float32)
        # HF multiplies the FP32 normalized activation by (1 + weight.float())
        # before casting back. Preserve that sum in FP32 for trained BF16 norms.
        value = value.astype(mx.float32) + 1
    return value


def validate_source_coverage(source, expected):
    mapping={}
    consumed=set()
    for key in source.header:
        target=text_key(key)
        if target not in expected:
            continue
        mapping[target]=key
        consumed.add(key)
        file=source.files[source.mapping[key]]
        descriptor=file.descriptor(key) if key.endswith('.weight') else None
        if descriptor is not None:
            base=key.removesuffix('.weight')
            consumed.add(base+'.comfy_quant')
            sidecars=['weight_scale'] if descriptor['format']=='int8_tensorwise' else ['weight_codebook','weight_s_rel','weight_s_channel']
            if base+'.weight_correction' in file.header:sidecars.append('weight_correction')
            for name in sidecars:
                side=base+'.'+name
                if side not in file.header:raise ValueError(f'Missing quant sidecar: {side}')
                consumed.add(side)
    actual={k for k in source.header if text_key(k) is not None}
    if consumed!=actual or mapping.keys()!=expected.keys():
        raise ValueError(f'Qwen3.5 exact coverage failed: unknown={sorted(actual-consumed)}, '
                         f'missing={sorted(expected.keys()-mapping.keys())}')
    return mapping


class TextEncoder:
    def __init__(self, model, tokenizer, *, execution_contract='hf'):
        self.model, self.tokenizer = model, tokenizer
        self.execution_contract = execution_contract

    def encode(self, prompt, max_length=None, *, observer=None):
        ids = token_ids(self.tokenizer, prompt, max_length, execution_contract=self.execution_contract)
        return self.encode_ids(ids, observer=observer)

    def encode_ids(self, ids, *, observer=None):
        if not ids:
            raise ValueError('Empty prompt tokens')
        if observer is not None and self.execution_contract != 'comfy':
            raise ValueError('Layer observation requires the explicit native Comfy text contract')
        inputs = mx.array([ids], dtype=mx.int32)
        # Equal axes for text-only mRoPE; no persistent KV or DeltaNet states.
        positions = mx.broadcast_to(mx.arange(len(ids))[None,None,:], (3,1,len(ids)))
        if self.execution_contract == 'comfy':
            # Qwen3_5Model ignores its external mask argument. Reuse its actual
            # layers, providing native mask semantics explicitly and evaluating
            # each layer before the next materializes a dense quantized weight.
            keep = comfy_attention_mask(ids)
            minimum = np.finfo(np.float32).min / 4
            bias = mx.where(mx.array(keep)[:, None, None, :], 0., minimum)
            causal = mx.arange(len(ids))[None, :] > mx.arange(len(ids))[:, None]
            bias = bias + mx.where(causal, minimum, 0.)[None, None, :, :]
            result = self.model.embed_tokens(inputs).astype(mx.float32)
            if observer is not None:
                mx.eval(result)
                observer('embed', result)
            for index, layer in enumerate(self.model.layers):
                result = layer(result, mask=None if layer.is_linear else bias,
                               cache=None, position_ids=positions)
                mx.eval(result)
                if observer is not None:
                    observer('layer.' + str(index), result)
            result = self.model.norm(result)
        else:
            result = self.model(inputs, cache=None, position_ids=positions)
        mx.eval(result)
        if not bool(mx.all(mx.isfinite(result))):
            raise FloatingPointError('Nonfinite Qwen3.5 conditioning')
        if observer is not None:
            observer('final', result)
        return result, np.ones((1,len(ids)), dtype=bool)


def load_text(path, tokenizer_path, precision='bf16', *, execution_contract='hf'):
    if execution_contract not in ('hf', 'comfy'):
        raise ValueError('Unknown MOSS text execution contract')
    if precision not in ('bf16','fp32'):
        raise ValueError('Unsupported MOSS text precision')
    path = Path(path).expanduser().resolve(strict=True)
    cfg_path = path/'config.json' if path.is_dir() else ASSETS/'text_encoder_config.json'
    config = json.loads(cfg_path.read_text())
    text = validate_config(config)
    tokenizer = load_tokenizer(tokenizer_path)
    source = TensorSource(path)
    model = build_text_model(text, execution_contract=execution_contract)
    expected = dict(tree_flatten(model.parameters()))
    mapping = validate_source_coverage(source,expected)
    expected_shapes = {key: value.shape for key, value in expected.items()}
    del expected
    allowed_unused = ('model.visual.','lm_head.','mtp.')
    if any(text_key(k) is None and not k.startswith(allowed_unused) for k in source.header):
        raise ValueError('Unknown text-encoder tensor namespace')
    if execution_contract == 'comfy':
        from .comfy_text_quant import (ComfyInt8Linear, ComfyInt8Embedding, ComfyW4Linear,
            ComfyDenseEmbedding, ComfyDenseLinear, ComfyDenseConv1d)
        # Match native llama_detect's storage dtype, including embedding rows.
        norm_key = mapping['norm.weight']
        norm_dtype = {'BF16': mx.bfloat16, 'F16': mx.float16, 'F32': mx.float32}[source.header[norm_key]['dtype']]
        # Reject unproved native quant contracts before loading any payload.
        for target, key in mapping.items():
            file = source.files[source.mapping[key]]
            desc = file.descriptor(key) if key.endswith('.weight') else None
            if desc is not None and desc['format'] == 'asym_w4a8_int8':
                if target == 'embed_tokens.weight':
                    raise ValueError('Native Comfy does not support packed W4 embeddings; the explicit historical HF contract remains available')
    for target, key in mapping.items():
        if execution_contract == 'comfy':
            file = source.files[source.mapping[key]]
            desc = file.descriptor(key) if key.endswith('.weight') else None
            if desc is not None:
                shape = tuple(file.header[key]['shape'])
                if desc['format'] == 'asym_w4a8_int8':
                    shape = (shape[0], shape[1]*2)
                if shape != tuple(expected_shapes[target]):
                    raise ValueError(f'Qwen3.5 weight geometry mismatch: {key}')
                module = (ComfyInt8Embedding(file, key, norm_dtype) if target == 'embed_tokens.weight'
                          else ComfyW4Linear(file, key) if desc['format'] == 'asym_w4a8_int8'
                          else ComfyInt8Linear(file, key))
                set_text_module(model, target.removesuffix('.weight'), module)
                continue
        value = source.tensor(key)
        if execution_contract == 'comfy':
            # Actual native MPS reference uses the classic ModelPatcher and
            # load_state_dict(assign=False). Even F32 A_log/dt_bias sources are
            # copied into the norm-detected model storage dtype before use.
            value = value.astype(norm_dtype)
        if execution_contract == 'hf' and precision=='fp32':value=value.astype(mx.float32)
        value = normalize_tensor(target,value,execution_contract=execution_contract)
        if value.shape != expected_shapes[target]:
            raise ValueError(f'Qwen3.5 weight geometry mismatch: {key}')
        mx.eval(value)
        if execution_contract == 'comfy' and target == 'embed_tokens.weight':
            model.embed_tokens = ComfyDenseEmbedding(value)
        elif execution_contract == 'comfy' and target.endswith('.weight') and isinstance(get_text_module(model, target.removesuffix('.weight')), nn.Linear):
            set_text_module(model, target.removesuffix('.weight'), ComfyDenseLinear(value))
        elif execution_contract == 'comfy' and target.endswith('.conv1d.weight'):
            path = target.removesuffix('.weight')
            set_text_module(model, path, ComfyDenseConv1d(value, get_text_module(model, path)))
        else:
            model.load_weights([(target,value)],strict=False)
    # Each expected key has been loaded; strict coverage was checked before reads.
    model.eval()
    return TextEncoder(model,tokenizer,execution_contract=execution_contract)


def set_text_module(model, path, value):
    """Replace an existing leaf; never synthesize a missing source projection."""
    parts = path.split('.')
    owner = model
    for part in parts[:-1]:
        owner = owner[int(part)] if isinstance(owner, list) else getattr(owner, part)
    if not hasattr(owner, parts[-1]):
        raise ValueError(f'Missing Qwen3.5 projection: {path}')
    setattr(owner, parts[-1], value)


def get_text_module(model, path):
    for part in path.split('.'):
        model = model[int(part)] if isinstance(model, list) else getattr(model, part)
    return model
