"""Qwen3-VL visual grounding for Krea reference adapters (MLX inference).

Comfy preprocessing/MRoPE semantics, local to Krea; shared text-only paths and
common vision modules are not modified. Reference pins in the project lab note.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F
import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten

from .text_encoder import PREFIX, SUFFIX
from .contract import KREA2_TEXT_LAYERS

VISION_BLOCK = '<|vision_start|><|image_pad|><|vision_end|>'


def image_patches(image):
    """Comfy Qwen3VL: first batch item, RGB, patch16, merge2, temporal2."""
    image = torch.as_tensor(image).detach().cpu().float()
    if image.ndim != 4 or image.shape[0] < 1 or image.shape[-1] < 3:
        raise ValueError('Krea grounding expects a nonempty BHWC RGB image')
    h, w = image.shape[1:3]
    hh, ww = round(h/32)*32, round(w/32)*32
    if hh*ww > 12845056:
        scale = math.sqrt(h*w/12845056)
        hh, ww = max(32, math.floor(h/scale/32)*32), max(32, math.floor(w/scale/32)*32)
    elif hh*ww < 3136:
        scale = math.sqrt(3136/(h*w))
        hh, ww = math.ceil(h*scale/32)*32, math.ceil(w*scale/32)*32
    x = F.interpolate(image[:1,...,:3].movedim(-1,1), (hh,ww), mode='bilinear', align_corners=False)[0]
    gh, gw = hh//16, ww//16
    x = (x-.5)/.5
    x = x[None].repeat(2,1,1,1).reshape(1,2,3,gh//2,2,16,gw//2,2,16)
    return x.permute(0,3,6,4,7,2,1,5,8).reshape(gh*gw,3*2*16*16).numpy(), (1,gh,gw)


def normalize_vision_key(key):
    for prefix in ('text_encoders.qwen3vl_4b.transformer.', 'text_encoders.qwen3.transformer.'):
        key = key.removeprefix(prefix)
    while key.startswith('model.'):
        key = key[6:]
    return key[7:] if key.startswith('visual.') else None


def make_vision(**config):
    from sdmlx_qwen_native.models.common_models.qwen3_vl.qwen3_vl_vision_model import Qwen3VLVisionModel
    from .transformer import gelu_tanh
    class KreaVision(Qwen3VLVisionModel):
        def __call__(self, hidden_states, grid_thw, return_deepstack=False):
            return vision_forward(self, hidden_states, grid_thw, return_deepstack)
    model = KreaVision(**config)
    # Comfy uses exact GELU here, unlike HF's tanh merger. This must be local:
    # changing the shared class would alter FLUX/Qwen encoder behavior.
    for merger in [model.merger, *model.deepstack_merger_list]:
        merger.act_fn = nn.gelu
    for block in model.blocks:
        # The shared helper's mx.sqrt(float) creates a strong FP32 scalar and
        # promotes all subsequent activations. Torch GELU returns the input dtype.
        block.mlp.act_fn = lambda x: gelu_tanh(x.astype(mx.float32)).astype(x.dtype)
    return model


def vision_position_embeddings(model, height, width):
    """Comfy casts interpolation weights to the learned-position dtype first."""
    h=mx.linspace(0,model.num_grid_per_side-1,height)
    w=mx.linspace(0,model.num_grid_per_side-1,width)
    hf,wf=h.astype(mx.int32),w.astype(mx.int32)
    hc,wc=mx.minimum(hf+1,model.num_grid_per_side-1),mx.minimum(wf+1,model.num_grid_per_side-1)
    dh,dw=h-hf,w-wf
    indices=mx.stack([(hh[:,None]*model.num_grid_per_side+ww[None,:]).reshape(-1)
                      for hh,ww in ((hf,wf),(hf,wc),(hc,wf),(hc,wc))])
    weights=mx.stack([((1-dh)[:,None]*(1-dw)[None,:]).reshape(-1),
                      ((1-dh)[:,None]*dw[None,:]).reshape(-1),
                      (dh[:,None]*(1-dw)[None,:]).reshape(-1),
                      (dh[:,None]*dw[None,:]).reshape(-1)]).astype(model.pos_embed.weight.dtype)
    values=model.pos_embed(indices)*weights[...,None]
    values=values[0]+values[1]+values[2]+values[3]
    merge=model.spatial_merge_size
    return values.reshape(height//merge,merge,width//merge,merge,-1).transpose(0,2,1,3,4).reshape(height*width,-1)


def vision_forward(model, patches, grid, return_deepstack=False):
    """One image per call, matching Comfy's first-batch-image preprocessing.

Keep RoPE arithmetic FP32, then restore Q/K dtype before SDPA (Comfy contract).
Shared vision implementation otherwise upcasts activations, so do this locally.
"""
    if grid.shape != (1,3) or int(grid[0,0]) != 1:
        raise ValueError('Krea grounding vision expects one still image per encoder call')
    h,w=int(grid[0,1]),int(grid[0,2])
    value=model.patch_embed(patches)
    value=value+vision_position_embeddings(model,h,w).astype(value.dtype)
    rotation=model._rot_pos_emb(model.rotary_pos_emb,model.spatial_merge_size,grid)
    rotation=mx.concatenate((rotation,rotation),axis=-1)
    cosine,sine=mx.cos(rotation)[:,None,:],mx.sin(rotation)[:,None,:]
    deepstack=[]
    for index,block in enumerate(model.blocks):
        attn=block.attn;normalized=block.norm1(value)
        qkv=attn.qkv(normalized).reshape(h*w,3,attn.num_heads,attn.head_dim)
        q,k,v=(qkv[:,i] for i in range(3))
        def rotate(x):
            dtype=x.dtype;x=x.astype(mx.float32);half=x.shape[-1]//2
            rotated=mx.concatenate((-x[...,half:],x[...,:half]),axis=-1)
            return (x*cosine+rotated*sine).astype(dtype)
        q,k=rotate(q),rotate(k)
        attended=mx.fast.scaled_dot_product_attention(q.transpose(1,0,2)[None],
            k.transpose(1,0,2)[None],v.transpose(1,0,2)[None],scale=attn.scaling)
        attended=attended[0].transpose(1,0,2).reshape(h*w,-1)
        value=value+attn.proj(attended)
        value=value+block.mlp(block.norm2(value))
        if return_deepstack and index in model.deepstack_visual_indexes:
            deepstack.append(model.deepstack_merger_list[model.deepstack_visual_indexes.index(index)](value))
        mx.eval(value)
    return model.merger(value),deepstack if return_deepstack else None


def load_vision(weights_path):
    from .checkpoints import CheckpointSource
    source = CheckpointSource(weights_path)
    mapping = {}
    for raw in source.tensors:
        key = normalize_vision_key(raw)
        if key is None: continue
        if key in mapping: raise ValueError(f'Duplicate Qwen3-VL visual tensor: {key}')
        mapping[key] = raw
    if not mapping:
        raise ValueError('Krea reference encoding requires the complete Qwen3-VL-4B encoder including visual weights, not a text-only export')
    vision = make_vision()
    expected = dict(tree_flatten(vision.parameters()))
    loaded = {}
    for key, value in expected.items():
        if key == 'rotary_pos_emb.inv_freq':
            loaded[key] = value
            continue
        if key not in mapping:
            raise ValueError(f'Incomplete Qwen3-VL-4B visual encoder: missing visual.{key}')
        array = source.dense(mapping[key])
        if key == 'patch_embed.proj.weight':
            array = array.transpose(0,2,3,4,1)  # Torch OIthw -> MLX OthwI
        if array.shape != value.shape:
            raise ValueError(f'Qwen3-VL-4B vision tensor shape mismatch: {mapping[key]} {array.shape} != {value.shape}')
        loaded[key] = mx.array(array).astype(mx.bfloat16)
        mx.eval(loaded[key])
    vision.load_weights(list(loaded.items()), strict=True)
    mx.eval(vision.parameters())
    return vision


def grounded_tokens(tokenizer, prompt, grids, mode, system_prompt=''):
    prefix = PREFIX
    if mode == 'identity_edit' and system_prompt.strip():
        prefix = '<|im_start|>system\n'+system_prompt.strip()+'<|im_end|>\n<|im_start|>user\n'
    blocks = ''.join((f'Picture {i+1}: ' if mode == 'ostris' else '')+VISION_BLOCK for i in range(len(grids)))
    # Match upstream tokenizer: a fully formatted input bypasses templating.
    text = prompt if mode == 'identity_edit' and prompt.startswith('<|im_start|>') else blocks+prompt
    full = text if text.startswith('<|im_start|>') else prefix+text+SUFFIX
    raw = tokenizer.encode(full).ids
    ids, spans = [], []
    for token in raw:
        if token == 151655 and len(spans) < len(grids):
            grid = grids[len(spans)]
            count = grid[0]*grid[1]*grid[2]//4
            spans.append((len(ids), count, grid))
            ids.extend([token]*count)
        else:
            ids.append(token)
    # A fully formatted prompt may deliberately omit placeholders. As in Comfy,
    # extra images then remain unused, rather than rewriting the supplied template.
    # Exactly Comfy Krea TE trim: second im_start, user + newline.
    starts = [i for i,t in enumerate(ids) if t == 151644]
    trim = starts[1]+3 if len(starts)>1 and ids[starts[1]+1:starts[1]+3] == [872,198] else 0
    return np.asarray(ids, np.int32), spans, trim


def mrope_positions(length, spans):
    pos = np.tile(np.arange(length,dtype=np.float32),(3,1))
    offset = 0
    for start, count, grid in spans:
        end = start+count
        maxlen = max(grid)//2
        base = start+offset
        pos[:,end:] = np.arange(base+maxlen,base+maxlen+length-end)
        pos[0,start:end] = base
        gh, gw = grid[1]//2, grid[2]//2
        pos[1,start:end] = np.repeat(np.arange(base,base+gh),math.ceil(count/gh))[:count]
        pos[2,start:end] = np.tile(np.arange(base,base+gw),math.ceil(count/gw))[:count]
        offset += maxlen-count
    return pos[:,None,:]


def mrope_embeddings(hidden, positions, head_dim=128, theta=5_000_000.):
    frequency = 1./theta**(mx.arange(0,head_dim,2,dtype=mx.float32)/head_dim)
    angles = positions[...,None]*frequency
    # Qwen3-VL interleaving: T default; H/W take alternating slots <60.
    axes = mx.arange(head_dim//2)
    combined = mx.where((axes%3==1)&(axes<60),angles[1],
                        mx.where((axes%3==2)&(axes<60),angles[2],angles[0]))
    combined = mx.concatenate((combined,combined),axis=-1)
    return mx.cos(combined).astype(hidden.dtype), mx.sin(combined).astype(hidden.dtype)


def encode_grounded(conditioner, prompt, images, mode, system_prompt='', interrupt=lambda: None):
    if not images:
        return conditioner([prompt])
    if getattr(conditioner,'vision',None) is None:
        conditioner.vision = load_vision(conditioner.weights_path)
    visual, deepstacks, grids = [], [], []
    for image in images:
        interrupt()
        patches, grid = image_patches(image)
        embeds, ds = conditioner.vision(mx.array(patches).astype(mx.bfloat16),mx.array([grid]),return_deepstack=True)
        mx.eval(embeds,*ds)
        visual.append(embeds); deepstacks.append(ds); grids.append(grid)
    ids, spans, trim = grounded_tokens(conditioner.tokenizer,prompt,grids,mode,system_prompt)
    hidden = conditioner.model.embed_tokens(mx.array(ids)[None])
    for (start,count,_),embeds in zip(spans,visual):
        if embeds.shape[0] != count:
            raise ValueError('Qwen vision token count does not match image grid')
        hidden[:,start:start+count] = embeds[None].astype(hidden.dtype)
    rope = mrope_embeddings(hidden,mx.array(mrope_positions(len(ids),spans)))
    seq = mx.arange(len(ids))
    attention = (seq[None,:] <= seq[:,None])[None,None]
    captures = {}
    for index, layer in enumerate(conditioner.model.layers, start=1):
        interrupt()
        hidden,_ = layer(hidden,attention,rope,past_key_value=None)
        if index <= 3:
            for (start,count,_), ds in zip(spans,deepstacks):
                hidden[:,start:start+count] = hidden[:,start:start+count]+ds[index-1][None].astype(hidden.dtype)
        if index in KREA2_TEXT_LAYERS:
            captures[index] = hidden[:,trim:]
        mx.eval(hidden)
    context = mx.stack([captures[i] for i in KREA2_TEXT_LAYERS],axis=2).astype(mx.bfloat16)
    mask = mx.ones(context.shape[:2],dtype=mx.bool_)
    mx.eval(context,mask)
    return context,mask
