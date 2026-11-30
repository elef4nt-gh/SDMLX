"""Reference-only Krea forwards; ordinary T2I forward is deliberately untouched.

Mechanisms: Ostris MIT nodes @7756566; lbouaraba Apache-2.0 nodes @86f886d.
See licenses/krea2-reference-NOTICE.txt and project reference contract.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F
import mlx.core as mx

from .sampling import image_positions, patchify
from .transformer import _apply_rope, timestep_embedding


def fit_area(image, max_pixels, snap=1):
    h, w = image.shape[1:3]
    scale = min(1., math.sqrt(max_pixels / (h*w)))
    nh, nw = (max(snap, round(d*scale/snap)*snap) for d in (h, w))
    if (nh, nw) == (h, w):
        return image
    return F.interpolate(image.movedim(-1, 1).float(), (nh, nw), mode='area').movedim(1, -1)


def fit_pixels(image, height, width, mode='fit'):
    """Training-matched FIT / legacy crop, in pixels, before VAE encoding."""
    x = image.movedim(-1, 1)
    ih, iw = x.shape[-2:]
    scale = min(height/ih, width/iw)
    near = ih*scale >= height*.92 and iw*scale >= width*.92
    if mode != 'fit' or near:
        scale = max(height/ih, width/iw)
        nh, nw = height, width
    else:
        nh = min(max(16, int(ih*scale)//16*16), max(16, height//16*16))
        nw = min(max(16, int(iw*scale)//16*16), max(16, width//16*16))
    ch, cw = min(ih, max(1, round(nh/scale))), min(iw, max(1, round(nw/scale)))
    y, x0 = (ih-ch)//2, (iw-cw)//2
    x = x[..., y:y+ch, x0:x0+cw]
    return F.interpolate(x.float(), (nh, nw), mode='bicubic', antialias=True).movedim(1, -1)[..., :3].clamp(0, 1)


def fit_latent(source, height, width):
    sh, sw = source.shape[-2:]
    if (sh, sw) == (height, width):
        return source
    scale = max(height/sh, width/sw)
    ch, cw = min(sh, round(height/scale)), min(sw, round(width/scale))
    y, x = (sh-ch)//2, (sw-cw)//2
    return F.interpolate(source[..., y:y+ch, x:x+cw].float(),
                         (height, width), mode='bilinear', align_corners=False)


def reference_positions(batch, frame, gh, gw, target_grid=None):
    pos = image_positions(batch, 0, gh, gw)
    offset = [float(frame), 0., 0.]
    if target_grid is not None:
        offset[1:] = [max(0., (target_grid[0]-gh)/2), max(0., (target_grid[1]-gw)/2)]
    return pos + mx.array(offset, dtype=mx.float32)


def pack_references(latents, batch, dtype, *, target_grid=None, cycle=False):
    tokens, positions, grids = [], [], []
    for index, value in enumerate(latents):
        if value.ndim == 5:
            if value.shape[2] != 1:
                raise ValueError('Krea reference images require one frame, not video latents')
            value = value[:, :, 0]
        if value.ndim != 4 or value.shape[1] != 16:
            raise ValueError('Krea reference requires normalized 16-channel image latents')
        if value.shape[0] != batch:
            value = value[mx.arange(batch) % value.shape[0]] if cycle else mx.broadcast_to(value[:1], (batch,)+value.shape[1:])
        value = value.astype(dtype)
        # Ostris calls Comfy's default circular patch padding; Identity Edit
        # explicitly requests replicate padding. Usually invisible on /16 images.
        if value.shape[-2] % 2:
            edge = value[:,:,:1,:] if cycle else value[:,:,-1:,:]
            value = mx.concatenate((value,edge),axis=2)
        if value.shape[-1] % 2:
            edge = value[:,:,:,:1] if cycle else value[:,:,:,-1:]
            value = mx.concatenate((value,edge),axis=3)
        gh, gw = value.shape[-2]//2, value.shape[-1]//2
        tokens.append(patchify(value)); grids.append((gh, gw))
        positions.append(reference_positions(batch, index+1, gh, gw, target_grid))
    return mx.concatenate(tokens, axis=1), mx.concatenate(positions, axis=1), grids


def reference_bias(text_length, grids, target_length, boost=1., boost_a=1., mask=None, dtype=mx.float32):
    """Logit bias, target queries only; last reference optionally region masked."""
    boosts = [float(boost_a)]*(len(grids)-1)+[float(boost)]
    if all(b == 1. for b in boosts):
        return None
    if any(not math.isfinite(b) or b < 0 for b in boosts):
        raise ValueError('Reference attention strengths must be finite and non-negative')
    lengths = [h*w for h,w in grids]
    start = text_length+sum(lengths)
    # Store one target row, broadcast it; avoids a host quadratic allocation.
    row = np.zeros(start+target_length, dtype=np.float32)
    offset = text_length
    for i, (length, b) in enumerate(zip(lengths, boosts)):
        columns = np.ones(length, dtype=bool)
        if i == len(grids)-1 and mask is not None:
            m = torch.as_tensor(mask).detach().cpu().float()
            if m.ndim == 2: m = m[None]
            m = F.interpolate(m[:1, None], grids[i], mode='area')[0,0]
            columns = m.numpy().reshape(-1) > .5
        row[offset:offset+length] = np.where(columns, math.log(max(b, 1e-4)), 0.)
        offset += length
    query = (mx.arange(len(row)) >= start).astype(dtype)
    return query[None,None,:,None] * mx.array(row, dtype=dtype)[None,None,None,:]


def time_vectors(model, timestep, dtype):
    t = model._sequence(model.tmlp, timestep_embedding(timestep, model.config.tdim).astype(dtype))
    return t, model._sequence(model.tproj, t)


def attention_kv(attn, value, rope, cached=None):
    b, length, _ = value.shape
    q = attn.wq(value).reshape(b,length,attn.heads,attn.head_dim).transpose(0,2,1,3)
    k = attn.wk(value).reshape(b,length,attn.kvheads,attn.head_dim).transpose(0,2,1,3)
    v = attn.wv(value).reshape(b,length,attn.kvheads,attn.head_dim).transpose(0,2,1,3)
    q = _apply_rope(attn.qknorm.qnorm(q), *rope)
    k = _apply_rope(attn.qknorm.knorm(k), *rope)
    capture = (k, v)
    if cached is not None:
        k, v = (mx.concatenate((current, saved.astype(current.dtype)), axis=2) for current, saved in zip((k,v),cached))
    out = mx.fast.scaled_dot_product_attention(q,k,v,scale=attn.scale)
    out = out.transpose(0,2,1,3).reshape(b,length,-1)
    return attn.wo(out*mx.sigmoid(attn.gate(value))), capture


def block_kv(block, value, vector, rope, cached=None):
    a,b,c,d,e,f = block.mod(vector)
    attended, capture = attention_kv(block.attn, (1+a)*block.prenorm(value)+b, rope, cached)
    value = value+c*attended
    return value+f*block.mlp((1+d)*block.postnorm(value)+e), capture


def precompute_reference_kv(model, tokens, positions, interrupt=lambda: None):
    value = model.first(tokens)
    _, vector = time_vectors(model, mx.zeros((tokens.shape[0],)), value.dtype)
    rope = model.prepare_rope(positions)
    cache = []
    for block in model.blocks:
        interrupt()
        value, kv = block_kv(block,value,vector,rope)
        mx.eval(value, *kv)
        cache.append(kv)
    return cache


def prepare_reference_rope(model, target_positions, ref_positions, text_length, mode):
    if mode=='ostris_cached':positions=target_positions
    elif mode=='identity_edit':
        positions=mx.concatenate((target_positions[:,:text_length],ref_positions,
                                  target_positions[:,text_length:]),axis=1)
    elif mode=='ostris_joint':positions=mx.concatenate((target_positions,ref_positions),axis=1)
    else:raise ValueError(f'Unknown Krea reference mode: {mode}')
    return model.prepare_rope(positions)


def forward_reference(model, image, fused, timestep, target_positions, refs, ref_positions,
                      *, mode, kv=None, bias=None, interrupt=lambda: None, prepared_rope=None):
    target = model.first(image)
    t, vector = time_vectors(model,timestep,target.dtype)
    txtlen, imglen = fused.shape[1], target.shape[1]
    if mode == 'ostris_cached':
        if kv is None or len(kv) != len(model.blocks):
            raise ValueError('Isolated reference attention requires complete per-block K/V')
        value = mx.concatenate((fused,target),axis=1)
        rope = prepared_rope if prepared_rope is not None else model.prepare_rope(target_positions)
        for block, cached in zip(model.blocks,kv):
            interrupt()
            value,_ = block_kv(block,value,vector,rope,cached)
        start = txtlen
    elif mode in ('identity_edit','ostris_joint'):
        ref = model.first(refs)
        if mode == 'identity_edit':
            value = mx.concatenate((fused,ref,target),axis=1)
            start = txtlen+ref.shape[1]
        else:
            value = mx.concatenate((fused,target,ref),axis=1)
            _, zero = time_vectors(model,mx.zeros_like(timestep),value.dtype)
            vector = mx.concatenate((mx.broadcast_to(vector,(image.shape[0],txtlen+imglen,vector.shape[-1])),
                                     mx.broadcast_to(zero,(image.shape[0],ref.shape[1],zero.shape[-1]))),axis=1)
            start = txtlen
        rope = prepared_rope if prepared_rope is not None else prepare_reference_rope(
            model,target_positions,ref_positions,txtlen,mode)
        for block in model.blocks:
            interrupt()
            value = block(value,vector,*rope,bias)
    else:
        raise ValueError(f'Unknown Krea reference mode: {mode}')
    # Last layer is token-local; only the generated image is needed.
    return model.last(value[:,start:start+imglen],t)


def adapter_state(wrappers):
    """Includes all targets, not just text-fusion schedules."""
    return tuple(float(e['current']) for wrapper in wrappers for e in wrapper._entries)
