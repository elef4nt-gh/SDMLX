"""Bounded component caches; original checkpoint and adapter identities included."""
import gc
import json
import mlx.core as mx
from .checkpoints import identity, load_transformer
from .text_encoder import Krea2TextConditioner
from .vae import load_qwen_image_vae
from .lora import apply_adapters

_transformer=None
_transformer_key=None
_wrappers=[]
_text=None
_text_key=None
_vae=None
_vae_key=None


def release_text_encoder():
    global _text,_text_key
    _text=_text_key=None
    gc.collect();mx.clear_cache()


def release_transformer():
    global _transformer,_transformer_key,_wrappers
    from .diagnostics import REFERENCE_KV_CACHE
    REFERENCE_KV_CACHE.clear()
    _transformer=_transformer_key=None;_wrappers=[]
    gc.collect();mx.clear_cache()


def release_vae():
    global _vae,_vae_key
    _vae=_vae_key=None
    gc.collect();mx.clear_cache()


def get_text_encoder(weights_path, tokenizer_path):
    global _text,_text_key
    from .text_encoder import _source_files
    key=tuple(identity(p) for p in _source_files(weights_path)),identity(tokenizer_path)
    if _text is None or key!=_text_key:
        release_text_encoder()
        _text=Krea2TextConditioner(weights_path,tokenizer_path);_text_key=key
    return _text


def get_transformer(descriptor, loras=(), interrupt=lambda:None):
    global _transformer,_transformer_key,_wrappers
    key=(identity(descriptor['path']),json.dumps(list(loras),sort_keys=True))
    if list(key[0])!=descriptor['identity']:
        raise ValueError('Krea checkpoint was replaced; select it again')
    if any(list(identity(p[0]))!=p for p in descriptor.get('files',())):
        raise ValueError('Krea checkpoint shard was replaced; select it again')
    for item in loras:
        if list(identity(item['path']))!=item['identity']:
            raise ValueError('Krea adapter was replaced; select it again')
    if _transformer is None or key!=_transformer_key:
        release_transformer()
        candidate=load_transformer(descriptor,interrupt=interrupt)
        wrappers=apply_adapters(candidate,loras)
        _transformer=candidate;_wrappers=wrappers;_transformer_key=key
    return _transformer,_wrappers


def get_vae(path):
    global _vae,_vae_key
    key=identity(path)
    if _vae is None or key!=_vae_key:
        release_vae();_vae=load_qwen_image_vae(path);_vae_key=key
    return _vae


def clear_components(kinds=None):
    from mlx.utils import tree_flatten
    kinds={'unet','clip','vae'} if kinds is None else set(kinds)
    removed={'unet':0,'clip':0,'vae':0,'other':0};freed=0
    for kind,model,release in (('unet',_transformer,release_transformer),
                               ('clip',_text.model if _text is not None else None,release_text_encoder),
                               ('vae',_vae,release_vae)):
        if kind not in kinds:continue
        if model is not None:
            removed[kind]+=1
            freed+=sum(value.nbytes for _,value in tree_flatten(model.parameters()) if isinstance(value,mx.array))
            if kind=='clip' and getattr(_text,'vision',None) is not None:
                freed+=sum(value.nbytes for _,value in tree_flatten(_text.vision.parameters()) if isinstance(value,mx.array))
        release()
    return removed,freed
