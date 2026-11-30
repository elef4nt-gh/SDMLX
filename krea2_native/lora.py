"""Immutable adapter plans and reversible, exact low-rank MLX branches."""
import math
import re
import json
import mlx.core as mx
from mlx import nn

from .checkpoints import identity, native_key, transformer_shapes, CheckpointSource


def module_aliases(shapes):
    aliases={}
    for key, shape in shapes.items():
        if not key.endswith(".weight") or len(shape)!=2:continue
        target=key[:-7]
        aliases[target]=target
        aliases[target.replace(".","_")]=target
    # Enumerate exact Diffusers aliases instead of ambiguous underscore splitting.
    reverse=(("blocks.","transformer_blocks."),("txtfusion.","text_fusion."),
             ("first","img_in"),("tmlp.0","time_embed.linear_1"),
             ("tmlp.2","time_embed.linear_2"),("tproj.1","time_mod_proj"),
             ("txtmlp.1","txt_in.linear_1"),("txtmlp.3","txt_in.linear_2"),
             ("last.linear","final_layer.linear"),(".attn.wq",".attn.to_q"),
             (".attn.wk",".attn.to_k"),(".attn.wv",".attn.to_v"),
             (".attn.wo",".attn.to_out.0"),(".attn.gate",".attn.to_gate"),
             (".mlp.",".ff."))
    for target in list(aliases.values()):
        name=target
        for a,b in reverse:name=name.replace(a,b)
        for alias in (name,name.replace(".attn.to_out.0",".attn.to_out")):
            aliases[alias]=target;aliases[alias.replace(".","_")]=target
    return aliases


def lokr_geometry(source, pair, target, expected):
    """Comfy calculate_weight's linear LoKr geometry and alpha-rank precedence."""
    shapes=[];rank=None
    for stem in ('lokr_w1','lokr_w2'):
        direct=stem in pair;left=stem+'_a' in pair;right=stem+'_b' in pair
        if direct and (left or right) or not direct and not (left and right):
            raise ValueError(f'Incomplete or ambiguous Krea LoKr factors: {target}/{stem}')
        if direct:
            shape=source.shape(pair[stem])
            if len(shape)!=2 or min(shape)<=0:
                raise ValueError(f'Krea LoKr requires linear matrix factors: {target}/{stem}')
        else:
            a,b=source.shape(pair[stem+'_a']),source.shape(pair[stem+'_b'])
            if len(a)!=2 or len(b)!=2 or min(*a,*b)<=0 or a[1]!=b[0]:
                raise ValueError(f'Krea LoKr factor shape mismatch: {target}/{stem}')
            shape=(a[0],b[1]);rank=b[0]
        shapes.append(shape)
    actual=tuple(a*b for a,b in zip(*shapes))
    if actual!=tuple(expected):
        raise ValueError(f'Krea LoKr shape mismatch: {target}, {actual} != {expected}')
    return rank


def inspect_adapter(path, shapes=None):
    shapes=shapes or transformer_shapes();source=CheckpointSource(path)
    aliases=module_aliases(shapes);pairs={};alphas={}
    for key in source.tensors:
        match=re.match(r"^(.*)\.(lora_A|lora_B|lora_down|lora_up)(?:\.[^.]+)?\.weight$",key)
        if match:raw,part=match.groups();part="a" if part in ("lora_A","lora_down") else "b"
        elif key.endswith(".alpha"):raw=key[:-6];part="alpha"
        elif re.match(r'^.*\.lokr_w[12](?:_[ab])?$',key):raw,part=key.rsplit('.',1)
        else:raise ValueError(f"Unsupported Krea adapter tensor: {key}; expected linear LoRA or LoKr factors (Tucker/DoRA are not supported)")
        raw=native_key(raw+'.weight').removesuffix('.weight')
        for prefix in ("lora_unet_","lora_transformer_"):
            raw=raw.removeprefix(prefix)
        target=aliases.get(raw)
        if target is None:raise ValueError(f"Adapter target does not belong to Krea transformer: {key}")
        if part=="alpha":
            if target in alphas:raise ValueError(f"Duplicate alpha for {target}")
            alphas[target]=key;continue
        entry=pairs.setdefault(target,{})
        if part in entry:raise ValueError(f"Duplicate adapter target: {target}/{part}")
        entry[part]=key
    if not pairs:raise ValueError("No Krea transformer adapter pairs found")
    kinds={};ranks={}
    for target,pair in pairs.items():
        if any(k.startswith('lokr_') for k in pair):
            if any(not k.startswith('lokr_') for k in pair):
                raise ValueError(f'Mixed LoRA/LoKr factors on one adapter target: {target}')
            kinds[target]='lokr'
            ranks[target]=lokr_geometry(source,pair,target,shapes[target+'.weight'])
            continue
        kinds[target]='lora'
        if set(pair)!={"a","b"}:raise ValueError(f"Unpaired Krea adapter: {target}")
        a,b=source.shape(pair['a']),source.shape(pair['b']);out,inp=shapes[target+'.weight']
        if len(a)!=2 or len(b)!=2 or a[0]<=0 or a[1]!=inp or b!=(out,a[0]):
            raise ValueError(f"Krea adapter shape mismatch: {target}, A{a}, B{b}, base{(out,inp)}")
    if set(alphas)-set(pairs):raise ValueError("Adapter alpha without a matching pair")
    for target,key in alphas.items():
        if math.prod(source.shape(key))!=1:raise ValueError(f'Krea adapter alpha must be scalar: {target}')
    return {"path":str(source.path),"identity":list(identity(source.path)),
            "pairs":pairs,"alphas":alphas,"metadata":source.metadata,
            "kinds":kinds,"ranks":ranks}


def resolve(root,path):
    parts=path.split('.');parent=root
    for p in parts[:-1]:parent=parent[int(p)] if p.isdigit() else getattr(parent,p)
    leaf=parts[-1]
    return parent,leaf,parent[int(leaf)] if leaf.isdigit() else getattr(parent,leaf)


class AdapterLinear(nn.Module):
    def __init__(self, base):
        super().__init__();self.base=base;self.a=[];self.b=[];self._entries=[]

    def __call__(self,x):
        y=self.base(x)
        for a,b,entry in zip(self.a,self.b,self._entries):
            strength=entry['current']*entry['alpha_ratio']
            if strength:
                if entry.get('kind')=='lokr':
                    # x @ kron(w1,w2).T without a full [out,in] delta matrix.
                    grouped=x.reshape(*x.shape[:-1],a.shape[1],b.shape[1])
                    part=grouped@b.astype(x.dtype).T
                    delta=(part.swapaxes(-1,-2)@a.astype(x.dtype).T).swapaxes(-1,-2)
                    delta=delta.reshape(*x.shape[:-1],a.shape[0]*b.shape[0])
                else:delta=(x@a.T)@b.T
                y=y+(strength*delta).astype(y.dtype)
        return y


def apply_adapters(model, entries):
    """All files/pairs/shapes validated before mutating even one module."""
    prepared=[]
    for entry in entries:
        plan=inspect_adapter(entry['path'],transformer_shapes(model.config))
        if entry.get('identity') and entry['identity']!=plan['identity']:
            raise ValueError("Krea LoRA file was replaced; select it again")
        source=CheckpointSource(plan['path']);metadata=plan['metadata']
        for target,pair in plan['pairs'].items():
            parent,leaf,base=resolve(model,target)
            if not isinstance(base,(nn.Linear,nn.QuantizedLinear,AdapterLinear)):
                raise ValueError(f"LoRA target is not a Linear: {target}")
            kind=plan['kinds'][target]
            if kind=='lokr':
                factors=[]
                for stem in ('lokr_w1','lokr_w2'):
                    if stem in pair:value=mx.array(source.dense(pair[stem])).astype(mx.float32)
                    else:
                        left=mx.array(source.dense(pair[stem+'_a'])).astype(mx.float32)
                        right=mx.array(source.dense(pair[stem+'_b'])).astype(mx.float32)
                        value=left@right
                    factors.append(value)
                a,b=factors;rank=plan['ranks'][target]
                alpha=float(source.dense(plan['alphas'][target]).item()) if target in plan['alphas'] else None
                if alpha is not None and not math.isfinite(alpha):raise ValueError('Krea LoKr alpha must be finite')
                ratio=alpha/rank if alpha is not None and rank is not None else 1.
            else:
                a=mx.array(source.dense(pair['a'])).astype(mx.bfloat16)
                b=mx.array(source.dense(pair['b'])).astype(mx.bfloat16)
                rank=a.shape[0]
                if target in plan['alphas']:
                    alpha=float(source.dense(plan['alphas'][target]).item())
                else:
                    alpha=float(metadata.get('lora_alpha',metadata.get('ss_network_alpha',rank)))
                ratio=alpha/rank
            strength=float(entry.get('strength_model',1.))
            if not math.isfinite(ratio) or not math.isfinite(strength):
                raise ValueError("Krea LoRA strength/alpha must be finite")
            mx.eval(a,b)
            if not bool((mx.all(mx.isfinite(a))&mx.all(mx.isfinite(b))).item()):
                raise ValueError("Nonfinite Krea adapter weights")
            prepared.append((parent,leaf,base,a,b,{**entry,'current':strength,
                'alpha_ratio':ratio,'target':target,'kind':kind}))
        if list(identity(plan['path']))!=plan['identity']:
            raise ValueError("Krea adapter changed during loading")
    wrappers={}
    for parent,leaf,base,a,b,entry in prepared:
        token=(id(parent),leaf)
        wrapper=wrappers.get(token)
        if wrapper is None:
            wrapper=base if isinstance(base,AdapterLinear) else AdapterLinear(base)
            wrappers[token]=wrapper
            if leaf.isdigit():parent[int(leaf)]=wrapper
            else:setattr(parent,leaf,wrapper)
        wrapper.a.append(a);wrapper.b.append(b);wrapper._entries.append(entry)
    return list(wrappers.values())


def update_schedules(wrappers, percent, factor):
    text_changed=False
    for wrapper in wrappers:
        for entry in wrapper._entries:
            strength=float(entry.get('strength_model',1.))
            if entry.get('schedule'):
                strength*=factor(entry['schedule'],percent)
            if strength!=entry['current'] and entry['target'].startswith(('txtfusion.','txtmlp.')):
                text_changed=True
            entry['current']=strength
    return text_changed
