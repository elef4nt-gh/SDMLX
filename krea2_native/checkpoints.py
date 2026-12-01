"""Structural Krea checkpoint mapping; source formats are not model identities."""
from pathlib import Path
import json
import re
import math
import numpy as np

FAMILY = "krea2"
SOURCE_CONTRACTS = ("Krea 2 Turbo", "Krea 2 Raw")
PREFIXES = ("base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.")


def identity(path):
    path = Path(path).expanduser().resolve(strict=True)
    s = path.stat()
    return (str(path), s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino)


def native_key(key):
    while any(key.startswith(p) for p in PREFIXES):
        key = next(key[len(p):] for p in PREFIXES if key.startswith(p))
    for a, b in (("transformer_blocks.", "blocks."), ("text_fusion.", "txtfusion."),
                 ("img_in.", "first."), ("time_embed.linear_1.", "tmlp.0."),
                 ("time_embed.linear_2.", "tmlp.2."), ("time_mod_proj.", "tproj.1."),
                 ("txt_in.linear_1.", "txtmlp.1."), ("txt_in.linear_2.", "txtmlp.3."),
                 ("txt_in.norm.weight", "txtmlp.0.scale"),
                 ("final_layer.linear.", "last.linear."),
                 ("final_layer.norm.weight", "last.norm.scale"),
                 ("final_layer.scale_shift_table", "last.modulation.lin"),
                 (".attn.to_out.0.", ".attn.wo."), (".attn.to_out.", ".attn.wo."),
                 (".attn.to_q.", ".attn.wq."), (".attn.to_k.", ".attn.wk."),
                 (".attn.to_v.", ".attn.wv."), (".attn.to_gate.", ".attn.gate."),
                 (".attn.norm_q.weight", ".attn.qknorm.qnorm.scale"),
                 (".attn.norm_k.weight", ".attn.qknorm.knorm.scale"),
                 (".ff.", ".mlp."), (".norm1.weight", ".prenorm.scale"),
                 (".norm2.weight", ".postnorm.scale"),
                 (".scale_shift_table", ".mod.lin")):
        key = key.replace(a, b)
    return key


def transformer_shapes(config=None):
    # Pure geometry; admission must not allocate a 12.9B random model.
    from .transformer import Krea2Config
    c = config or Krea2Config()
    f, t, hd = c.features, c.txtdim, c.features // c.heads
    s = {"first.weight": (f, c.channels*c.patch**2), "first.bias": (f,),
         "tmlp.0.weight": (f,c.tdim), "tmlp.0.bias": (f,),
         "tmlp.2.weight": (f,f), "tmlp.2.bias": (f,),
         "tproj.1.weight": (6*f,f), "tproj.1.bias": (6*f,),
         "txtfusion.projector.weight": (1,c.txtlayers), "txtmlp.0.scale": (t,),
         "txtmlp.1.weight": (f,t), "txtmlp.1.bias": (f,),
         "txtmlp.3.weight": (f,f), "txtmlp.3.bias": (f,),
         "last.norm.scale": (f,), "last.modulation.lin": (2,f),
         "last.linear.weight": (c.channels*c.patch**2,f),
         "last.linear.bias": (c.channels*c.patch**2,)}
    def block(p, features, heads, kv, modulation=False):
        h = features//heads
        mlp = 128 * ((int(2*features/3)*c.multiplier+127)//128)
        s.update({p+"prenorm.scale": (features,), p+"postnorm.scale": (features,),
                  p+"attn.qknorm.qnorm.scale": (h,), p+"attn.qknorm.knorm.scale": (h,),
                  p+"mlp.gate.weight": (mlp,features), p+"mlp.up.weight": (mlp,features),
                  p+"mlp.down.weight": (features,mlp)})
        for name, out in (("wq",heads*h),("wk",kv*h),("wv",kv*h),
                          ("gate",features),("wo",features)):
            s[p+"attn."+name+".weight"]=(out,features)
        if modulation:s[p+"mod.lin"]=(6*features,)
    for i in range(c.layers):block(f"blocks.{i}.",f,c.heads,c.kvheads,True)
    for kind in ("layerwise_blocks", "refiner_blocks"):
        for i in range(2):block(f"txtfusion.{kind}.{i}.",t,c.txtheads,c.txtkvheads)
    return s


class CheckpointSource:
    """Per-tensor readers; do not conflate Comfy packed formats with MLX affine."""
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve(strict=True)
        self.gguf = self.path.suffix.lower()==".gguf"
        if self.gguf:
            from ..flux_native.gguf_weights import open_reader
            self.reader=open_reader(self.path)
            self.tensors={t.name:t for t in self.reader.tensors}
            self.metadata={}
            for key in ("general.architecture","general.name","general.description"):
                field=self.reader.get_field(key)
                if field:self.metadata[key]=bytes(field.parts[field.data[-1]]).decode()
            arch=self.metadata.get("general.architecture")
            if arch and arch.lower() not in {"krea2","krea_2","krea-2"}:
                raise ValueError(f"GGUF architecture is {arch!r}, not Krea 2")
        else:
            from ..ltx2_conversion.sources import SafeTensorSource
            component=self.path/'transformer' if self.path.is_dir() and (self.path/'transformer').is_dir() else self.path
            self.reader=SafeTensorSource(component)
            self.tensors={t.name:t for t in self.reader.tensors}
            if len(self.tensors)!=len(self.reader.tensors):
                raise ValueError("Duplicate tensor keys across Krea checkpoint shards")
            self.metadata=self.reader.metadata
            root=self.path if self.path.is_dir() and component!=self.path else self.path.parent
            index=root/'model_index.json'
            if index.is_file():
                data=json.loads(index.read_text())
                if 'is_distilled' in data:
                    value=str(data['is_distilled']).lower()
                    old=self.metadata.get('is_distilled')
                    if old is not None and str(old).lower()!=value:
                        raise ValueError('Conflicting checkpoint/pipeline distillation metadata')
                    self.metadata['is_distilled']=value

    def shape(self,key):
        t=self.tensors[key]
        if self.gguf:
            from ..flux_native.gguf_weights import logical_shape
            return logical_shape(self.reader, t)
        return t.shape

    def dtype(self,key):
        t=self.tensors[key]
        return t.tensor_type.name if self.gguf else t.dtype

    def config(self,key):
        if self.gguf or not key.endswith(".weight"):return {}
        from ..ltx2_conversion.safetensors_io import read_json_bytes
        q=self.tensors.get(key[:-7]+".comfy_quant")
        return read_json_bytes(q.payload) if q else {}

    def dense(self,key):
        if self.gguf:
            import gguf
            t=self.tensors[key]
            return np.asarray(gguf.quants.dequantize(t.data,t.tensor_type)).reshape(self.shape(key))
        t=self.tensors[key];config=self.config(key);fmt=config.get("format")
        dtype=self.dtype(key)
        if (fmt in {"int8_tensorwise","float8_e4m3fn","float8_e5m2"} or
                (fmt is None and key.endswith('.weight') and dtype.startswith('F8_'))):
            import mlx.core as mx
            from ..qwen21_native.quantized_linear import SourceQuantizedLinear
            stem=key[:-7]
            scale_key=next((stem+s for s in ('.weight_scale','.scale_weight') if stem+s in self.tensors),None)
            scale=self.reader.read_dense(self.tensors[scale_key]) if scale_key else np.array(1.,dtype=np.float32)
            if not fmt:fmt='float8_e5m2' if dtype=='F8_E5M2' else 'float8_e4m3fn'
            params={**config.get("params",{}),**config}
            plan={"format":fmt,"convrot":params.get("convrot",False),
                  "convrot_groupsize":params.get("convrot_groupsize",256)}
            raw=self.raw(key)
            layer=SourceQuantizedLinear(mx.array(raw),
                                       mx.array(scale).astype(mx.float32),plan)
            return np.array(layer.compute_weight(mx.bfloat16).astype(mx.float32))
        if t.dtype.startswith(("I","U")) and not fmt and key.endswith('.weight'):
            # Integer arrays outside affine triplets need an actual decoder.
            raise ValueError(f"Unannotated integer weight: {key} ({t.dtype})")
        return self.reader.read_dense(t)

    def raw(self,key):
        from ..ltx2_conversion.safetensors_io import read_raw
        return read_raw(self.tensors[key].payload)


def looks_like_checkpoint(path):
    if not path or not Path(path).exists():return False
    if Path(path).is_file() and Path(path).suffix.lower() not in {".safetensors",".gguf"}:return False
    try:
        source=CheckpointSource(path)
        names={native_key(k) for k in source.tensors}
        return {"first.weight","txtfusion.projector.weight","blocks.0.attn.wq.weight"}<=names
    except (OSError, ValueError, ImportError, RuntimeError, KeyError):return False


def variant_from_metadata(metadata, selection="auto"):
    if selection in SOURCE_CONTRACTS:return ("turbo" if selection.endswith("Turbo") else "raw")
    evidence=set()
    for k in ("variant","krea_variant","base_model","base_model_id","base_model_name_or_path"):
        v=str(metadata.get(k,"")).lower()
        if "turbo" in v:evidence.add("turbo")
        elif re.search(r"\braw\b",v):evidence.add("raw")
    distilled=metadata.get("is_distilled")
    if distilled is not None:
        if str(distilled).lower() not in {"true","false","1","0"}:
            raise ValueError("Invalid Krea is_distilled metadata")
        evidence.add("turbo" if str(distilled).lower() in {"true","1"} else "raw")
    if len(evidence)>1:raise ValueError("Contradictory Krea Raw/Turbo metadata; automatic identification needs consistent source metadata")
    # Same default shift as Comfy, without pretending topology proves Turbo.
    return next(iter(evidence)) if evidence else "custom"


def inspect_checkpoint(path, selection="auto", config=None):
    before=identity(path);source=CheckpointSource(path);expected=transformer_shapes(config)
    mapping={};quants={};aux=set();dtypes=set()
    keys=source.tensors
    for raw in keys:
        # Comfy loads diffusion_model only, not this serialized model wrapper
        # buffer. Its selected sampler constructs the schedule at execution.
        if raw=='model_sampling.sigmas' and len(source.shape(raw))==1:
            continue
        key=native_key(raw)
        if key.endswith((".scales",".biases",".weight_scale",".scale_weight",".input_scale",
                         ".scale_input",".weight_scale_2",".comfy_quant")):
            aux.add(raw);continue
        if key.startswith(("vae.","first_stage_model.","text_encoders.")):continue
        if key not in expected:raise ValueError(f"Unknown Krea transformer tensor: {raw}")
        if key in mapping:raise ValueError(f"Duplicate Krea target: {key}")
        shape=source.shape(raw);dtype=source.dtype(raw);dtypes.add(dtype)
        target=expected[key]
        stem=raw.removesuffix(".weight")
        if stem+".scales" in keys:
            if source.gguf or dtype!="U32" or len(target)!=2 or not key.endswith(".weight"):
                raise ValueError(f"Invalid affine MLX target: {raw}")
            scales=source.shape(stem+".scales")
            meta=source.metadata.get("quantization",{})
            meta=json.loads(meta) if isinstance(meta,str) else meta
            if not isinstance(meta,dict):raise ValueError('Invalid MLX quantization metadata')
            module_meta=meta.get(stem,meta.get(key.removesuffix(".weight"),{}))
            inferred_bits=shape[1]*32//target[1]
            inferred_group=target[1]//scales[1] if len(scales)==2 and scales[1] else 0
            bits=int(module_meta.get("bits",inferred_bits))
            group=int(module_meta.get("group_size",inferred_group))
            if bits not in (2,3,4,5,6,8) or group not in (32,64,128):
                raise ValueError(f"Unsupported MLX affine geometry: {raw}, {bits}bit/group{group}")
            if (shape!=(target[0],target[1]*bits//32) or target[1]*bits%32 or
                    target[1]%group or scales!=(target[0],target[1]//group) or
                    stem+".biases" not in keys or source.shape(stem+".biases")!=scales):
                raise ValueError(f"Affine MLX logical shape mismatch: {raw}")
            quants[key]={"bits":bits,"group_size":group,"stem":stem}
        elif shape!=target:
            if key.endswith(".mod.lin") and shape==(6,target[0]//6):pass
            elif source.config(raw).get("format")=="nvfp4" and tuple(source.config(raw).get("orig_shape",()))==target:pass
            else:raise ValueError(f"Krea tensor shape mismatch: {raw}: {shape}, expected {target}")
        if source.gguf and key.endswith(".weight") and shape == target:
            from ..flux_native.gguf_weights import affine_bits
            bits = affine_bits(source.tensors[raw], target)
            if bits:
                quants[key] = {"bits": bits, "group_size": 32}
        if key not in quants and not source.gguf:
            fmt=source.config(raw).get('format')
            if fmt not in (None,'float8_e4m3fn','float8_e5m2','int8_tensorwise','mxfp8','nvfp4'):
                raise ValueError(f'Krea source quantization has no decoder: {fmt} ({raw})')
            if dtype not in {'F16','BF16','F32','F8_E4M3','F8_E4M3FN','F8_E5M2'} and fmt is None:
                raise ValueError(f'Unannotated Krea source precision: {dtype} ({raw})')
            if fmt=='int8_tensorwise':
                params={**source.config(raw).get('params',{}),**source.config(raw)}
                group=params.get('convrot_groupsize',256)
                if dtype!='I8' or stem+'.weight_scale' not in keys:
                    raise ValueError(f'Incomplete INT8 source: {raw}')
                if params.get('convrot',False) and (type(group) is not int or group<4 or
                        group&(group-1) or (group.bit_length()-1)%2 or target[1]%group):
                    raise ValueError(f'Invalid ConvRot geometry: {raw}')
        mapping[key]=raw
    missing=set(expected)-set(mapping)
    if missing:raise ValueError(f"Incomplete Krea checkpoint: {len(missing)} missing tensors: {sorted(missing)[:5]}")
    if identity(path)!=before:raise ValueError("Checkpoint changed during inspection")
    files=sorted({str(t.origin) for t in source.tensors.values()}) if not source.gguf else [before[0]]
    return {"path":before[0],"identity":list(before),"files":[list(identity(p)) for p in files],"variant":variant_from_metadata(source.metadata,selection),
            "mapping":mapping,"affine":quants,"dtypes":sorted(dtypes),"shapes":expected}


def validated_checkpoint_identity(descriptor):
    root = identity(descriptor["path"])
    if root != tuple(descriptor["identity"]):
        raise ValueError("Krea checkpoint was replaced; select it again")
    files = tuple(tuple(record) for record in descriptor.get("files", ()))
    if any(identity(record[0]) != record for record in files):
        raise ValueError("Krea checkpoint shard was replaced; select it again")
    return root, files


def load_transformer(descriptor, config=None, interrupt=lambda:None):
    import mlx.core as mx
    from mlx import nn
    from .transformer import Krea2Transformer
    validated_checkpoint_identity(descriptor)
    source=CheckpointSource(descriptor["path"]);model=Krea2Transformer(config)
    q=descriptor["affine"]
    if q and not source.gguf:
        nn.quantize(model, class_predicate=lambda p,m:
            {"bits":q[p+".weight"]["bits"],"group_size":q[p+".weight"]["group_size"]}
            if p+".weight" in q else False)
    loaded=[]
    for key,raw in descriptor["mapping"].items():
        interrupt()
        if key in q and source.gguf:
            from mlx.utils import tree_unflatten
            from ..flux_native.gguf_weights import GGUFLinear, affine_weight
            packed, scales, biases = affine_weight(source.tensors[raw], descriptor["shapes"][key], mx.float16)
            stem = key.removesuffix(".weight")
            bias = mx.zeros((packed.shape[0],), dtype=mx.bfloat16) if stem + ".bias" in descriptor["mapping"] else None
            module = GGUFLinear((packed, scales, biases), q[key]["bits"], bias=bias)
            model.update_modules(tree_unflatten([(stem, module)]), strict=False)
            loaded.extend(((key, packed), (stem + ".scales", scales), (stem + ".biases", biases)))
        elif key in q:
            stem=q[key]["stem"];target=key.removesuffix(".weight")
            loaded.append((key,mx.array(source.raw(raw))))
            for suffix in (".scales",".biases"):
                dtype={'F16':mx.float16,'BF16':mx.bfloat16,'F32':mx.float32}.get(source.dtype(stem+suffix))
                if dtype is None:raise ValueError(f'Invalid affine scale/bias dtype: {stem+suffix}')
                loaded.append((target+suffix,mx.array(source.reader.read_dense(source.tensors[stem+suffix])).astype(dtype)))
        else:
            value=mx.array(source.dense(raw)).reshape(descriptor["shapes"][key]).astype(mx.bfloat16)
            mx.eval(value)
            if not bool(mx.all(mx.isfinite(value)).item()):raise ValueError(f'Nonfinite Krea source weight: {raw}')
            loaded.append((key,value))
    model.load_weights(loaded,strict=True)
    mx.eval(model.parameters())
    validated_checkpoint_identity(descriptor)
    return model
