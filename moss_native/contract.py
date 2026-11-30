"""Header-only admission and exact MOSS geometry. No inference imports."""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json
import math
import struct

FAMILY = "moss-image"
DMD_SHA256 = "4abb14e39c1a59018907581e609f43616ec6810126144ec2b1d2e6f8969628fe"
HF_REVISION = "fc5de0d56fc910cbca6f6625a70f5f582b26deb1"
ASSETS = Path(__file__).parent / "assets"
# Native MOSS exports and Comfy's standard diffusion-model namespaces.
TRANSFORMER_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "")


@dataclass(frozen=True)
class Config:
    dim: int = 3072
    ffn_dim: int = 8192
    num_heads: int = 24
    num_layers: int = 42
    text_dim: int = 4096
    freq_dim: int = 256
    latent_channels: int = 128
    rope_base: float = 10000.0

    def __post_init__(self):
        values = (self.dim, self.ffn_dim, self.num_heads, self.num_layers,
                  self.text_dim, self.freq_dim, self.latent_channels)
        if any(type(x) is not int or x <= 0 for x in values):
            raise ValueError("MOSS dimensions must be positive integers")
        if self.dim % self.num_heads or (self.dim // self.num_heads) % 8 or self.freq_dim % 2:
            raise ValueError("MOSS head geometry or time embedding is invalid")
        if not math.isfinite(self.rope_base) or self.rope_base <= 0:
            raise ValueError("Invalid MOSS RoPE base")

    def dictionary(self):
        return asdict(self)


def header(path):
    path = Path(path)
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError("Truncated Safetensors header")
        n = struct.unpack("<Q", prefix)[0]
        if not 2 <= n <= 32 * 1024 * 1024:
            raise ValueError("Invalid Safetensors header length")
        def unique(pairs):
            result = {}
            for k, v in pairs:
                if k in result:
                    raise ValueError(f"Duplicate Safetensors key: {k}")
                result[k] = v
            return result
        value = json.loads(f.read(n), object_pairs_hook=unique)
    widths = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8, "U8": 1,
              "I8": 1, "F8_E4M3": 1, "U32": 4}
    end = 0
    tensors = {k: v for k, v in value.items() if k != "__metadata__"}
    for k, v in sorted(tensors.items(), key=lambda kv: kv[1]["data_offsets"]):
        shape, offsets = v["shape"], v["data_offsets"]
        if (v["dtype"] not in widths or any(type(d) is not int or d < 0 for d in shape)
                or offsets[0] != end or offsets[1] - offsets[0] != math.prod(shape) * widths[v["dtype"]]):
            raise ValueError(f"Invalid tensor layout: {k}")
        end = offsets[1]
    if 8 + n + end != path.stat().st_size:
        raise ValueError("Safetensors payload length disagrees with header")
    return tensors


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identity(path):
    p = Path(path).resolve(strict=True)
    s = p.stat()
    return str(p), s.st_size, s.st_mtime_ns, s.st_ctime_ns


def shapes(c=Config(), fused=False):
    d, f, h = c.dim, c.ffn_dim, c.dim // c.num_heads
    out = {}
    def linear(k, i, o, bias=True):
        out[k + ".weight"] = [o, i]
        if bias:
            out[k + ".bias"] = [o]
    linear("video_embedder", c.latent_channels, d)
    linear("text_embedder.proj", c.text_dim, d)
    for i in range(2):
        p = f"text_embedder.blocks.{i}"
        for n, dim in [("norm1", d), ("norm2", d), ("q_norm", h), ("k_norm", h)]:
            out[f"{p}.{n}.weight"] = [dim]
        for n, a, b in [("qkv", d, 3*d), ("proj", d, d), ("ffn_gate", d, f),
                        ("ffn_up", d, f), ("ffn_down", f, d)]:
            linear(p + "." + n, a, b)
    linear("time_embedding.0", c.freq_dim, d)
    linear("time_embedding.2", d, d)
    linear("shared_block_modulation", d, 6*d)
    linear("video_head_modulation", d, 2*d)
    out["final_norm_video.weight"] = [d]
    linear("final_linear_video", d, c.latent_channels, False)
    out["rope.bands"] = [h // 8]
    for i in range(c.num_layers):
        p = f"layers.{i}"
        for n, dim in [("norm1", d), ("norm2", d), ("q_norm", h), ("k_norm", h)]:
            out[f"{p}.{n}.weight"] = [dim]
        projections = [("qkv", d, 3*d)] if fused else [(n, d, d) for n in ("q", "k", "v")]
        for n, a, b in projections + [("o", d, d), ("ffn_up_gate", d, 2*f), ("ffn_down", f, d)]:
            linear(p + ".proj." + n, a, b, False)
    return out


def admit_transformer(tensors, config=Config()):
    prefix = next((p for p in TRANSFORMER_PREFIXES
                   if tensors and all(k.startswith(p) for k in tensors)), "")
    normalized = {k[len(prefix):]: v for k, v in tensors.items()}
    fused = "layers.0.proj.qkv.weight" in normalized
    expected = shapes(config, fused)
    # Native Comfy omits the derived RoPE buffer; both explicit forms are known.
    if "rope.bands" not in normalized:
        expected.pop("rope.bands")
    if normalized.keys() != expected.keys():
        raise ValueError(f"MOSS tensor coverage: missing={sorted(expected.keys()-normalized.keys())}, "
                         f"extra={sorted(normalized.keys()-expected.keys())}")
    for k, s in expected.items():
        entry = normalized[k]
        if entry["shape"] != s:
            raise ValueError(f"Unsupported MOSS tensor: {k} has shape {entry['shape']}, expected {s}")
        if entry["dtype"] not in {"F16", "BF16", "F32"}:
            raise ValueError(f"Unsupported MOSS tensor: {k} has dtype {entry['dtype']}, expected F16, BF16 or F32")
    return {"prefix": prefix, "fused_qkv": fused, "tensors": len(expected)}


def text_shapes():
    expected={'embed_tokens.weight':[248320,4096],'norm.weight':[4096]}
    for i in range(32):
        p=f'layers.{i}.'
        expected.update({p+'input_layernorm.weight':[4096],p+'post_attention_layernorm.weight':[4096],
                         p+'mlp.gate_proj.weight':[12288,4096],p+'mlp.up_proj.weight':[12288,4096],
                         p+'mlp.down_proj.weight':[4096,12288]})
        if (i+1)%4:
            expected.update({p+'linear_attn.'+k:v for k,v in {
                'A_log':[32],'dt_bias':[32],'conv1d.weight':[8192,1,4],
                'in_proj_qkv.weight':[8192,4096],'in_proj_z.weight':[4096,4096],
                'in_proj_a.weight':[32,4096],'in_proj_b.weight':[32,4096],
                'out_proj.weight':[4096,4096],'norm.weight':[128]}.items()})
        else:
            expected.update({p+'self_attn.'+k:v for k,v in {
                'q_proj.weight':[8192,4096],'k_proj.weight':[1024,4096],
                'v_proj.weight':[1024,4096],'o_proj.weight':[4096,4096],
                'q_norm.weight':[256],'k_norm.weight':[256]}.items()})
    return expected


def admit_text(tensors,descriptors):
    consumed=set()
    prefix='model.language_model.'
    for suffix,shape in text_shapes().items():
        key=prefix+suffix
        if key not in tensors:raise ValueError(f'Missing Qwen3.5 weight: {key}')
        consumed.add(key)
        stored=tensors[key]
        desc_key=key.removesuffix('.weight')+'.comfy_quant'
        config=descriptors.get(desc_key)
        if config is None:
            if stored['shape']!=shape or stored['dtype'] not in {'BF16','F32'}:
                raise ValueError(f'Unexpected dense Qwen3.5 weight: {key}')
            continue
        if not key.endswith('.weight') or len(shape)!=2:
            raise ValueError('Only language matrices may use these quant formats')
        if (not isinstance(config,dict) or set(config)-{'format','convrot','convrot_groupsize','group_size'}
                or type(config.get('convrot',False)) is not bool):
            raise ValueError('Unknown text quantization fields')
        consumed.add(desc_key)
        n,k=shape
        fmt=config.get('format')
        if stored['dtype']!='I8':raise ValueError('Comfy quant storage must be signed INT8')
        if fmt=='int8_tensorwise':
            sides={'weight_scale':([n,1],{'F32'})}
            if stored['shape']!=shape:raise ValueError('INT8 matrix shape mismatch')
        elif fmt=='asym_w4a8_int8':
            if config.get('group_size')!=16 or config.get('convrot') is not True or stored['shape']!=[n,k//2]:
                raise ValueError('Unsupported W4A8 matrix geometry')
            sides={'weight_codebook':([16],{'F32'}),'weight_s_rel':([n,k//16],{'F8_E4M3','U8','F32'}),
                   'weight_s_channel':([n],{'F32'})}
            if key.removesuffix('.weight')+'.weight_correction' in tensors:
                sides['weight_correction']=([k//16,n],{'F32'})
        else:raise ValueError('Unsupported Comfy text quant format')
        if config.get('convrot',False):
            group=config.get('convrot_groupsize',256)
            if type(group) is not int or group not in {16,64,256} or k%group:
                raise ValueError('Unsupported text ConvRot group')
        for name,(side_shape,dtypes) in sides.items():
            side_key=key.removesuffix('.weight')+'.'+name
            side=tensors.get(side_key,{})
            if side.get('shape')!=side_shape or side.get('dtype') not in dtypes:
                raise ValueError(f'Invalid quant sidecar: {side_key}')
            consumed.add(side_key)
    actual={k for k in tensors if k.startswith(prefix)}
    if actual!=consumed:raise ValueError(f'Unknown text tensors: {sorted(actual-consumed)}')
    if any(not k.startswith((prefix,'model.visual.','lm_head.','mtp.')) for k in tensors if k!='__metadata__'):
        raise ValueError('Unknown text checkpoint namespace')
    return {'learned_language_tensors':len(text_shapes()),'quantized_language_matrices':sum(k.startswith(prefix) for k in descriptors)}


def component_headers(path,stem='model'):
    p=Path(path).expanduser().resolve(strict=True)
    if p.is_file():files=[p]
    else:
        index=p/(stem+'.safetensors.index.json')
        mapping=json.loads(index.read_text())['weight_map'] if index.exists() else None
        files=[(p/name).resolve(strict=True) for name in sorted(set(mapping.values()) if mapping else {stem+'.safetensors'})]
        if any(not f.is_relative_to(p) for f in files):raise ValueError('Shard escapes component directory')
    tensors,descriptors={},{}
    for file in files:
        values=header(file)
        if tensors.keys()&values.keys():raise ValueError('Duplicate tensor across shards')
        if p.is_dir() and mapping is not None:
            if any(mapping.get(k)!=file.name for k in values):raise ValueError('Shard index mismatch')
        with file.open('rb') as f:
            start=8+struct.unpack('<Q',f.read(8))[0]
            for k,v in values.items():
                if k.endswith('.comfy_quant'):
                    if v['dtype']!='U8':raise ValueError('Quant descriptor must be bytes')
                    a,b=v['data_offsets'];f.seek(start+a)
                    descriptors[k]=json.loads(f.read(b-a))
        tensors.update(values)
    if p.is_dir() and mapping is not None and mapping.keys()!=tensors.keys():raise ValueError('Incomplete shard index')
    return tensors,descriptors


def admit_assets(transformer,text_encoder,tokenizer,vae):
    transformer_report=admit_transformer(header(transformer))
    te,descriptors=component_headers(text_encoder)
    text_report=admit_text(te,descriptors)
    for name in ['tokenizer.json','tokenizer_config.json','chat_template.jinja']:
        official=ASSETS/'tokenizer'/name
        if sha256(Path(tokenizer)/name)!=sha256(official):
            raise ValueError(f'Reference parity requires the pinned MOSS tokenizer: {name}')
    vae_tensors,_=component_headers(vae,'diffusion_pytorch_model')
    expected=json.loads((ASSETS/'vae_header.json').read_text())
    expected.pop('__metadata__',None)
    if vae_tensors.keys()!=expected.keys() or any(vae_tensors[k]['shape']!=v['shape'] or
            vae_tensors[k]['dtype']!=v['dtype'] for k,v in expected.items()):
        raise ValueError('Reference parity requires the exact MOSS small VAE topology')
    source=json.loads((ASSETS/'vae_source.json').read_text())
    file=Path(vae)/'diffusion_pytorch_model.safetensors' if Path(vae).is_dir() else Path(vae)
    if sha256(file)!=source['lfs']['sha256']:raise ValueError('MOSS VAE source hash mismatch')
    return {'transformer':transformer_report,'text_encoder':text_report,'vae_sha256':source['lfs']['sha256']}
