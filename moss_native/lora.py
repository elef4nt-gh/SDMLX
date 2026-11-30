"""Native Comfy weight adapters plus explicit historical online DMD helpers."""
import math
from pathlib import Path
import mlx.core as mx
from mlx import nn
from .contract import DMD_SHA256, header, sha256, identity, Config, shapes


class LoRALinear(nn.Module):
    def __init__(self, base, down, up, alpha, strength):
        super().__init__()
        self.base = base
        # Match author-linked demo: A/B use base precision on application.
        self.down = down.astype(base.weight.dtype)
        self.up = up.astype(base.weight.dtype)
        self.scale = float(strength) * float(alpha) / down.shape[0]
        self.additional = []

    @property
    def weight(self):
        return self.base.weight

    def __call__(self, x):
        result = self.base(x) + ((x @ self.down.T) @ self.up.T) * self.scale
        for entry in self.additional:
            result = result + ((x @ entry['down'].T) @ entry['up'].T) * entry['scale']
        return result


def target(model, path):
    value = model
    parts = path.split(".")
    for p in parts[:-1]:
        value = value[int(p)] if isinstance(value, list) else value[p] if isinstance(value, dict) else getattr(value, p)
    return value, parts[-1]


def attach(model, state, strength=1., require_complete=True):
    if not math.isfinite(strength):
        raise ValueError("Nonfinite adapter strength")
    expected = {f"diffusion_model.layers.{i}.proj.{n}" for i in range(model.config.num_layers)
                for n in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")}
    modules = {k.removesuffix(".lora_down.weight") for k in state if k.endswith(".lora_down.weight")}
    if require_complete and modules != expected:
        raise ValueError("Incomplete or unsupported MOSS DMD target set")
    consumed, pending = set(), []
    for name in sorted(modules):
        if name not in expected:
            raise ValueError(f"Unsupported MOSS adapter target: {name}")
        keys = [name + s for s in (".lora_down.weight", ".lora_up.weight", ".alpha")]
        if any(k not in state for k in keys):
            raise ValueError(f"Incomplete adapter triplet: {name}")
        down, up, alpha = (state[k] for k in keys)
        parent, child = target(model, name.removeprefix("diffusion_model."))
        base = parent[child] if isinstance(parent, dict) else getattr(parent, child)
        if not isinstance(base, (nn.Linear, LoRALinear)):
            raise ValueError("Adapter target must be a compatible Linear")
        if (down.ndim != 2 or up.ndim != 2 or down.shape[0] == 0 or up.shape[1] != down.shape[0]
                or (up.shape[0], down.shape[1]) != base.weight.shape or alpha.size != 1):
            raise ValueError(f"Adapter geometry mismatch: {name}")
        if not all(bool(mx.all(mx.isfinite(x))) for x in (down, up, alpha)):
            raise ValueError(f"Nonfinite adapter: {name}")
        pending.append((parent, child, base, down, up, float(alpha.item())))
        consumed.update(keys)
    if consumed != state.keys():
        raise ValueError(f"Unknown adapter tensors: {sorted(state.keys()-consumed)}")
    # Validate the ENTIRE file before changing any module.
    for parent, child, base, down, up, alpha in pending:
        if isinstance(base, LoRALinear):
            base.additional.append({'down': down.astype(base.weight.dtype),
                'up': up.astype(base.weight.dtype), 'scale': strength * alpha / down.shape[0]})
            continue
        layer = LoRALinear(base, down, up, alpha, strength)
        if isinstance(parent, dict):
            parent[child] = layer
        else:
            setattr(parent, child, layer)
    return len(pending)


def _adapter_layout(values, config):
    """Validate descriptors before loading weights; retain native source targets."""
    expected = shapes(config, fused=True)
    expected.update(shapes(config))  # Comfy fused QKV and MLX split q/k/v names.
    target_aliases = {}
    for key, shape in expected.items():
        if not key.endswith('.weight') or len(shape) != 2:
            continue
        bare = key.removesuffix('.weight')
        name = 'diffusion_model.' + bare
        for alias in (name, bare, 'lora_unet_' + bare.replace('.', '_')):
            target_aliases[alias] = name
    aliases = {'lora_A.weight': 'lora_down.weight', 'lora_B.weight': 'lora_up.weight'}
    aliases.update({'lora_A.default.weight': 'lora_down.weight', 'lora_B.default.weight': 'lora_up.weight'})
    suffixes = ('lora_A.default.weight', 'lora_B.default.weight', 'lora_down.weight', 'lora_up.weight', 'lora_A.weight', 'lora_B.weight', 'alpha',
                'lokr_w1', 'lokr_w2', 'lokr_w1_a', 'lokr_w1_b',
                'lokr_w2_a', 'lokr_w2_b')
    groups = {}
    for key, value in values.items():
        suffix = next((s for s in suffixes if key.endswith('.' + s)), None)
        raw_name = key[:-len(suffix)-1] if suffix else None
        name = target_aliases.get(raw_name)
        if name is None:
            raise ValueError(f'Unsupported MOSS adapter tensor: {key}; expected linear LoRA or LoKr')
        shape = value['shape']
        if (value['dtype'] not in {'F32', 'BF16', 'F16'}
                or (math.prod(shape) != 1 if suffix == 'alpha'
                    else len(shape) != 2 or min(shape) <= 0)):
            raise ValueError(f'MOSS adapter geometry/precision mismatch: {key}')
        part = aliases.get(suffix, suffix)
        group = groups.setdefault(name, {})
        if part in group:
            raise ValueError(f'Duplicate MOSS adapter factor: {name}/{part}')
        group[part] = key

    layouts = {}
    for name, parts in groups.items():
        factors = set(parts) - {'alpha'}
        if not factors:
            continue
        fused = name.startswith('diffusion_model.layers.') and name.endswith('.qkv')
        shape = expected[name.removeprefix('diffusion_model.') + '.weight']
        rank = None
        if factors == {'lora_down.weight', 'lora_up.weight'}:
            kind = 'lora'
            source_parts = {next(s for s in suffixes if parts[k].endswith('.' + s))
                            for k in factors}
            if source_parts not in ({'lora_down.weight', 'lora_up.weight'},
                                    {'lora_A.weight', 'lora_B.weight'},
                                    {'lora_A.default.weight', 'lora_B.default.weight'}):
                raise ValueError(f'Mixed MOSS LoRA naming conventions: {name}')
            down, up = (values[parts[k]]['shape'] for k in ('lora_down.weight', 'lora_up.weight'))
            if down[0] != up[1] or [up[0], down[1]] != shape:
                raise ValueError(f'MOSS adapter geometry mismatch: {name}')
            rank = down[0]
        elif all(k.startswith('lokr_') for k in factors):
            kind = 'lokr'
            geometry = []
            for stem in ('lokr_w1', 'lokr_w2'):
                direct, left, right = (k in parts for k in (stem, stem+'_a', stem+'_b'))
                if (direct and (left or right)) or (not direct and not (left and right)):
                    raise ValueError(f'Incomplete or ambiguous MOSS LoKr factors: {name}/{stem}')
                if direct:
                    geometry.append(values[parts[stem]]['shape'])
                else:
                    x, y = (values[parts[k]]['shape'] for k in (stem+'_a', stem+'_b'))
                    if x[1] != y[0]:
                        raise ValueError(f'MOSS LoKr factor geometry mismatch: {name}/{stem}')
                    geometry.append([x[0], y[1]])
                    rank = y[0]  # Native Comfy: decomposed w2 takes precedence.
            if [a*b for a, b in zip(*geometry)] != shape:
                raise ValueError(f'MOSS LoKr geometry mismatch: {name}')
        else:
            raise ValueError(f'Incomplete or mixed MOSS adapter factors: {name}')
        destinations = ([(name[:-3]+n, i*config.dim, (i+1)*config.dim)
                         for i, n in enumerate(('q', 'k', 'v'))] if fused else
                        [(name, 0, shape[0])])
        layouts[name] = {'kind': kind, 'parts': parts, 'rank': rank,
                         'shape': shape, 'destinations': destinations}
    if not layouts:
        raise ValueError('No supported MOSS LoRA/LoKr targets')
    for name, parts in groups.items():
        if name in layouts:
            continue
        # Community fused-QKV exports retain the three split alpha sidecars.
        fused_name = name.rsplit('.', 1)[0] + '.qkv'
        if (name.rsplit('.', 1)[1] not in ('q', 'k', 'v')
                or fused_name not in layouts or layouts[fused_name]['kind'] != 'lokr'):
            raise ValueError(f'MOSS adapter alpha without matching factors: {name}')
    # Native patch-dictionary order puts the full fused weight before offsets.
    # Reject an ambiguous within-file fused+split patch rather than change order.
    for name in layouts:
        if name.endswith('.qkv') and any(name[:-3]+n in layouts for n in ('q', 'k', 'v')):
            raise ValueError(f'Ambiguous fused and split MOSS adapter targets: {name}')
    return layouts


def inspect_adapter(path, config=Config()):
    try:
        layouts = _adapter_layout(header(path), config)
    except ValueError as error:
        raise ValueError(f'{Path(path).name}: {error}') from error
    return {'path': identity(path)[0], 'identity': identity(path),
            'targets': len(layouts)}


def apply_adapters(model, entries):
    # All headers/identities are admitted before modifying this fresh model.
    for entry in entries:
        plan = inspect_adapter(entry['path'], model.config)
        if plan['identity'] != entry['identity']:
            raise ValueError('MOSS LoRA changed; reload LoRA Loader')
    for entry in entries:
        attach(model, mx.load(entry['path']), entry['strength_model'], require_complete=False)
        if identity(entry['path']) != entry['identity']:
            raise ValueError('MOSS LoRA changed during loading')


def load_dmd(model, path, strength=1.):
    header(path)
    if sha256(path) != DMD_SHA256:
        raise ValueError("DMD file is not the pinned original lora.safetensors; latest uses another recipe")
    return attach(model, mx.load(str(path)), strength)


def merge_comfy_adapters(model, entries, *, temporary_dtype):
    """Merge LoRA/linear LoKr with the explicitly selected native Comfy policy.

    This is a separate weight-space path. Historical online attach/apply calls
    above remain unchanged. The parent must supply the observed native
    temporary dtype; device heuristics are not reproduced inside MLX.
    Validate every selected adapter before changing this freshly loaded model.
    Cache each unique source file once; build only one temporary projection,
    never a second full model. Final base precision is restored once per
    projection after the complete ordered adapter chain.
    """
    dtypes = {'float16': mx.float16, 'float32': mx.float32, 'bfloat16': mx.bfloat16}
    if not isinstance(temporary_dtype, str) or temporary_dtype not in dtypes:
        raise ValueError('Native MOSS LoRA temporary_dtype must be float16, float32 or bfloat16')
    dtype = dtypes[temporary_dtype]
    plans = []
    for entry in entries:
        strength = float(entry['strength_model'])
        if not math.isfinite(strength):
            raise ValueError('Nonfinite adapter strength')
        plan = inspect_adapter(entry['path'], model.config)
        if plan['identity'] != entry['identity']:
            raise ValueError('MOSS LoRA changed; reload LoRA Loader')
        plans.append((plan, strength))

    unique, projections = {}, {}
    for plan, strength in plans:
        path = plan['path']
        if path not in unique:
            state = mx.load(path)
            descriptors = {key: {'shape': list(value.shape),
                                'dtype': {mx.float32: 'F32', mx.bfloat16: 'BF16',
                                          mx.float16: 'F16'}.get(value.dtype)}
                           for key, value in state.items()}
            layouts = _adapter_layout(descriptors, model.config)
            if len(layouts) != plan['targets']:
                raise ValueError('Adapter tensor set changed after header validation')
            if not all(bool(mx.all(mx.isfinite(value))) for value in state.values()):
                raise ValueError('Nonfinite MOSS adapter tensor')
            validated = []
            for name, layout in layouts.items():
                tensors = {part: state[key] for part, key in layout['parts'].items()}
                alpha = float(tensors['alpha'].item()) if 'alpha' in tensors else None
                rank = layout['rank']
                scale = alpha / rank if alpha is not None and rank is not None else 1.
                for destination, start, end in layout['destinations']:
                    parent, child = target(model, destination.removeprefix('diffusion_model.'))
                    if isinstance(parent, list):
                        base = parent[int(child)]
                    else:
                        base = parent[child] if isinstance(parent, dict) else getattr(parent, child)
                    if not isinstance(base, nn.Linear):
                        raise ValueError('Native MOSS merging requires a fresh Linear, without online LoRA wrappers')
                    if base.weight.dtype not in (mx.bfloat16, mx.float32):
                        raise ValueError('Native MOSS merging requires BF16 or FP32 base weights')
                    if tuple(base.weight.shape) != (end-start, layout['shape'][1]):
                        raise ValueError(f'Adapter geometry mismatch: {destination}')
                    validated.append((destination, base, layout['kind'], tensors, scale, start, end))
            if identity(path) != plan['identity']:
                raise ValueError('MOSS LoRA changed during loading')
            unique[path] = (plan['identity'], validated)
        source_identity, validated = unique[path]
        if source_identity != plan['identity']:
            raise ValueError('Conflicting identities for one MOSS LoRA file')
        for name, base, kind, tensors, scale, start, end in validated:
            record = projections.setdefault(name, {'base': base, 'chain': []})
            if record['base'] is not base:
                raise ValueError('MOSS adapter target changed during validation')
            record['chain'].append((kind, tensors, strength * scale, start, end))

    for path, (source_identity, _) in unique.items():
        if identity(path) != source_identity:
            raise ValueError('MOSS LoRA changed before merging')

    for record in projections.values():
        base = record['base']
        output_dtype = base.weight.dtype
        temporary = base.weight.astype(dtype)
        mx.eval(temporary)
        for kind, tensors, scale, start, end in record['chain']:
            if kind == 'lora':
                product = (tensors['lora_up.weight'][start:end].astype(mx.float32)
                           @ tensors['lora_down.weight'].astype(mx.float32))
            else:
                factors = []
                for stem in ('lokr_w1', 'lokr_w2'):
                    factor = (tensors[stem].astype(mx.float32) if stem in tensors else
                              tensors[stem+'_a'].astype(mx.float32)
                              @ tensors[stem+'_b'].astype(mx.float32))
                    mx.eval(factor)
                    factors.append(factor)
                w1, w2 = factors
                # Slice rows of kron(w1,w2), not rows of either source factor.
                # This bounds the temporary to one MLX projection for fused QKV.
                rows = mx.arange(start, end)
                product = (w1[rows // w2.shape[0], :, None]
                           * w2[rows % w2.shape[0], None, :]).reshape(end-start, -1)
                mx.eval(product)
                del factors, w1, w2, factor, rows
            mx.eval(product)
            delta = product * mx.array(scale, dtype=mx.float32)
            mx.eval(delta)
            del product
            delta = delta.astype(dtype)
            mx.eval(delta)
            temporary = temporary + delta
            mx.eval(temporary)
            del delta
        merged = temporary.astype(output_dtype)
        mx.eval(merged)
        if not bool(mx.all(mx.isfinite(merged))):
            raise FloatingPointError('Nonfinite native MOSS merged weight')
        base.weight = merged
        del temporary, merged

    for path, (source_identity, _) in unique.items():
        if identity(path) != source_identity:
            raise ValueError('MOSS LoRA changed during merging')
    return {'targets': len(projections), 'unique_files': len(unique),
            'entries': len(plans), 'temporary_dtype': temporary_dtype}
