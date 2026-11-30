"""Geometric, masked-text MOSS adapters on the packed target-image grid."""
from contextvars import ContextVar
import math

import mlx.core as mx
from mlx import nn
import numpy as np

from .contract import header, identity
from .lora import _adapter_layout, target


def region_spec(elements, number, feather, skirt):
    if not isinstance(elements, list) or not 1 <= number <= len(elements):
        raise ValueError(f'MOSS regional LoRA needs box {number} in Create Bounding Boxes')
    element = elements[number - 1]
    bbox = element.get('bbox') if isinstance(element, dict) else None
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f'Box {number} needs four normalized bbox coordinates')
    y0, x0, y1, x1 = map(float, bbox)
    if not (0 <= y0 < y1 <= 1000 and 0 <= x0 < x1 <= 1000):
        raise ValueError(f'Box {number} needs positive area inside the canvas')
    if not (0 <= feather <= .3 and 0 <= skirt <= .25):
        raise ValueError('Invalid MOSS regional feather or skirt')
    return dict(number=number, bbox=[y0, x0, y1, x1], feather=feather, skirt=skirt)


def image_masks(entries, grid):
    height, width = grid
    regions = {}
    for entry in entries:
        region = entry['region']
        number = region['number']
        if region != regions.setdefault(number, region):
            raise ValueError(f'Use the same geometry and edge settings for all adapters on box {number}')

    def profile(lo, hi, size, edge):
        centers = np.arange(size, dtype=np.float32) + .5
        if edge:
            values = np.clip(np.minimum(centers-lo, hi-centers) / edge + .5, 0., 1.)
        else:
            values = ((centers >= lo) & (centers < hi)).astype(np.float32)
        values[min(size-1, int((lo+hi)/2))] = 1.
        return values

    available = np.ones(grid, dtype=np.float32)
    masks = {}
    for number, region in sorted(regions.items()):
        coords = np.array(region['bbox']) / 1000 * [height, width, height, width]
        grow = min(grid) * region['skirt']
        y0, x0 = np.maximum(0., coords[:2] - grow)
        y1, x1 = np.minimum(grid, coords[2:] + grow)
        edge = region['feather'] * min(y1-y0, x1-x0)
        raw = profile(y0, y1, height, edge)[:, None] * profile(x0, x1, width, edge)
        masks[number] = mx.array((available * raw).reshape(1, -1, 1))
        available *= 1 - raw
    return masks


class RegionalLinear(nn.Module):
    def __init__(self, base, active):
        super().__init__()
        self.base = base
        self.active = active
        self.adapters = []

    @property
    def weight(self):
        return self.base.weight

    def __call__(self, x):
        base = self.base(x)
        if not self.active.get():
            return base
        count = self.adapters[0]['mask'].shape[1]
        pixels = x[:, :count]
        updated = base[:, :count]
        for entry in self.adapters:
            if entry['kind'] == 'lora':
                delta = (pixels @ entry['down'].T) @ entry['up'].T
            else:
                # Apply the two Kronecker factors on separate input axes.
                w1, w2 = entry['w1'], entry['w2']
                split = pixels.reshape(*pixels.shape[:2], w1.shape[1], w2.shape[1])
                delta = (w1 @ (split @ w2.T)).flatten(start_axis=2)
                offset = entry['offset']
                delta = delta[..., offset:offset + base.shape[-1]]
            updated = updated + (delta * entry['scale'] * entry['mask']).astype(base.dtype)
        return (updated if count == base.shape[1] else
                mx.concatenate((updated, base[:, count:]), axis=1))


class RegionalTransformer:
    def __init__(self, model, active):
        self.model = model
        self.active = active

    def __call__(self, *args, **kwargs):
        token = self.active.set(True)
        try:
            return self.model(*args, **kwargs)
        finally:
            self.active.reset(token)

    def reference_keys_values(self, *args):
        return self.model.reference_keys_values(*args)


def attach_regional(model, entries, grid):
    masks = image_masks(entries, grid)
    active = ContextVar('moss_regional_target', default=False)
    pending, files = {}, {}
    for entry in entries:
        path = entry['path']
        if identity(path) != tuple(entry['identity']):
            raise ValueError('MOSS regional LoRA changed; reload its loader')
        if path not in files:
            layouts = _adapter_layout(header(path), model.config)
            state = mx.load(path)
            if not all(bool(mx.all(mx.isfinite(value))) for value in state.values()):
                raise ValueError('Nonfinite MOSS regional adapter tensor')
            files[path] = layouts, state
        layouts, state = files[path]
        matched = False
        strength = float(entry['strength_model'])
        if not math.isfinite(strength):
            raise ValueError('Nonfinite MOSS regional adapter strength')
        for name, layout in layouts.items():
            if not (name.startswith('diffusion_model.layers.') or
                    name == 'diffusion_model.final_linear_video'):
                continue
            matched = True
            parts = {key: state[value] for key, value in layout['parts'].items()}
            scale = strength
            if layout['rank'] and 'alpha' in parts:
                scale *= parts['alpha'].item() / layout['rank']
            for destination, start, end in layout['destinations']:
                parent, child = target(model, destination.removeprefix('diffusion_model.'))
                base = parent[child]
                dtype = base.weight.dtype
                if destination not in pending:
                    pending[destination] = parent, child, RegionalLinear(base, active)
                item = dict(kind=layout['kind'], scale=scale,
                            mask=masks[entry['region']['number']].astype(dtype))
                if layout['kind'] == 'lora':
                    item.update(down=parts['lora_down.weight'].astype(dtype),
                                up=parts['lora_up.weight'][start:end].astype(dtype))
                else:
                    def factor(key):
                        if key in parts:
                            return parts[key].astype(dtype)
                        return parts[key+'_a'].astype(dtype) @ parts[key+'_b'].astype(dtype)
                    w1, w2 = factor('lokr_w1'), factor('lokr_w2')
                    rows = w2.shape[0]
                    item.update(w1=w1[start//rows:(end+rows-1)//rows], w2=w2, offset=start%rows)
                pending[destination][2].adapters.append(item)
        if not matched:
            raise ValueError(f'{path}: adapter has no spatial MOSS projections')
    for entry in entries:
        if identity(entry['path']) != tuple(entry['identity']):
            raise ValueError('MOSS regional LoRA changed during loading')
    for parent, child, layer in pending.values():
        parent[child] = layer
    return RegionalTransformer(model, active)
