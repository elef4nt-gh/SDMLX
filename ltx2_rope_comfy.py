"""INERT, opt-in diagnostic reference RoPE. Not imported by active samplers.

Actual Comfy tables (Torch CPU/MPS) plus explicit MLX split-rotation rounding.
No trained Torch model, global patches, new node, tensor cache or default change.
See lab_notes/LTX23_COMFY_ROPE_CANDIDATE_2026-10-17.md before integration.
"""
from contextlib import ExitStack, contextmanager
import logging
import os
from types import FunctionType, MethodType

FLAG = 'SDMLX_LTX_COMFY_ROPE'
DEVICE_FLAG = 'SDMLX_LTX_COMFY_ROPE_DEVICE'


def mode():
    selected = os.environ.get(FLAG, 'off').strip().lower()
    if selected not in ('off', 'fp32', 'fp64'):
        raise ValueError(f'{FLAG} must be off, fp32 or fp64')
    return selected


def split_rotate(x, cos, sin):
    """Comfy product -> addcmul rounding, using MLX only for Q/K tensors."""
    import mlx.core as mx
    if x.ndim != 4 or x.shape[-1] % 2:
        raise ValueError('Diagnostic split RoPE requires [B,H,N,even head_dim]')
    c, s = cos.astype(x.dtype), sin.astype(x.dtype)
    half = x.shape[-1] // 2
    a, b = x[..., :half].astype(mx.float32), x[..., half:].astype(mx.float32)
    c, s = c.astype(mx.float32), s.astype(mx.float32)
    # The initial multiply is stored at the activation dtype by Comfy.
    first = (a*c).astype(x.dtype).astype(mx.float32)
    second = (b*c).astype(x.dtype).astype(mx.float32)
    return mx.concatenate(((first-s*b).astype(x.dtype), (second+s*a).astype(x.dtype)), axis=-1)


class ComfyTables:
    """Exact installed Comfy table generator for already-normalized positions.

    Input coordinates and FaceID source phase policy are not changed here.
    Precision is the frequency grid precision, not model/activation precision.
    """
    def __init__(self, precision, device='mps', activation_dtype='bfloat16', audit=None):
        import torch
        from comfy.ldm.lightricks import model as reference
        if precision not in ('fp32','fp64') or device not in ('cpu','mps'):
            raise ValueError('Choose explicit fp32/fp64 and cpu/mps for diagnostic RoPE')
        if device == 'mps' and not torch.backends.mps.is_available():
            raise RuntimeError('Requested Comfy MPS reference is unavailable')
        if activation_dtype not in ('float32','bfloat16'):
            raise ValueError('Diagnostic RoPE supports FP32/BF16 activation fixtures')
        self.precision, self.device, self.activation_dtype = precision, device, activation_dtype
        self.audit = audit
        # Bare shell: no model constructor/parameters, only actual Comfy method.
        self.shell = object.__new__(type('ReferenceMethods', (), {}))
        self.shell.split_positional_embedding = reference.LTXRopeType.SPLIT
        self.shell.freq_grid_generator = (reference.generate_freq_grid_pytorch
            if precision == 'fp32' else reference.generate_freq_grid_np)
        self.prepare = MethodType(reference.LTXBaseModel._precompute_freqs_cis, self.shell)

    def __call__(self, positions, num_heads, head_dim, *, theta, max_pos):
        import mlx.core as mx
        import numpy as np
        import torch
        # Coordinates are already pixel midpoints with temporal units seconds.
        values = np.asarray(positions.astype(mx.float32)).copy()
        coords = torch.from_numpy(values).transpose(1,2).to(self.device)
        tdtype = getattr(torch,self.activation_dtype)
        mdtype = getattr(mx,self.activation_dtype)
        with torch.inference_mode():
            prepared = self.prepare(coords,dim=num_heads*head_dim,out_dtype=tdtype,
                theta=theta,max_pos=max_pos,use_middle_indices_grid=False,
                num_attention_heads=num_heads)
        if len(prepared) == 3:
            c,s,split = prepared
        elif len(prepared) == 2:
            # Current Comfy packs [B,N,H,D/2,2,2]; native expects [B,H,N,D/2].
            matrix,split = prepared
            if matrix.ndim != 6 or tuple(matrix.shape[-2:]) != (2,2):
                raise RuntimeError('Unexpected Comfy packed RoPE matrix layout')
            c = matrix[...,0,0].transpose(1,2)
            s = matrix[...,1,0].transpose(1,2)
        else:
            raise RuntimeError('Unsupported Comfy RoPE reference interface')
        if not split:
            raise RuntimeError('Comfy reference unexpectedly returned interleaved RoPE')
        result = (mx.array(c.float().cpu().numpy().copy()).astype(mdtype),
                  mx.array(s.float().cpu().numpy().copy()).astype(mdtype),'split')
        mx.eval(result[:2])
        if self.audit is not None:
            self.audit.append(dict(precision=self.precision,device=self.device,
                activation_dtype=self.activation_dtype,positions=list(positions.shape),
                heads=num_heads,head_dim=head_dim,max_pos=list(max_pos)))
        return result


def _attention_proxy(original):
    """Share weights, retain native forward code; change one private global."""
    from ltx_core_mlx.model.transformer.attention import Attention
    if type(original) is not Attention:
        raise ValueError('Diagnostic RoPE needs unwrapped native rotary Attention')
    fn = Attention.__call__
    namespace = dict(fn.__globals__,apply_rope_split=split_rotate)
    forward = FunctionType(fn.__code__,namespace,fn.__name__,fn.__defaults__,fn.__closure__)
    forward.__kwdefaults__ = fn.__kwdefaults__
    cls = type('ComfyRoPEDiagnosticAttention',(Attention,),{'__call__':forward})
    proxy = cls.__new__(cls)
    dict.update(proxy,original)
    vars(proxy).update(vars(original))
    return proxy


@contextmanager
def model_rope(model, precision, *, device='mps', activation_dtype='bfloat16', audit=None):
    """Instance-scoped temporary tables/rotation, never globally patched."""
    if precision == 'off':
        yield
        return
    if model.config.rope_type != 'split':
        raise ValueError('Diagnostic Comfy RoPE is scoped to native LTX2.3 SPLIT')
    tables = ComfyTables(precision,device,activation_dtype,audit)
    names = ('attn1','audio_attn1','audio_to_video_attn','video_to_audio_attn')
    replacements = [(block,name,getattr(block,name),_attention_proxy(getattr(block,name)))
        for block in model.transformer_blocks for name in names]
    owned = ('_compute_rope_freqs' in vars(model),vars(model).get('_compute_rope_freqs'))
    def compute(positions,num_heads,head_dim,max_pos_override=None):
        maxima = list(max_pos_override if max_pos_override is not None else
                      model.config.positional_embedding_max_pos[:positions.shape[-1]])
        return tables(positions,num_heads,head_dim,theta=model.config.rope_theta,max_pos=maxima)
    try:
        object.__setattr__(model,'_compute_rope_freqs',compute)
        for block,name,_,proxy in replacements:
            setattr(block,name,proxy)
        yield
    finally:
        for block,name,original,_ in reversed(replacements):
            setattr(block,name,original)
        if owned[0]:
            object.__setattr__(model,'_compute_rope_freqs',owned[1])
        elif '_compute_rope_freqs' in vars(model):
            object.__delattr__(model,'_compute_rope_freqs')


@contextmanager
def pipeline_rope(pipeline, selected=None, *, device=None, audit=None):
    """Hook cached or newly loaded DiT inside ONE existing generation call.

    Candidate runtime copies call this; active runtime files do not import it.
    OFF exits before touching the pipeline or importing MLX/Torch/Comfy.
    All hooks restore before ordinary session retention, including failures.
    """
    selected = mode() if selected is None else selected
    if selected == 'off':
        yield
        return
    device = device or os.environ.get(DEVICE_FLAG,'mps').strip().lower()
    logging.info('[SDMLX Comfy RoPE diagnostic] precision=%s device=%s',selected,device)
    original = pipeline._load_transformer_with_optional_streaming
    owned = ('_load_transformer_with_optional_streaming' in vars(pipeline),
             vars(pipeline).get('_load_transformer_with_optional_streaming'))
    seen = set()
    with ExitStack() as scopes:
        def attach(model):
            if id(model) not in seen:
                scopes.enter_context(model_rope(model,selected,device=device,audit=audit))
                seen.add(id(model))
            return model
        def load(*args,**kwargs):
            return attach(original(*args,**kwargs))
        try:
            object.__setattr__(pipeline,'_load_transformer_with_optional_streaming',load)
            if getattr(pipeline,'dit',None) is not None:
                attach(pipeline.dit)
            yield
        finally:
            if owned[0]:
                object.__setattr__(pipeline,'_load_transformer_with_optional_streaming',owned[1])
            elif '_load_transformer_with_optional_streaming' in vars(pipeline):
                object.__delattr__(pipeline,'_load_transformer_with_optional_streaming')
