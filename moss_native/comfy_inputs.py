"""Small host-Comfy derived inputs; never loads model or adapter weights."""
from types import SimpleNamespace
import numpy as np

EXECUTION_CONTRACT = 'comfy-moss-t2i-v1'


def model_precision(path):
    """Honor native Comfy model dtype policy using header-only meta tensors.

    No checkpoint payload is allocated. The ordinary MPS default is BF16;
    Comfy's fp32-unet/force-fp32 settings select FP32 through the same helper
    as its diffusion loader. Unsupported precision/backend overrides are
    reported rather than silently executing a different contract.
    """
    import torch
    import comfy.model_management as mm
    import comfy.utils
    from comfy.supported_models import MOSSImage
    from comfy.ldm.modules.attention import optimized_attention
    from .contract import header, admit_transformer
    device = mm.get_torch_device()
    if str(device) != 'mps' or optimized_attention.__name__ != 'attention_sub_quad':
        raise ValueError('MOSS native Comfy execution currently requires the normal MPS '
                         'sub-quadratic attention setting; an alternate host backend is active')
    values = header(path)
    admission = admit_transformer(values)
    types = {'F16': torch.float16, 'BF16': torch.bfloat16, 'F32': torch.float32}
    descriptors = {key[len(admission['prefix']):]: torch.empty(
        value['shape'], dtype=types[value['dtype']], device='meta')
        for key, value in values.items()}
    dtype = mm.unet_dtype(device=device,
                         model_params=comfy.utils.calculate_parameters(descriptors),
                         supported_dtypes=MOSSImage.supported_inference_dtypes,
                         weight_dtype=comfy.utils.weight_dtype(descriptors))
    if dtype not in (torch.bfloat16, torch.float32):
        raise ValueError('MOSS supports native BF16 or FP32; the selected Comfy model precision is unsupported')
    return 'fp32' if dtype == torch.float32 else 'bf16'


def sampling_curve(scheduler, steps):
    import torch
    if type(steps) is not int or steps < 1:
        raise ValueError('MOSS needs a positive integer step count')
    if scheduler == 'MOSSImageScheduler':
        # OpenMOSS reference curve on the training grid.
        from .sampling import sigmas
        return sigmas(steps)
    from comfy.model_sampling import ModelSamplingDiscreteFlow
    from comfy.supported_models import MOSSImage
    with torch.device('cpu'):
        config = SimpleNamespace(sampling_settings=MOSSImage.sampling_settings)
        model_sampling = ModelSamplingDiscreteFlow(config)
        if scheduler == 'simple':
            from comfy.samplers import simple_scheduler
            curve = simple_scheduler(model_sampling, steps)
        else:
            from comfy.samplers import calculate_sigmas
            curve = calculate_sigmas(model_sampling, scheduler, steps)
    return curve.detach().cpu().to(torch.float32).numpy()


def prepare_sampler(sampler_name, curve):
    """Prepare native Comfy constants without loading model weights."""
    from comfy.model_sampling import ModelSamplingDiscreteFlow, CONST
    from comfy.supported_models import MOSSImage
    if '.' in __package__:
        from ..native_samplers.host import prepare_plan
    else:
        from native_samplers.host import prepare_plan
    values = np.asarray(curve, dtype=np.float32)
    if (values.ndim != 1 or len(values) < 2 or values[0] > 1 or values[-1] != 0
            or not np.isfinite(values).all() or not np.all(values[:-1] > 0)
            or not np.all(np.diff(values) < 0)):
        raise ValueError('MOSS native multistep sampler needs a strictly descending sigma curve')
    class MOSSFlow(ModelSamplingDiscreteFlow, CONST):
        pass
    import torch
    with torch.device('cpu'):
        model_sampling = MOSSFlow(SimpleNamespace(sampling_settings=MOSSImage.sampling_settings))
    if model_sampling.noise_scale != 1.0:
        raise ValueError('MOSS native multistep sampling requires the native unit noise scale')
    return prepare_plan(sampler_name, values, model_sampling)


def prepare_er_sde(curve):
    """Compatibility ABI for the existing native ER-SDE worker inputs."""
    plan = prepare_sampler('er_sde', curve)
    return plan['sigmas'], plan['coefficients']


def write_er_sde_noise(root, shape, seed, curve, interrupt):
    """Write native device-seeded noise with one dense working draw at a time.

    The normal initial-noise stream is separate. Comfy's own sampler owns the
    device-specific generator and its CPU seed+1 convention; do not substitute
    an MLX RNG or change global Torch generator state.
    """
    from pathlib import Path
    import torch
    import comfy.model_management as mm
    from comfy.k_diffusion.sampling import default_noise_sampler

    if (len(shape) != 4 or any(type(n) is not int or n < 1 for n in shape)
            or type(seed) is not int or not 0 <= seed < 2**64):
        raise ValueError('Invalid MOSS ER-SDE noise shape or seed')
    values = np.asarray(curve, dtype=np.float32)
    if (values.ndim != 1 or len(values) < 2 or values[-1] != 0
            or not np.isfinite(values).all() or not np.all(values[:-1] > 0)
            or not np.all(np.diff(values) < 0)):
        raise ValueError('Invalid MOSS ER-SDE execution curve')
    interrupt()
    count = len(values)-2  # No stochastic draw at the terminal denoised step.
    target = Path(root) / 'er_sde_noise.npy'
    if count == 0:
        np.save(target, np.empty((0, *shape), dtype=np.float32), allow_pickle=False)
        return
    draws = np.lib.format.open_memmap(target, mode='w+', dtype=np.float32,
                                     shape=(count, *shape))
    try:
        with torch.inference_mode():
            prototype = torch.empty(shape, dtype=torch.float32, device=mm.get_torch_device())
            draw_noise = default_noise_sampler(prototype, seed=seed)
            for i in range(count):
                interrupt()
                draw = draw_noise(values[i], values[i+1]).detach().cpu().numpy()
                if not np.isfinite(draw).all():
                    raise ValueError('Native ER-SDE noise is nonfinite')
                draws[i] = draw
                draws.flush()
                del draw
                interrupt()
    finally:
        draws._mmap.close()


def derived_inputs(curve, shape, text_lengths):
    """Use the same device math as native Comfy for time features and RoPE.

    These are small derived constants, not a Torch model execution path. The
    owned MLX worker receives explicit arrays and cannot silently regenerate
    them using the historical HF formula.
    """
    import torch
    import comfy.model_management as mm
    from comfy.ldm.flux.layers import timestep_embedding
    from comfy.ldm.moss_image.model import MOSSImage
    batch, channels, height, width = shape
    if channels != 128 or min(batch, height, width) < 1:
        raise ValueError('Invalid MOSS derived-input canvas')
    if any(type(n) is not int or n < 1 for n in text_lengths.values()):
        raise ValueError('MOSS needs nonempty text context')
    device = mm.get_torch_device()
    with torch.inference_mode():
        times = torch.from_numpy(np.asarray(curve[:-1], dtype=np.float32)).to(device)
        features = timestep_embedding(times, 256).float().cpu().numpy()
        arrays = {'timestep_features': np.repeat(features[:, None, :], batch, axis=1)}
        for label, length in text_lengths.items():
            pe = MOSSImage.rope(SimpleNamespace(rope_axes_dim=[32]*4),
                                height, width, length, device)
            compact = torch.cat((pe[:, :, 0, :, 1, 0], pe[:, :, 0, :, 0, 0]), dim=-1)
            arrays[label+'_rotary_sin_cos'] = compact.float().cpu().numpy()
    temporary_dtype = str(mm.lora_compute_dtype(device)).removeprefix('torch.')
    if temporary_dtype not in ('float16', 'float32', 'bfloat16'):
        raise ValueError('Unsupported native Comfy LoRA computation dtype')
    return arrays, temporary_dtype


def differential_thresholds(curve, first_sigma):
    import torch
    from comfy.model_sampling import ModelSamplingDiscreteFlow
    from comfy.supported_models import MOSSImage
    with torch.device('cpu'):
        model = ModelSamplingDiscreteFlow(SimpleNamespace(sampling_settings=MOSSImage.sampling_settings))
        start = model.timestep(torch.tensor(first_sigma))
        end = model.timestep(model.sigma_min)
        return ((model.timestep(torch.from_numpy(curve[:-1])) - end) / (start - end)).numpy()


def reference_rotary(target_hw, reference_hw, text_length):
    """Register reference token centers on the full output canvas (AnyPaint)."""
    import torch
    import comfy.model_management as mm
    from comfy.ldm.flux.math import rope
    height, width = target_hw
    rows, cols = reference_hw
    with torch.inference_mode():
        device = mm.get_torch_device()
        y, x = torch.meshgrid(torch.arange(rows, device=device), torch.arange(cols, device=device), indexing='ij')
        ids = torch.ones((1, rows*cols, 4), dtype=torch.float32, device=device)
        ids[...,1] = text_length
        ids[...,2] = (y.flatten().float()+.5)*height/rows - .5 - (height-1)/2
        ids[...,3] = (x.flatten().float()+.5)*width/cols - .5 - (width-1)/2
        pe = torch.cat([rope(ids[...,axis], 32, 10000) for axis in range(4)], dim=-3)
        return torch.cat((pe[...,1,0], pe[...,0,0]), dim=-1).float().cpu().numpy()
