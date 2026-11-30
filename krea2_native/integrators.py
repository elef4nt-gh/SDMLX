"""MLX flow integrators matching Comfy k-diffusion, without SDXL normalization."""
import math
import mlx.core as mx


def integrate(velocity,x,sigmas,sampler='euler',noise=None,callback=None,interrupt=lambda:None,
              *,native_plan=None,native_denoised=None):
    if sampler in {'er_sde','res_multistep'}:
        from ..native_samplers.mlx import Stepper
        if native_plan is None or native_plan['sampler_name']!=sampler:
            raise ValueError('Krea native sampler requires its prepared Comfy plan')
        stepper=Stepper(native_plan)
        sigmas=native_plan['sigmas']
        x=x.astype(mx.float32)
        for i,(sigma,following) in enumerate(zip(sigmas[:-1],sigmas[1:])):
            interrupt()
            # Integration stays FP32; the caller retains Krea's BF16 network.
            if native_denoised is not None:
                denoised=native_denoised(x,sigma,i)
            else:
                prediction=velocity(x,sigma,i).astype(mx.float32)
                scaled=prediction*float(sigma)
                mx.eval(scaled)
                denoised=x-scaled
            mx.eval(denoised)
            draw=noise(i) if stepper.needs_noise(i) else None
            x=stepper.step(i,x,denoised,draw)
            mx.eval(x)
            if callback:callback(i+1,len(sigmas)-1)
        return x
    if sampler not in {'euler','euler_ancestral','heun','dpmpp_2m','lcm'}:
        raise ValueError(f'Unknown Krea MLX sampler: {sampler}')
    noise=noise or (lambda i:mx.random.normal(x.shape).astype(x.dtype))
    previous=None;previous_sigma=None
    for i,(sigma,following) in enumerate(zip(sigmas[:-1],sigmas[1:])):
        interrupt()
        if sigma<=0:raise ValueError('Nonpositive intermediate flow sigma')
        v=velocity(x,sigma,i)
        denoised=x-sigma*v
        if sampler=='euler':
            x=x+(following-sigma)*v
        elif sampler=='heun':
            trial=x+(following-sigma)*v
            x=trial if following==0 else x+(following-sigma)*.5*(v+velocity(trial,following,i))
        elif sampler=='dpmpp_2m':
            if following==0:x=denoised
            else:
                corrected=denoised
                if previous is not None:
                    h=math.log(sigma/following);h_last=math.log(previous_sigma/sigma)
                    if h==0 or h_last==0:raise ValueError('DPM++ needs strictly descending sigmas')
                    ratio=h_last/h
                    corrected=(1+1/(2*ratio))*denoised-previous/(2*ratio)
                x=(following/sigma)*x+(1-following/sigma)*corrected
            previous=denoised;previous_sigma=sigma
        elif sampler=='euler_ancestral':
            if following==0:x=denoised
            else:
                down=following**2/sigma
                alpha_next=1-following;alpha_down=1-down
                renoise=math.sqrt(max(0.,following**2-down**2*alpha_next**2/alpha_down**2))
                x=(down/sigma)*x+(1-down/sigma)*denoised
                x=(alpha_next/alpha_down)*x+renoise*noise(i)
        else: # Comfy LCM calls flow noise_scaling, not the SDXL sigma formula.
            x=denoised if following==0 else (1-following)*denoised+following*noise(i)
        mx.eval(x)
        if callback:callback(i+1,len(sigmas)-1)
    return x
