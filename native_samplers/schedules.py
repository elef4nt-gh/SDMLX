"""Host-side schedule dispatch, independent of the selected solver."""
def schedule(model_sampling, name, steps):
    if name == "MOSSImageScheduler":
        # The OpenMOSS reference curve is already in absolute sigmas.
        if "." in __package__:
            from ..moss_native.sampling import sigmas
        else:
            from moss_native.sampling import sigmas
        return sigmas(steps)
    from comfy.samplers import calculate_sigmas
    return calculate_sigmas(model_sampling, name, steps).detach().cpu().numpy()
