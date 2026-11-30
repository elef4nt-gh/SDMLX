"""Optional CPU registration of a Qwen crop before the Detailer composite."""
import torch


def align_generated_crop(generated, source):
    """Align one RGB crop to the matching reference; return crop and diagnostic.

    Measurement and warp reproduce AusBoss Realign to Source (zoom + shift,
    max 20%, source fill). Low-confidence fits keep the generated pixels and
    report why; no compensating offset is guessed. Neither image is modified.
    """
    from ._vendor.ausboss_realign.helpers import crop_if_shift, describe, measure, overshoot, warp_to_source

    if (generated.ndim != 4 or source.ndim != 4 or generated.shape[0] != 1
            or source.shape[0] != 1 or generated.shape[-1] != 3 or source.shape[-1] != 3
            or generated.shape != source.shape):
        raise ValueError("Qwen21 realign expects one generated RGB crop and its matching source crop.")
    edit = generated[0].detach().float().cpu()
    reference = source[0].detach().float().cpu()
    if not bool(torch.isfinite(edit).all()) or not bool(torch.isfinite(reference).all()):
        raise ValueError("Qwen21 realign requires finite image pixels.")
    height, width = reference.shape[:2]
    result = measure(reference, edit, mode="zoom + shift", max_zoom=0.2)
    if not result.reliable:
        return generated, describe(result, 0.0, False)
    aligned = crop_if_shift(edit, result.matrix, width, height)
    cropped = aligned is not None
    if cropped:
        empty = torch.zeros((height, width), dtype=torch.float32)
    else:
        aligned, empty = warp_to_source(edit, result.matrix, width, height, "source", reference)
    missing = float(empty.mean())
    short = overshoot(result.matrix, width, height) if bool(empty.any()) else None
    report = describe(result, missing, True, cropped, short, False)
    return aligned[None].to(device=generated.device, dtype=generated.dtype), report
