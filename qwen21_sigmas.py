"""Validate externally supplied Comfy SIGMAS for fresh Qwen21 sampling."""
import math


def read_sigmas(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        if value.ndim != 1 or not value.is_floating_point():
            raise ValueError("Qwen21 sigmas must be a one-dimensional floating-point SIGMAS tensor")
        value = value.detach().cpu().tolist()
    if not isinstance(value, (list, tuple)) or any(isinstance(x, bool) for x in value):
        raise ValueError("Qwen21 sigmas must be a one-dimensional sigma curve")
    try:
        result = [float(x) for x in value]
    except (TypeError, ValueError) as exc:
        raise ValueError("Qwen21 sigmas must contain finite scalar values") from exc
    if not 2 <= len(result) <= 101 or not all(math.isfinite(x) for x in result):
        raise ValueError("Qwen21 sigmas need 1-100 intervals with finite values")
    if result[0] != 1. or result[-1] != 0. or not all(0 <= b < a <= 1 for a, b in zip(result, result[1:])):
        raise ValueError("Qwen21 sigmas must start at 1, strictly descend within [0,1], and end at 0")
    return result
