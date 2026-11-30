"""MOSS-local arithmetic with explicit Torch operation rounding boundaries.

BF16 Torch SiLU computes the complete activation in float32 and rounds once
at the operator output (Torch 2.10 CPU Activation.cpp and CUDA
ActivationSiluKernel.cu). MLX's composed BF16 SiLU otherwise rounds sigmoid
before multiplication. These helpers never change parameter or output dtypes.

The staged SiTU helper is diagnostic. Each entry corresponds to a separate
operation in the pinned original ``_situ`` expression; its entire expression
must not be evaluated in float32 and rounded just once.
"""
import mlx.core as mx


def silu(x):
    """Compute Torch-style whole SiLU in FP32, then restore input precision."""
    value = x.astype(mx.float32)
    return (value / (1.0 + mx.exp(-value))).astype(x.dtype)


def sigmoid(x):
    """Compute one sigmoid operator in FP32 with one output rounding."""
    value = x.astype(mx.float32)
    return (1.0 / (1.0 + mx.exp(-value))).astype(x.dtype)


def tanh(x):
    """Compute one tanh operator in FP32 with one output rounding."""
    return mx.tanh(x.astype(mx.float32)).astype(x.dtype)


def situ_stages(hidden, gate):
    """Return CPU Torch-style SiTU stages, retaining every activation boundary.

    CPU scalar division performs FP32 division followed by BF16 output. CUDA
    instead uses an FP32 reciprocal multiplication; these diagnostics label the
    CPU contract explicitly rather than silently mixing the two backends.
    """
    gate_div = (gate.astype(mx.float32) / 4.0).astype(gate.dtype)
    gate_tanh = tanh(gate_div)
    gate_scaled = 4.0 * gate_tanh
    gate_sigmoid = sigmoid(gate)
    gate_product = gate_scaled * gate_sigmoid
    hidden_div = (hidden.astype(mx.float32) / 25.0).astype(hidden.dtype)
    hidden_tanh = tanh(hidden_div)
    hidden_scaled = 25.0 * hidden_tanh
    return {
        "gate_div": gate_div,
        "gate_tanh": gate_tanh,
        "gate_scaled": gate_scaled,
        "gate_sigmoid": gate_sigmoid,
        "gate_product": gate_product,
        "hidden_div": hidden_div,
        "hidden_tanh": hidden_tanh,
        "hidden_scaled": hidden_scaled,
        "output": gate_product * hidden_scaled,
    }
