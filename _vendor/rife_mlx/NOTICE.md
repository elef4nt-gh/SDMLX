# Vendored RIFE MLX Runtime

This directory contains the inference-only subset of
[`xocialize/rife-mlx`](https://github.com/xocialize/rife-mlx) at commit
`764b89be56497fb26243d1de75f2957f3889e5d3`, used under the MIT license.

The command-line and video-I/O layers are intentionally excluded. SDMLX uses
only model construction and arbitrary-timestep frame-pair interpolation.
RIFE 4.25 weights remain external and are resolved from the pinned
`mlx-community/RIFE-4.25` Hugging Face snapshot.
