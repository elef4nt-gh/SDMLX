"""ComfyUI's three-pass 2D VAE tiling, with MLX decoding and CPU accumulation."""

import mlx.core as mx
import numpy as np


def _starts(length: int, tile: int, overlap: int):
    if length <= tile:
        return (0,)
    return range(0, length - overlap, tile - overlap)


def _feather(length: int, overlap: int) -> np.ndarray:
    weights = np.ones(length, dtype=np.float32)
    if 0 < overlap < length:
        ramp = np.arange(1, overlap + 1, dtype=np.float32) / overlap
        weights[:overlap] *= ramp
        weights[-overlap:] *= ramp[::-1]
    return weights


def decode_tiled(latents: mx.array, decode, overlap: int) -> mx.array:
    # Coordinates are in unpacked FLUX.2 latents. One cell corresponds to 8 pixels.
    scale = 8
    tile = 512 // scale
    # VAEDecodeTiled limits overlap to a quarter of the square tile width.
    overlap = max(0, min(overlap, tile // 4))

    batch, _, height, width = latents.shape
    image = np.zeros((batch, 3, height * scale, width * scale), dtype=np.float32)
    # Match comfy.sd.VAE.decode_tiled_: tall, wide, then square. Normalize each
    # pass independently before averaging; each grid has different coverage.
    for b in range(batch):
        for tile_h, tile_w in ((tile * 2, tile // 2), (tile // 2, tile * 2), (tile, tile)):
            if height <= tile_h and width <= tile_w:
                image[b] += np.asarray(decode(latents[b:b + 1]).astype(mx.float32))[0]
                mx.clear_cache()
                continue
            canvas = np.zeros_like(image[b])
            coverage = np.zeros(image.shape[-2:], dtype=np.float32)
            for y in _starts(height, tile_h, overlap):
                for x in _starts(width, tile_w, overlap):
                    region = latents[b:b + 1, :, y:y + tile_h, x:x + tile_w]
                    pixels = np.asarray(decode(region).astype(mx.float32))[0]
                    h, w = pixels.shape[-2:]
                    rows = slice(y * scale, y * scale + h)
                    cols = slice(x * scale, x * scale + w)
                    weights = _feather(h, overlap * scale)[:, None] * _feather(w, overlap * scale)
                    canvas[:, rows, cols] += pixels * weights
                    coverage[rows, cols] += weights
                    del pixels
                    mx.clear_cache()
            canvas /= coverage
            image[b] += canvas
    image /= 3
    return mx.array(image)
