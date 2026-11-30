"""Request-local start-image preparation for the explicit distilled comfy preset.

Reuse the actual Comfy CPU image operations. Never alter FaceID/MSR references,
the default native media loader, or a shared/global VAE preprocessing hook.
"""


class ComfyImagePreparation:
    def __init__(self, image, width, height):
        import torch
        from comfy_extras.nodes_post_processing import scale_dimensions, scale_longer_dimension
        from comfy_extras.nodes_lt import preprocess

        if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] not in (3, 4):
            raise ValueError("distilled comfy needs one RGB/RGBA start image.")
        pixels = image.detach().to(device="cpu", dtype=torch.float32)[..., :3]
        pixels = scale_dimensions(pixels, width, height, "lanczos", "center")
        pixels = scale_longer_dimension(pixels, 1536, "area")
        self.pixels = preprocess(pixels[0], crf=18).unsqueeze(0)

    def __call__(self, image_input, enc_h, enc_w):
        import mlx.core as mx
        from comfy.utils import common_upscale

        # LTXVImgToVideoInplace resizes the prepared RGB image at EACH stage.
        # The path/CRF in image_input must not recompress or quantize it again.
        pixels = common_upscale(self.pixels.movedim(-1, 1), enc_w, enc_h, "bilinear", "center")
        # Normalize before the BF16 boundary, as in Comfy VAE.process_input
        # and native media_io; do not round [0,1] pixels before subtraction.
        return mx.array((pixels * 2 - 1).contiguous().numpy()).astype(mx.bfloat16)
