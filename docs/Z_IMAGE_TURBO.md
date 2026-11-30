# Z-Image-Turbo text to image

Select **Z_Image_Turbo_Standard** and choose the BF16 diffusion model in the Universal Loader. Place the following files in the corresponding configured Comfy model directories. Subdirectories are supported.

| Directory | File |
|---|---|
| diffusion_models | z_image_turbo_bf16.safetensors |
| text_encoders | qwen_3_4b.safetensors |
| vae | ae.safetensors |

The loader reads the three split weights in place. Select the individual diffusion model, CLIP (type `z_image`) and VAE loaders for custom component selections. Use the ordinary Suite LoRA Loader between the model loader and sampler for an exported transformer LoRA. The training adapter is unnecessary for inference.

### Reference contract

The Comfy template samples at 1024 × 1024 with eight steps, CFG 1, res_multistep/simple and AuraFlow shift 3 (multiplier 1, 1000-point table independent of resolution). The scheduler generates the sigma curve. The native MLX denoiser returns signed flow velocity and the solver consumes x − sigma × velocity. Noise uses Comfy's seeded CPU generator. Positive conditioning at CFG 1 is evaluated once per step.

The dense Comfy checkpoint stores fused QKV, 30 main blocks, two context and two noise refiners. Raw coordinate pairs rotate along three axes of width 32/48/48 with theta 256. Caption token positions start at one including learned padding to 32. Spatial positions start after the padded caption. Image patch order is (y, x, patch y, patch x, channel); padded image positions are zero. Time input is 1000 × (1 − sigma).

Comfy's Lumina2 CLIP route supplies Qwen3-4B's unnormalized penultimate hidden states, its bundled tokenizer and Z-Image user/assistant template. Each prompt remains associated with its sampler output through the Suite's normal PNG metadata route. The existing FLUX.1 VAE converts between raw 16-channel latents and model latents with scale 0.3611 and shift 0.1159.

Transformer LoRAs use Comfy's mapping for fused and split attention projections. The single and multi loaders accept constant-strength, dense low-rank transformer adapters. Each run applies its own adapter weights; the base file remains reusable. The runtime releases transformer allocations after sampling. Validate the native prediction against Comfy NextDiT using identical weights, context, sigma and spatial input, then exercise the standard graph and a trained adapter with real weights.

[Comfy workflow and downloads](https://docs.comfy.org/tutorials/image/z-image/z-image-turbo) · [Comfy NextDiT](https://github.com/comfyanonymous/ComfyUI/blob/master/comfy/ldm/lumina/model.py)

The standard workflow was exercised with the official BF16 weights and an exported Toolkit LoRA on an M5. For the 1024 × 1024 teapot example at seed 42, the mean absolute RGB difference against the stock Comfy workflow was 1.95 on the 0–255 scale. This measurement covers one prompt and seed.
