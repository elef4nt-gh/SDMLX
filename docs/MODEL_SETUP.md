# Setting up your models

Pick the workflow you want to try, then grab the files for it below. If you haven’t installed SDMLX yet, start with the [README](../README.md#getting-started). If you downloaded the suite as an archive, unpack the `sdmlx` folder into `ComfyUI/custom_nodes/` first. From your ComfyUI folder, run `python -m pip install -r custom_nodes/sdmlx/requirements.txt` with ComfyUI’s Python, then restart ComfyUI.

Open **Templates → sdmlx** for the ten standard workflows and three Qwen speed patch examples. You can also use **Open** to load any of the [workflow JSON files](../example_workflows). Feel free to open a template before downloading the weights to see what it uses.

The paths below start in your configured ComfyUI model folder (`models/` by default). Keep the filenames and subfolders as shown, then refresh the model list in ComfyUI. If you already have a complete `.sdmlx` package for that model, select it in **SDMLX Loader Universal**.

## Using GGUF on a smaller Mac

Drop the diffusion model’s GGUF file into `diffusion_models/` or `checkpoints/`. Subfolders work too. Refresh the list and pick the file in **SDMLX Loader Universal**. Use the same text encoder and VAE you’d normally use for that model.

FLUX.1, FLUX.2 Klein (4B and 9B) and Krea 2 can keep quantized weights packed while sampling. SDMLX uses four bits per weight for `Q4_0`, `Q4_1` and `Q4_K`, and eight for `Q8_0`, `Q5_K` and `IQ4_NL`, plus scales and offsets. A single GGUF can mix block types. Some other supported types expand to 16 bits when loaded. LTX-2.3 has its own package converter.

When choosing a file, leave room for the text encoder and VAE too. Image size and the rest of the workflow also affect how much RAM you’ll need.

## Qwen Image 2.1

The easiest setup uses three files from the same [Comfy-Org download](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/tree/aacf31a6d48e707f352ecba714cee0680da3479b).

| File | Put it in |
| --- | --- |
| `qwen_image_2.1_bf16.safetensors` | `diffusion_models/` |
| `qwen3vl_8b_bf16.safetensors` | `text_encoders/` |
| `qwen_image_2.1_vae_bf16.safetensors` | `vae/` |

The Universal Loader links the text encoder and VAE when it converts the diffusion model. The standard workflow runs without a prompt enhancer. If you already have the full Hugging Face folder layout, follow the note in the template to use it.

Leave **Speed Patch** on **None** for the standard workflow. To try fewer steps, pick **Qwen Turbo r128** (8 steps, a rank-128 patch derived from the official Turbo model), **Pruna v0.2** (6 steps) or **Pruna v0.2 upsampled** (6 steps). All three examples use CFG 1, an empty negative prompt and patch strength 1.

## Z-Image-Turbo

Open **Z_Image_Turbo_Standard** and select `z_image_turbo_bf16.safetensors` in the Universal Loader. It picks up the Qwen3-4B text encoder and FLUX.1 VAE from your ComfyUI model folders. [Model downloads](https://docs.comfy.org/tutorials/image/z-image/z-image-turbo)

| File | Put it in |
| --- | --- |
| `z_image_turbo_bf16.safetensors` | `diffusion_models/` |
| `qwen_3_4b.safetensors` | `text_encoders/` |
| `ae.safetensors` | `vae/` |

To try a trained transformer LoRA, put a Suite LoRA Loader between the model loader and the sampler. [Z-Image-Turbo guide](Z_IMAGE_TURBO.md)

## Krea 2 Turbo

Download all three parts from the same [Krea 2 Turbo revision](https://huggingface.co/krea/Krea-2-Turbo/tree/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7). Copy the whole text encoder and VAE folders so their configs stay with the weights.

| From the download | Where it goes |
| --- | --- |
| `turbo.safetensors` | `diffusion_models/krea2/Krea-2-Turbo/turbo.safetensors` |
| `text_encoder/` | `text_encoders/krea2/Krea-2-Turbo/text_encoder/` |
| `vae/` | `vae/krea2/Krea-2-Turbo/vae/` |

## MOSS SFT and DMD8

Both workflows use the same model, text encoder and small VAE. DMD8 adds a LoRA. Two downloads have generic filenames, so save them under the names in the right column.

| Download | Save as |
| --- | --- |
| [MOSS SFT model](https://huggingface.co/Comfy-Org/MOSS-Image/blob/530a4c94f92c35ef6818b1b035a983fe9dcf5f54/diffusion_models/moss_image_sft_bf16.safetensors) | `diffusion_models/moss_image_sft_bf16.safetensors` |
| [Qwen text encoder](https://huggingface.co/Comfy-Org/MOSS-Image/blob/530a4c94f92c35ef6818b1b035a983fe9dcf5f54/text_encoders/qwen3.5_9b_int8_convrot.safetensors) | `text_encoders/qwen3.5_9b_int8_convrot.safetensors` |
| [Original small VAE · diffusion_pytorch_model.safetensors](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/blob/fc5de0d56fc910cbca6f6625a70f5f582b26deb1/vae/diffusion_pytorch_model.safetensors) | `vae/moss_image_small_vae.safetensors` |
| [DMD8 only · lora.safetensors](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd/blob/f95df83b5e90ae91ea412434b3f9b7f1c8c6314f/lora.safetensors) | `loras/MOSS_Image_SFT_8_steps_dmd_v0.1.safetensors` |

On the first MOSS run, SDMLX downloads the Python dependencies for its runtime. It needs access to the Python package index that first time. The runtime lives under `SDMLX/runtimes/` in your ComfyUI user folder.

## LTX-2.3

1. Copy the full MLX-Q8 bundle into `SDMLX/LTX-2.3/ltx-2.3-mlx-q8.sdmlx/`. Keep the configs, `split_model.json`, codecs, connector, distilled transformer and Spatial Upscaler 1.1 together. This is the model bundle for **Distilled** and **Custom Distilled**. [LTX-2.3 MLX-Q8 bundle](https://huggingface.co/dgrauet/ltx-2.3-mlx-q8/tree/6671a7572a530862d1d60ce393b5d93491e3f76b)
2. Copy the full Gemma 3 encoder, including both weight files, into `text_encoders/gemma-3-12b-it-4bit/`. Select `type=ltx2` in the CLIP Loader. It packages the folder the first time you load it. [Gemma 3 12B MLX 4-bit](https://huggingface.co/mlx-community/gemma-3-12b-it-4bit/tree/86cc6a8dedbc456dd0e4af01a9d09f396f77e558)
3. For **Dev** and **Custom Dev**, also put `ltx-2.3-22b-dev.safetensors` in `diffusion_models/` and select it in the Universal Loader. It reuses the shared parts of the bundle from step 1. Next time you can pick the resulting Dev package directly. [Dev checkpoint](https://huggingface.co/Lightricks/LTX-2.3/blob/main/ltx-2.3-22b-dev.safetensors)

## LTX-2.5 Native Distilled

Download the **Distilled + Conv** files from the linked revision, including the Gemma 4 encoder, tokenizer, connector, codecs and Upscaler 1.0. If Hugging Face asks you to sign in or request access, use your own account. The inventory lists the filenames and sizes you need. [LTX-2.5 MLX-Q8 download](https://huggingface.co/dgrauet/ltx-2.5-mlx-q8/tree/746ca9aacb697d2c739f544d68b584214dedcc75) · [File inventory](../resources/ltx25_manual_inventory.json)

From the installed `custom_nodes/sdmlx/` folder, run these two commands with Python 3.13. Replace the example paths with yours. The first command sets up the runtime. The second reads your download and writes a model package with a manifest. Choose a new destination folder and keep the original download. [Runtime setup](LTX25_RUNTIME_SETUP.md)

```sh
python3.13 install_ltx25_runtime.py
python3.13 tools/package_ltx25_local.py --source /path/to/download --destination /path/to/ComfyUI/models/SDMLX/LTX-2.5/ltx-2.5-distilled-mlx-q8-lab.sdmlx
```

## Starting settings

These are the settings in the templates, so you can get a first render before changing anything.

| Workflow | Settings |
| --- | --- |
| Qwen Image 2.1 | 1024 × 1024, 25 steps, CFG 1, Euler/simple |
| [Qwen Turbo r128](../example_workflows/Qwen_Image_2_1_Turbo_r128_8_Step.json) | 1024 × 1024, 8 steps, CFG 1, Euler/simple with the patch’s sigma curve |
| [Pruna v0.2](../example_workflows/Qwen_Image_2_1_Pruna_v0_2_6_Step.json) | 1024 × 1024, 6 steps, CFG 1, Euler/simple with the patch’s sigma curve |
| [Pruna v0.2 upsampled](../example_workflows/Qwen_Image_2_1_Pruna_v0_2_Upsampled_6_Step.json) | 1024 × 1024, 6 steps, CFG 1, Euler/simple with the patch’s sigma curve |
| [Z-Image-Turbo](../example_workflows/Z_Image_Turbo_Standard.json) | 1024 × 1024, 8 steps, CFG 1, `res_multistep` / `simple`, shift 3 |
| Krea 2 Turbo | 1024 × 1024, 8 steps, CFG 1, Euler/simple |
| MOSS SFT | 1024 × 1024, 25 steps, CFG 2.5, `er_sde` / `simple` |
| MOSS DMD8 | 1024 × 1024, 8 steps, CFG 1, `euler` / `MOSSImageScheduler`, original DMD LoRA at strength 1 |
| LTX-2.3 | 704 × 448, 25 frames, 24 fps. Pick the Dev model for the two Dev templates and the distilled model for the two Distilled templates. |
| LTX-2.5 | 704 × 448, 25 frames, 24 fps, native 8+3 steps with the package’s Gemma 4 encoder |
