# SDMLX

SDMLX is a set of ComfyUI nodes for making images and videos on Apple Silicon. They run the models with Apple’s MLX. In our SDXL tests, sampling took **roughly 45% less time on M5 Max and 25% less time on M1 Max** than in standard ComfyUI. [Benchmarks and test settings](docs/PERFORMANCE.md)

## Getting started

1. Open a terminal in your ComfyUI folder (the one with `custom_nodes`) and clone SDMLX. Install the requirements with the same Python you use to run ComfyUI. If your environment is in `.venv`, run the following commands.

   ```sh
   git clone https://github.com/elef4nt-gh/SDMLX.git custom_nodes/sdmlx
   .venv/bin/python -m pip install -r custom_nodes/sdmlx/requirements.txt
   ```

2. Pick a workflow and grab the weights it needs. The setup guide gives you the filenames and shows where each one goes in your ComfyUI model folders. [Model setup](docs/MODEL_SETUP.md)
3. Restart ComfyUI and open **Templates → sdmlx**. Pick your workflow, select the model, type a prompt and hit **Run**. You can also drag a workflow JSON onto the canvas. [Example workflows](example_workflows)

### Already have an SDXL checkpoint?

Pick it in **SDMLX Loader Universal**. The first run saves a reusable `.sdmlx` package in `models/SDMLX/`. Next time you can pick that package directly.

If you’re building the graph yourself, wire the loader’s model and VAE into **SDMLX KSampler**. Connect the loader’s CLIP output to two **SDMLX CLIP Text Encode** nodes, one for each prompt. Feed those into the sampler’s positive and negative inputs, add an **Empty Latent Image**, and connect the sampler’s image output to **Save Image**.

## What you can run

- **SDXL** — Generate, inpaint and upscale with SDXL checkpoints like Juggernaut XL. You can use LoRAs, guide a shot with ControlNet Union ProMax, or bring in a reference with IP-Adapter.
- **FLUX.1 and FLUX.2 Klein** — Both can generate images from a prompt. Use FLUX.1 Kontext to edit from a reference. Klein can work with several reference images in the same edit.
- **Qwen Image** — Use 2512 for text-to-image or 2511 for edits. For Image 2.1, try the standard workflow first. There are also templates for the 8-step Turbo patch and both 6-step Pruna variants.
- **Z-Image-Turbo** — Generate an image in 8 steps with the BF16 model. You can also use a trained transformer LoRA. [Z-Image-Turbo setup](docs/Z_IMAGE_TURBO.md)
- **Krea 2 Turbo** — The text-to-image template runs in 8 steps.
- **MOSS Image** — Start with SFT, or use the DMD8 workflow with its matching LoRA for an 8-step run.
- **LTX video** — Pick Dev or Distilled for LTX-2.3. The LTX-2.5 Native Distilled workflow uses its own runtime. [LTX-2.5 setup](docs/LTX25_RUNTIME_SETUP.md)

## Speed and memory

Start with **Memory Assist** on `auto`. With FLUX.2 Klein, it checks how much RAM is available before turning the latent into an image. If memory is tight, it decodes in tiles. Choose `low_memory` to use tiles from the start and free up more memory between runs.

**Speed Patches** let you sample in fewer steps. You can also try **Spectrum** on SDXL or **SeaCache** on FLUX.1 to skip some of the work between steps. These settings can change fine details. Try the same prompt and seed with the switch on and off to see what works for your image. [SDMLX Mini Guide](docs/SDMLX_GUIDE.md)

## Bugs and credits

SDMLX is a spare-time project built with help from Codex. If something breaks, tell us what you expected and what happened. A workflow we can run, the model name, your Mac chip and how much RAM it has will help us reproduce it.

The code is GPL-3.0-or-later. Models and adapters have their own licenses. [Code license](LICENSE) · [Credits and third-party notices](THIRD_PARTY_NOTICES.md)
