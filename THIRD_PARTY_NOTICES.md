# Third-Party Notices

## MOSS LoKr diagnostic oracle

`tests/fixtures/moss_lokr_native.json` retains the `calculate_weight` methods
from ComfyUI's LoRA/LoKr weight adapters at revision
`e19f5e957964737da3e80fc54cd21f190a9c7ef3`, under GPL-3.0, for independent CPU
tests. Source: [ComfyUI weight adapters](https://github.com/Comfy-Org/ComfyUI/tree/e19f5e957964737da3e80fc54cd21f190a9c7ef3/comfy/weight_adapter).
The production MOSS implementation executes these adapter semantics in MLX;
the fixture is not a production dependency.
`tests/fixtures/moss_ab_native.json` additionally retains `LoRAAdapter.load`
from the same ComfyUI revision/license to check A/B naming and optional alpha.
`tests/fixtures/moss_community_headers.json` retains the generic and MOSS
branches of ComfyUI's `model_lora_keys_unet` under that same GPL-3.0 license
as an independent namespace oracle, alongside structural adapter headers.

## LTX-2.5 isolated MLX runtime source

`_vendor/ltx25_mlx` contains the two LTX MLX packages from
`https://github.com/dgrauet/ltx-2-mlx`, revision
`b2b813df18a58dcd11c7d38df399cb92cdc7f395`, under the MIT license included
in that directory. Model weights are not bundled. This development candidate
has not been published.

SDMLX source code is licensed separately under the GNU General Public License v3.0 or later. This notice file covers third-party model assets, model-derived Speed Patches, and optional companion models that SDMLX can use or download.

SDMLX does not claim ownership of third-party model weights, LoRAs, ControlNet weights, IP-Adapter weights, CLIP Vision weights, InsightFace models, or any derivatives of those assets. Those assets remain governed by their upstream licenses and terms.

This file is a practical attribution and license summary, not legal advice. Always check the upstream repository or model card before redistributing, modifying, or using these assets in a commercial context.

## AusBoss image registration

`_vendor/ausboss_realign/helpers.py` is the unmodified CPU image-registration
helper from [ComfyUI-AusBoss](https://github.com/ausboss/ComfyUI-AusBoss) at
revision `a5358c4f7884385f0c1f009e71b74e9393c19191`, copyright (c) 2026
ausboss, MIT License. The complete license is in `_vendor/ausboss_realign/LICENSE`.

## MOSS live preview coefficients

`resources/moss_preview.json` contains the Flux2 Latent2RGB coefficients and
bias from [ComfyUI](https://github.com/Comfy-Org/ComfyUI/blob/ba9ffa0a2b70250a2945e7cdca5d72febc53df51/comfy/latent_formats.py),
revision `ba9ffa0a2b70250a2945e7cdca5d72febc53df51`, GPL-3.0.
The official MOSS Comfy implementation selects this latent format. The resource
records source provenance; no VAE or learned decoder weights are bundled.

## Native ER-SDE and RES Multistep sampler references

The shared MLX solver follows ComfyUI's `sample_er_sde`, `res_multistep`, sampling helpers
and seeded noise behavior at revision `e19f5e957964737da3e80fc54cd21f190a9c7ef3`
([source](https://github.com/Comfy-Org/ComfyUI/blob/e19f5e957964737da3e80fc54cd21f190a9c7ef3/comfy/k_diffusion/sampling.py)),
under GPL-3.0. `tests/fixtures/moss_er_sde_native.json` and
`tests/fixtures/native_samplers_comfy.json` retain selected verbatim
definitions as an independent CPU-test oracle, with source hashes and license
provenance. The referenced algorithm is
[ER-SDE-Solver](https://github.com/QinpengCui/ER-SDE-Solver),
[arXiv:2309.06169](https://arxiv.org/abs/2309.06169). Comfy's RES implementation
references [arXiv:2308.02157](https://arxiv.org/abs/2308.02157). No model weights are bundled.

The SDXL `dpmpp_2m_sde` sampler follows the same revision's `sample_dpmpp_2m_sde`
(DPM-Solver++(2M) SDE, [arXiv:2211.01095](https://arxiv.org/abs/2211.01095)) and draws its
per-step noise through Comfy's `BrownianTreeNoiseSampler`, which is backed by
[torchsde](https://github.com/google-research/torchsde) (Apache-2.0). Its CPU test imports
these from the Comfy checkout it runs in; they are not part of the pinned fixtures above.

## SDMLX Speed Patches

SDMLX Speed Patches are transformed LoRA/model factors mapped for the SDMLX MLX runtime. They are not relicensed by SDMLX. They remain subject to the upstream licenses of the source LoRAs or models.

| SDMLX patch | Upstream source | Upstream license / terms | Notes |
| --- | --- | --- | --- |
| `dmd2_sdxl_4step_lora_fp16.sdmlxpatch` | `tianweiy/DMD2` | Hugging Face metadata lists `cc-by-nc-4.0`; related DMD2 materials also reference Creative Commons non-commercial/share-alike terms | Treat as non-commercial unless the upstream project grants broader rights. |
| `dmd2-lighting8step_cfg1.5.sdmlxpatch` | DMD2-derived / Lightning-related source material | Same caution as DMD2 plus the relevant Lightning/OpenRAIL terms where applicable | Treat as non-commercial unless the upstream project grants broader rights. |
| `sdxl_lightning_4step_lora.sdmlxpatch` | `ByteDance/SDXL-Lightning` | `openrail++` | OpenRAIL licenses include use-based restrictions. |
| `sdxl_lightning_8step_lora.sdmlxpatch` | `ByteDance/SDXL-Lightning` | `openrail++` | OpenRAIL licenses include use-based restrictions. |
| `lcm-lora-sdxl.sdmlxpatch` | `latent-consistency/lcm-lora-sdxl` | `openrail++` | The related code repository may use a different software license; the model weights are governed by the model-card license. |
| `Hyper-SDXL-8steps-CFG-lora.sdmlxpatch` | `ByteDance/Hyper-SD` | CreativeML Open RAIL++-M / upstream model-card terms | OpenRAIL licenses include use-based restrictions. |
| `Hyper-SDXL-12steps-CFG-lora.sdmlxpatch` | `ByteDance/Hyper-SD` | CreativeML Open RAIL++-M / upstream model-card terms | OpenRAIL licenses include use-based restrictions. |
| `Hyper-Flux.1-Dev-4-step-Lora.sdmlxpatch` | [`Lingyuzhou/Hyper_Flux.1_Dev_4_step_Lora`](https://huggingface.co/Lingyuzhou/Hyper_Flux.1_Dev_4_step_Lora) | No substantive upstream license grant is documented: Hugging Face metadata says `license: 123` and the included `LICENSE` file is empty (checked 2026-08-04) | License status is unresolved. Do not assume redistribution or commercial-use rights; verify the upstream terms or obtain permission. Use is also subject to applicable FLUX.1 Dev terms. |
| `Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.sdmlxpatch` | `lightx2v/Qwen-Image-Edit-2511-Lightning` | Check upstream model card before redistribution or commercial use | SDMLX treats this as a LoRA-backed acceleration patch for Qwen Image Edit 2511. |

## Krea 2 local development runtime

The native MLX Krea runtime is SDMLX's existing independent Lab implementation,
now bundled in `krea2_native`. Its mathematical reference is the Apache-2.0
official implementation [`krea-ai/krea-2`](https://github.com/krea-ai/krea-2),
snapshot `0c3ce334fc0822487756e726feedd18945e6eab5`. The independent Alis MLX
port is comparison evidence; its source is not bundled into this runtime.
`resources/krea2/tokenizer.json` is the Qwen3-VL-4B tokenizer snapshot from
[`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct),
revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`, under Apache-2.0.
Krea diffusion weights and user/community LoRAs are not included or downloaded.
Their Krea2 Community License and individual derivative terms are separate from
SDMLX's code license. This local development integration is not a public release.

## Optional Auto-Downloaded Models

SDMLX can download common companion models into ComfyUI's normal model folders. These downloads are provided for convenience only; users remain responsible for complying with the upstream licenses.

| Asset family | Upstream source | Used for |
| --- | --- | --- |
| Xinsir ControlNet Union ProMax | `xinsir/controlnet-union-sdxl-1.0` | SDXL ControlNet workflows |
| IP-Adapter SDXL ViT-H variants | `h94/IP-Adapter` | Standard IP-Adapter workflows |
| IP-Adapter FaceID / FaceID PlusV2 SDXL | `h94/IP-Adapter-FaceID` | FaceID workflows |
| CLIP-ViT-H-14 image encoder | `h94/IP-Adapter` image encoder files | IP-Adapter and FaceID PlusV2 CLIP Vision encoding |
| InsightFace models | InsightFace model zoo | Face detection and face embeddings for FaceID |
| Qwen Image Edit 2511 8-bit MLX package | `mlx-community/qwen-image-edit-2511-8bit` | Optional Qwen Image Edit package used through SDMLX `.sdmlx` packages; check the upstream terms. |
| Qwen Image Edit 2511 Lightning LoRA | `lightx2v/Qwen-Image-Edit-2511-Lightning` | Optional first-class Qwen acceleration patch; check the upstream model card before use or redistribution. |
| Gemma 3 12B MLX 4-bit | [`mlx-community/gemma-3-12b-it-4bit`](https://huggingface.co/mlx-community/gemma-3-12b-it-4bit) | Public pinned snapshot for LTX-2 text conditioning, subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms). SDMLX downloads it directly and creates a local `.sdmlx` container; SDMLX does not mirror the weights. |

## FLUX.2 Klein Enhanced Edit Reference

SDMLX includes an independent clean-room Enhanced Edit sampler for FLUX.2 Klein multi-reference identity/reference steering. The SDMLX implementation does not bundle source code, assets, or model files from the external reference project below.

| Component | Upstream source | License / terms | Notes |
| --- | --- | --- | --- |
| ComfyUI Flux2Klein Enhancer reference | [capitan01R/ComfyUI-Flux2Klein-Enhancer](https://github.com/capitan01R/ComfyUI-Flux2Klein-Enhancer) | [PolyForm Noncommercial License 1.0.0](https://github.com/capitan01R/ComfyUI-Flux2Klein-Enhancer/blob/main/LICENSE), also see [polyformproject.org](https://polyformproject.org/licenses/noncommercial/1.0.0/) | Behavioral reference only. SDMLX does not vendor or copy this code. Treat the upstream project as non-commercial unless its author grants broader rights. |

## LTX-2.3 Runtime and Checkpoint Conversion

Licon MSR V2 remains a local-only development Lab: its nodes, runtime and
workflows are excluded from release promotion and Registry packages. The
following provenance remains documented for those retained Lab sources.
The optional Licon MSR V2 Lab includes LiconStudio's MIT-licensed image
preprocessor from `liconstudio/ComfyUI-Licon-MSR` commit
`94a52bfec735ff6f802c480f7fe8fdac1d279a7f`; copyright and license are retained
in `licenses/Licon-MSR-LICENSE.txt`. Only registration/category differ.
MSR attention guidance follows/adapts Kijai's GPLv3 `ComfyUI-KJNodes`
`nodes/ltxv_nodes.py` at `01d9fa9c983273532cacdf9532c74a93c7dc86d2`.
Flow ancestral and guide behavior follow GPLv3 ComfyUI at
`64b8457f55cd7fb54ca7a956d9c73b505e903e0c`; the SDMLX distribution includes
GPLv3 in `LICENSE`. PromptRelay at `ca5d4e3edb6abd9c2a4c68a3a6798eec1980f450`
was inspected for behavioral/patch-order reconstruction only; no PromptRelay
source was copied. The author's NAG-after-Relay graph overrides Relay masks.
Licon MSR V2 weights are external, not bundled (model card Apache2.0 at
HF revision `593b0b7d2b912e8ecdb2825a34732cee36e720ba`); base LTX/Gemma model
terms remain separate. Local development is not release or rights approval.

The Portrait FaceID and optional ArcFace bridge follow/adapt the projector,
face-selection and conditioning behavior in Alisson Anjos' [ComfyUI-BFSNodes](https://github.com/alisson-anjos/ComfyUI-BFSNodes)
at commit `7af3fa561862f3fe6f1a04d0ac84240b14108519` (`ltx_identity_overlap.py`,
`ltx_identity_multiangle.py`), under GNU GPL v3 (see this distribution's
`LICENSE`). SDMLX supplies its own MLX projector/conditioning execution and
does not install the BFS pack or redistribute its model assets. The optional
[Best-FaceID projector weights](https://huggingface.co/Alissonerdx/LTX-Best-Face-ID)
and InsightFace recognition/detection weights retain their separate upstream
terms; code-license compatibility is not permission to redistribute weights.

SDMLX can inspect supported local LTX-2.3 community checkpoints and convert
their weights into an MLX-Q8 `.sdmlx` package. SDMLX does not bundle or
redistribute the source checkpoints or LTX model weights. Each source model,
finetune, merge, and LoRA remains subject to its own upstream terms.

| Component | Upstream source | License / terms | Notes |
| --- | --- | --- | --- |
| LTX-2.3 architecture and weights | [Lightricks/LTX-2](https://github.com/Lightricks/LTX-2) | [LTX-2 Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE) | Includes use restrictions and separate commercial terms for qualifying entities. SDMLX does not redistribute LTX weights. |
| MLX LTX runtime | [dgrauet/ltx-2-mlx](https://github.com/dgrauet/ltx-2-mlx) | MIT | SDMLX vendors the runtime-only Python sources from `v0.14.19` / commit `1192051fd380e0501adb5f3c0e9a216e679cb123`; the upstream MIT license and notice are included. No model weights are bundled. |
| MLX RIFE runtime | [xocialize/rife-mlx](https://github.com/xocialize/rife-mlx) | MIT | SDMLX vendors the inference-only Python subset from commit `764b89be56497fb26243d1de75f2957f3889e5d3`; the upstream MIT license and notice are included. |
| RIFE 4.25 weights | [`mlx-community/RIFE-4.25`](https://huggingface.co/mlx-community/RIFE-4.25) | See upstream model card | External FP32 weights pinned to revision `6b650eaa5664aab280119511fe944861491aa15e`; resolved cache-first and not bundled by SDMLX. |
| MLX package and mapping reference | [dgrauet/mlx-forge](https://github.com/dgrauet/mlx-forge) | Apache-2.0 | Behavioral reference for split packages, key normalization, convolution layout and target quantization. No source file is copied into SDMLX. |
| Comfy quantization reference | [Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) | Apache-2.0; referenced PyTorch AO portions use BSD-3-Clause | MXFP8/NVFP4 storage behavior was reconstructed independently in NumPy. SDMLX does not import or vendor Comfy Kitchen. |
| GGUF reader/dequantizer | [ggml-org/llama.cpp/gguf-py](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py) | MIT | Optional local reader for supported GGUF source contracts; validated with `gguf` 0.17.1 and 0.19.0. |
| LTX-2 Gemma text encoder | [`mlx-community/gemma-3-12b-it-4bit`](https://huggingface.co/mlx-community/gemma-3-12b-it-4bit) | [Gemma Terms of Use](https://ai.google.dev/gemma/terms) | Gemma 3 12B MLX 4-bit, pinned by revision and downloaded from upstream on first use. The local container includes the required Gemma NOTICE. |

## Practical Guidance

- The GPL license for SDMLX code does not override model, LoRA, or dataset licenses.
- Do not redistribute SDMLX Speed Patches unless the upstream source license permits redistribution of transformed weights.
- DMD2-derived patches should be treated as non-commercial.
- OpenRAIL and OpenRAIL++-M assets may allow broad use but include use-based restrictions that downstream users must follow.
- Keep attribution to upstream model authors when publishing workflows, derivative patches, or packaged releases.

## Spectrum Acceleration

SDMLX includes an MLX adaptation of Spectrum-style feature forecasting for SDXL sampling. Spectrum is described in the paper [Adaptive Spectral Feature Forecasting for Diffusion Sampling Acceleration](https://arxiv.org/abs/2603.01623) by Jiaqi Han, Juntong Shi, Puheng Li, Haotian Ye, Qiushan Guo and Stefano Ermon.

The implementation in SDMLX is written for MLX and SDXL, but it is inspired by and cross-checked against the official Spectrum project and community ComfyUI implementations. The normal sampler and Hires Fix `fast` mode use public Spectrum scheduling behavior with three final real steps. The `standard` mode uses a cleaner Spectrum-Proper-style short-run path below 35 steps and the more conservative scheduling family from 35 steps upward.

| Component | Upstream source | License | Notes |
| --- | --- | --- | --- |
| Spectrum paper | [arXiv:2603.01623](https://arxiv.org/abs/2603.01623) | Paper license as listed by arXiv | Original Spectrum method and terminology. |
| Official Spectrum code | [hanjq17/Spectrum](https://github.com/hanjq17/Spectrum) | MIT License, copyright (c) 2026 Jiaqi Han | Official implementation and reference for Chebyshev/ridge feature forecasting. |
| ComfyUI Spectrum reference | [judian17/ComfyUI-Spectrum](https://github.com/judian17/ComfyUI-Spectrum) | MIT License; license file preserves Jiaqi Han copyright notice | Reference for ComfyUI-oriented scheduling behavior and broad model integration. |
| ComfyUI SDXL Spectrum reference | [ruwwww/ComfyUI-Spectrum-sdxl](https://github.com/ruwwww/ComfyUI-Spectrum-sdxl) | MIT License, copyright (c) 2026 A. Izzuddin Al Faruq | Reference for SDXL-oriented ComfyUI integration, manual parameters and final real-step guard behavior. |

SDMLX's default `fast` and `standard` policies are practical SDXL/MLX presets, not upstream defaults. They should be treated as SDMLX tuning choices layered on top of the Spectrum idea.

## SeaCache Acceleration

SDMLX includes an MLX adaptation of a SeaCache-style cache path for FLUX.1 sampling. SeaCache is described in the paper [SeaCache: Spectral-Evolution-Aware Cache for Accelerating Diffusion Models](https://arxiv.org/abs/2602.18993) by Jiwoo Chung, Sangeek Hyun, MinKyu Lee, Byeongju Han, Geonho Cha, Dongyoon Wee, Youngjun Hong and Jae-Pil Heo.

The implementation in SDMLX is written for the SDMLX FLUX MLX runtime and uses SDMLX-specific defaults. The core cache idea and terminology come from the public SeaCache work.

| Component | Upstream source | License / terms | Notes |
| --- | --- | --- | --- |
| SeaCache paper | [arXiv:2602.18993](https://arxiv.org/abs/2602.18993) | Paper license as listed by arXiv | Original SeaCache method and terminology. |
| SeaCache code | [jiwoogit/SeaCache](https://github.com/jiwoogit/SeaCache) | Check upstream repository before reuse or redistribution | Practical reference for the FLUX-oriented cache path. |

SDMLX's SeaCache defaults are practical FLUX/MLX tuning choices, not upstream defaults.

## LUA Latent Upscale Adapter

SDMLX includes a FLUX-facing node for LUA-style latent upscaling. LUA is described in the paper [One Small Step in Latent, One Giant Leap for Pixels: Fast Latent Upscale Adapter for Your Diffusion Models](https://arxiv.org/abs/2511.10629) by Aleksandr Razin, Danil Kazantsev and Ilya Makarov.

The bundled adapter code is adapted from the official Apache-2.0 implementation. The default LUA weights are not bundled; they are downloaded on first use from the upstream Hugging Face repository unless the user supplies a local `lua_flux.pth` path.

| Component | Upstream source | License / terms | Notes |
| --- | --- | --- | --- |
| LUA paper | [arXiv:2511.10629](https://arxiv.org/abs/2511.10629) | Paper license as listed by arXiv | Original latent-upscale adapter method. |
| LUA code | [vaskers5/LUA](https://github.com/vaskers5/LUA) | Apache License 2.0 | Source for the small PyTorch LUA adapter module used by the SDMLX FLUX LUA Adapter. |
| LUA FLUX weights | [vaskers5/LUA-FLUX](https://huggingface.co/vaskers5/LUA-FLUX) | Check upstream model card before redistribution or commercial use | Default `lua_flux.pth` weights; supports FLUX/SD3-style 16-channel latents. |

## FLUX Runtime Reference

SDMLX's FLUX sampler uses an SDMLX MLX sampling loop with Euler-style flow updates and sigma/runtime scheduling adapted from `mflux`. SDMLX also includes a small local FLUX VAE implementation adapted from `mflux`, so the full `mflux` package is not required at runtime.

| Component | Upstream source | License | Notes |
| --- | --- | --- | --- |
| mflux | [filipstrand/mflux](https://github.com/filipstrand/mflux) | MIT License, copyright (c) 2026 Filip Strand | Reference for FLUX configuration, sigma scheduling behavior and the local FLUX VAE code adapted into SDMLX. The bundled license text is in `sdmlx_qwen_native/LICENSE.mflux`. |

## Qwen Runtime Reference

SDMLX's Qwen Image Edit 2511 path includes a local MLX runtime adapted from `mflux` 0.18.0 with SDMLX changes for the Qwen 2511 edit path, including reference handling, Qwen Edit Plus prompt/image prefix handling, guidance=1.0 single-pass sampling and the validated `linear` scheduler path.

| Component | Upstream source | License / terms | Notes |
| --- | --- | --- | --- |
| mflux | [filipstrand/mflux](https://github.com/filipstrand/mflux) | MIT License, copyright (c) 2026 Filip Strand | Reference and adapted source base for the local Qwen MLX runtime. The bundled license text is in `sdmlx_qwen_native/LICENSE.mflux`. |
| Qwen Image Edit 2511 | `Qwen/qwen-image-edit-2511` | Check upstream model card before use or redistribution | Base model family for the Qwen Image Edit path. |
| Qwen Image Edit 2511 8-bit MLX package | `mlx-community/qwen-image-edit-2511-8bit` | Check upstream package and base model terms | Default repo id for Qwen `.sdmlx` package manifests. |

### Qwen phr00t-style Conditioning Plus Reference

`SDMLX Qwen Image Edit Conditioning Plus` is an SDMLX implementation of the behavior pattern used by phr00t's fixed Qwen Image Edit Plus text-encode node: multi-image `Picture N` framing, a small Qwen-VL image path, and separately scaled VAE reference latents. SDMLX keeps this behavior inside its own MLX conditioning/runtime path and does not require users to replace ComfyUI files.

| Component | Upstream source | License / terms | Notes |
| --- | --- | --- | --- |
| phr00t fixed Qwen text-encode node | [Phr00t/Qwen-Image-Edit-Rapid-AIO fixed-textencode-node](https://huggingface.co/Phr00t/Qwen-Image-Edit-Rapid-AIO/tree/main/fixed-textencode-node) | Check upstream model card/repository terms before redistribution or commercial use | Behavioral reference for the SDMLX Plus conditioning contract. |
