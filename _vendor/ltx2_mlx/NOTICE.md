# Vendored LTX-2 MLX Runtime

SDMLX optional Dev SIGMAS input (2026-10-16, local only):
TI2VidOneStagePipeline.generate_one_stage_dev accepts sigmas=None. None uses
the original token-dependent ltx2_schedule. Explicit Suite-validated schedules
are forwarded unchanged to guided_denoise_loop. Existing CFG/STG, initial
state, RNG, precision, conditioning and no-input outputs are unchanged.
See lab_notes/LTX23_SAMPLER_MODES_SIGMAS.md.

SDMLX explicit distilled comfy preset support (2026-10-16, local only):
DistilledPipeline forwards an optional request-local image_preprocessor to
combined_image_conditionings at both stages. None preserves native media_io.
Optional stage2_image_strength copies conditioning descriptors before changing
strength, retaining Full's encoded-pixel reuse without mutating stage1. Both
options are supplied only by the new Suite preset. No upstream/default curve,
noise, frame, codec or reference changes; see LTX23_DISTILLED_COMFY.md.

SDMLX CFG++ precision correction (2026-10-15, local only):
DistilledPipeline accepts stage1_fp32_state/stage2_fp32_state, default false.
Only Suite CFG++ requests opt in to FP32 noise/state; helper legacy scalar
noise now honors its dtype argument (unchanged BF16 default). Euler/default
8+3 and other pipeline callsites retain their defaults. The Suite owns the
request-local BF16 DiT / FP32 X0 boundary and FP32 sigma construction.

SDMLX explicit custom refinement-off extension (2026-10-15, local only):
generate_two_stage(skip_refinement=True) returns the clean stage1 video/audio
without stage2 re-noising, conditioning or denoising. Half geometry still runs
the spatial upscaler to preserve final output dimensions; Full skips it.
This flag is set only for explicit custom stage2_steps=0. Defaults and active
refinement remain unchanged; Full by itself still executes both stages.

SDMLX Full-resolution extension (corrected 2026-10-14):
generate_two_stage(full_resolution=True) runs BOTH stages at target geometry,
bypassing only spatial upscaling. The existing re-noising and refinement run
for video and audio. Full reuses same-size start-image conditioning at stage2.
False preserves the original half/upscale/full path. Shared native noise,
conditioning, X0 and decode are reused. Full->Full is an SDMLX variant, not an
upstream recipe; the former stage1-only Full shortcut is retired.

This directory contains the `ltx-core-mlx` and `ltx-pipelines-mlx` Python
runtime packages from [`dgrauet/ltx-2-mlx`](https://github.com/dgrauet/ltx-2-mlx)
tag `v0.14.19`, commit `1192051fd380e0501adb5f3c0e9a216e679cb123`,
used under the MIT license.

Only the runtime Python sources are included. Model weights, training code,
command-line wrappers, tests, and repository tooling are not bundled.

SDMLX local extension (2026-10-08): DistilledPipeline.generate_two_stage
accepts opt-in complete stage sigma curves, prepared text contexts, per-stage
velocity-model wrappers and denoisers. Defaults execute the original route;
native noise construction, upscaling, conditioning and decode are unchanged.
Used by the Suite's configurable Distilled sampler and explicit FaceID Lab
conditioning, not an upstream feature or globally patched sampler.

SDMLX optional ArcFace conditioning (2026-10-08): PromptEncoder.encode and
GemmaFeaturesExtractorV2/TextEncoderConnector accept extra_tokens=None.
Enabled tokens are width-padded/truncated and inserted after aggregate
projection, before the audio/video connectors. Native left padding is rebuilt
around valid text+ID tokens to reproduce Comfy's minimum1024/128-register
budget. None executes the original code; no connector/RoPE/attention weights,
sampler math or model-global hooks changed. Projector logic lives in the Suite.

SDMLX can reuse materialized Gemma video and audio prompt contexts across LTX-2.3 sampler runs. The Suite supplies a bounded cache to the pipeline. The prompt encoder loads its weights on a cache miss.
