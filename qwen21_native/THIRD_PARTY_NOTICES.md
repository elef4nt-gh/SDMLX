# Qwen 2.1 lab provenance

Native transformer, single-frame VAE, Qwen3-VL vision/language and weight mappings
derive from MFLUX by Filip Strand and contributors, MIT license retained in
`native/LICENSE.mflux`, commit `9ca480fd87fce5623e90878766c751d9140c4aa8`.
Only the required model modules are copied; MFLUX is not globally installed.
Imports are isolated. Local corrections preserve pre-final-norm text features,
RGBA output, content-dependent masks, staged memory and cancellation boundaries.
The vision extension also corrects merger GELU, learned-position interpolation
precision and rotary casts against Transformers. Image preprocessing, slot
ordering, canvas behavior and joint-sequence construction mirror the pinned
Comfy reference. Distribution/license compatibility of the assembled lab must
be reviewed separately before release; this is isolated local research code.

Reference contract: official Qwen Image 2.1, Diffusers (Apache-2.0) and ComfyUI
(GPL-3.0), exact pins in `../lab_notes/QWEN21_REFERENCE_CONTRACT.md`.
Original downloaded weights and processor retain the separate Qwen Research
License in the source model directory. No commercial/redistribution permission
is inferred from the code license.
