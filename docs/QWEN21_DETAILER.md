# Qwen Image 2.1 in the Inpaint Detailer

The Detailer routes matched Qwen21 components through reference-guided crop editing.

Connect the existing Universal Loader's model/VAE to the Detailer. Connect two
ordinary SDMLX CLIP Text Encode nodes, using the same Qwen21 CLIP, to positive
and negative. Use Load Image Advanced in original mode and draw the mask in
Comfy's Mask Editor. White selects the region to edit.

The Detailer uses the shared mask-bounds, crop/context and guide-size logic.
It scales the working crop onto Qwen's 32-pixel grid, applies the same spatial
transform to the mask and builds fresh image_1/image_2 conditioning. In the
prompt, image1 refers to the crop and image2 to its mask. Preencoded reference
conditioning is rejected because it describes a different canvas.

Qwen then generates the working crop through its existing sampler. RGB from
that output is resized back and composited through the original crop mask.
The complete source image retains its dimensions; pixels outside the final
composite mask stay unchanged. crop_blend feathers that mask rather than
replacing the whole context crop. Empty masks skip inference.

Qwen realign is enabled by default and experimentally estimates and corrects
global shift and zoom between the generated RGB crop and the crop reference
on CPU before resizing back and compositing. It uses the bundled MIT-licensed
AusBoss registration helper; SAM and additional models are not needed. The
terminal log reports estimated movement, agreement and any missing edge area;
unreliable measurements leave the generated crop as-is and report why. Exposed
edges are filled from the matching source crop. This is an experimental
registration, not a guarantee that redrawn structures match or that a global
transform suits every image. It does not change Qwen model/conditioning/sampler
and does not run for SDXL. Connect `SDMLX Qwen 2.1 Inpaint` between the source
image/mask and the Detailer, including its `qwen_setup` output, to disable
realign or provide up to two optional reference images. The source crop and
mask are image1/image2; connected references follow as image3 and image4 (if
only the second reference socket is connected, it becomes image3). References
are independently downscaled to at most 1024 pixels on the long side before
the conditioner applies its 32-pixel grid. A reference photo guides generation;
it is not a pixel-exact paste.

Each reference has an optional corresponding `reference_mask_1` or
`reference_mask_2` input. White selects the object in that reference image;
this is independent of the target inpaint mask. A painted mask must match its
reference's dimensions. A connected all-black mask means no selection and keeps
the whole reference, including Comfy's 64x64 placeholder mask. The selected bounds
are cropped with 10% margin on each side (clipped at image edges); outside the
selection and transparent pixels are composited over white, preserving soft
edges. This RGB crop is then limited to the existing 1024-pixel long side.
With no reference mask the old reference preparation is unchanged. When using
the Mask Editor, connect the image and mask outputs of the same reference
loader to the matching sockets. An unconnected or empty mask keeps the whole
reference. Empty-mask behavior is installed on M5; its impact on image quality
has not been evaluated.

Starting workflow: crop2, guide_size512 for mask bbox, max_size1024,25 steps,
CFG1,Euler/simple,denoise1. Use soft_mask0/soft_mask_strength1 and Spectrum off.
Preview may be enabled with the Qwen21 preview extension: CPU Latent2RGB
projects normalized denoised x0 using Comfy's Qwen21 factors and sends the
working-crop approximation to the normal progress stream. It loads no decoder
weights and does not alter the final composite. This is a coarse RGB preview,
not a full VAE decode or alpha/transparency view. SDXL differential-mask and
partial-denoise modes remain unsupported in this Qwen route. The crop-size policy
does not automatically downscale an already oversized crop; max_megapixels
still rejects work exceeding its budget before conditioning. Single RGB image
and mask only; this is not an RGBA-layer workflow.

CPU fixtures verify routing, source restoration, crop/resize/mask geometry,
budget checks, empty/soft/edge masks, reference routing, canvas validation and
final compositing. Inference is stubbed in those fixtures. The owner reported a
successful image using the earlier opt-in realign path; the new extra-reference
path has not yet had a real model run or visual acceptance. No GPU or model run
was used to prepare this extension.
