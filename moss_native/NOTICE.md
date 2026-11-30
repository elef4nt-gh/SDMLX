# MOSS Image provenance

The Suite-owned implementation was promoted from the user-accepted MOSS BF16
Lab on 2026-10-18. It has no runtime import of that Lab.

MOSS Image reference: OpenMOSS / OpenMOSS-Team, Apache-2.0. The pinned pipeline
and tokenizer/config snapshot is HF fc5de0d56fc910cbca6f6625a70f5f582b26deb1.
Original license accompanies this notice. Architecture, adapter and precision
contracts are recorded in `lab_notes/MOSS_IMAGE_SUITE_PREPARATION_2026-10-18.md`.
Qwen3.5 text-only execution uses the existing unmodified mlx-vlm 0.7.4 dependency,
with MOSS-local subclasses for the documented current HF operation boundaries.
MLX-VLM licenses remain in that separately installed distribution.
The tokenization assets originate from the official MOSS/Qwen3.5 snapshot.
No transformer, text encoder, VAE or adapter weights are redistributed here.

Existing MOSS Lab reference reports remain the historical reference. New Suite
changes: component workers, package ownership, normal node dispatch and strict
adapter validation/stacking; no new kernel/quantization recipe.

The optional prompt generator uses the system instruction from Comfy Org's
`templates/image_moss_image_t2i.json`. Its license accompanies the prompt in
`assets/LICENSE-Comfy-Workflow-Templates.txt`.
Source: https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_moss_image_t2i.json
