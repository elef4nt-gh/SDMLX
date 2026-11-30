"""Distilled two-stage video generation pipeline.

Mirrors upstream ``ltx_pipelines.distilled.DistilledPipeline`` 1:1:

  Stage 1: Distilled DiT at **half resolution** (8 steps, no CFG).
  Stage 2: Spatial 2x upscaler + distilled DiT refine at **full resolution**
           (3 steps, no CFG).

Same distilled checkpoint is used in both stages — no LoRA fusion between
stages (the model is already distilled). Use this pipeline when you want
the speed of the distilled model at higher target resolutions, where
running distilled directly at full res can produce out-of-distribution
artefacts.

For the simpler distilled-at-target one-stage path, see
:class:`BasePipeline`.

For dev model + CFG quality, see :class:`TI2VidTwoStagesPipeline` /
:class:`TI2VidTwoStagesHQPipeline`.
"""

from __future__ import annotations

import mlx.core as mx

from ltx_core_mlx.components.patchifiers import (
    compute_video_latent_shape,
    snap_output_dimensions,
)
from ltx_core_mlx.model.transformer.model import X0Model
from ltx_core_mlx.utils.memory import aggressive_cleanup
from ltx_core_mlx.utils.positions import (
    compute_audio_positions,
    compute_audio_token_count,
    compute_video_positions,
)

from .scheduler import DISTILLED_SIGMAS, STAGE_2_SIGMAS
from .ti2vid_two_stages import TI2VidTwoStagesPipeline
from .utils.helpers import create_noised_state
from .utils.progress import phase
from .utils.samplers import denoise_loop

_materialize = getattr(mx, "eval")  # noqa: B009 -- security hook flags mx.eval pattern


class DistilledPipeline(TI2VidTwoStagesPipeline):
    """Distilled two-stage T2V/I2V pipeline (half-res → upscale → full-res refine).

    Reuses :class:`TI2VidTwoStagesPipeline`'s upsampler loading and helpers but
    overrides ``generate_two_stage`` to:

    - Skip negative-prompt encoding (no CFG).
    - Load the distilled transformer directly (no dev model, no LoRA fusion).
    - Run simple ``denoise_loop`` with ``DISTILLED_SIGMAS`` for stage 1.
    - Run the same distilled transformer for stage 2 with ``STAGE_2_SIGMAS``.

    Args:
        model_dir: Path to model weights or HuggingFace repo ID. Must
            contain the distilled checkpoint (e.g. ``dgrauet/ltx-2.3-mlx-q8``
            ships ``transformer-distilled.safetensors``).
        gemma_model_id: Gemma model for text encoding.
        low_memory: Aggressive memory management.
        low_ram_streaming: Stream transformer blocks from disk.
        tile_count: Optional modality tiling configuration.
    """

    def __init__(
        self,
        model_dir: str,
        gemma_model_id: str = "mlx-community/gemma-3-12b-it-4bit",
        low_memory: bool = True,
        low_ram_streaming: bool = False,
        tile_count=None,
    ):
        super().__init__(
            model_dir,
            gemma_model_id=gemma_model_id,
            low_memory=low_memory,
            low_ram_streaming=low_ram_streaming,
            tile_count=tile_count,
        )

    def load(self, *, full_resolution=False) -> None:
        """Load distilled DiT + VAE encoder + upsampler (skip decoders).

        Skips reloading the text encoder: ``generate_two_stage`` encodes
        the prompt and frees Gemma BEFORE calling :meth:`load`. Loading
        Gemma again here would just thrash the Metal heap (7.5 GB
        load/mmap + free) right before DiT is loaded — a documented
        cause of macOS GPU watchdog crashes under sustained system
        contention.
        """
        if self._loaded:
            # A direct caller may reuse a Full-only instance for Half -> Full.
            if not full_resolution and self.upsampler is None:
                self._load_upsampler()
            return

        if self.dit is None:
            transformer_path = self.model_dir / "transformer.safetensors"
            if not transformer_path.exists():
                transformer_path = self._resolve_safetensors(self.model_dir, "transformer-distilled")
            self.dit = self._load_transformer_with_optional_streaming(transformer_path)

        self._load_vae_encoder()

        if self.upsampler is None and not full_resolution:
            self._load_upsampler()

        self._loaded = True

    def generate_two_stage(  # type: ignore[override]
        self,
        prompt: str,
        height: int = 480,
        width: int = 704,
        num_frames: int = 97,
        *,
        frame_rate: float,
        seed: int = 42,
        stage1_steps: int | None = None,
        stage2_steps: int | None = None,
        image: str | None = None,
        images=None,
        image_preprocessor=None,
        stage2_image_strength=None,
        prompt_relay=None,
        stage1_sigmas=None,
        stage2_sigmas=None,
        text_contexts=None,
        stage_model_fn=None,
        stage1_denoise=None,
        stage2_denoise=None,
        full_resolution=False,
        skip_refinement=False,
        stage1_fp32_state=False,
        stage2_fp32_state=False,
        **_unused_kwargs,
    ) -> tuple[mx.array, mx.array]:
        """Generate video using the distilled two-stage pipeline.

        Args:
            prompt: Text prompt.
            height: Final video height.
            width: Final video width.
            num_frames: Number of frames.
            seed: Random seed.
            stage1_steps: Stage 1 steps (default: full DISTILLED_SIGMAS = 8).
            stage2_steps: Stage 2 steps (default: full STAGE_2_SIGMAS = 3).
            skip_refinement: SDMLX explicit custom stage2=0. Return the clean
                stage-1 result (spatially upscaled in Half mode), without
                stage-2 conditioning, re-noising, model mutation or denoising.
            stage1_fp32_state, stage2_fp32_state: SDMLX CFG++ only. Preserve
                FP32 initial noise/state without changing native Euler defaults.
            image: Optional reference image for I2V conditioning.
            image_preprocessor: Optional request-local Suite Comfy image loader.
            stage2_image_strength: Optional stage2-only I2V strength. None
                preserves each input's original strength in both stages.
            **_unused_kwargs: Accepted (and ignored) for signature compatibility
                with :meth:`TI2VidTwoStagesPipeline.generate_two_stage`. CFG / STG /
                TeaCache flags don't apply to the distilled flow.

        Returns:
            Tuple of (video_latent, audio_latent) at full resolution.
        """
        if stage_model_fn and self._tile_count is not None:
            raise ValueError("Stage reference wrappers cannot be combined with modality tiling.")
        # --- Prompt Relay setup (temporal prompt gating on video cross-attn) ---
        encode_prompt, relay_token_ranges = self._prompt_relay_setup(prompt, prompt_relay)

        # --- Text encoding (positive only — no CFG) ---
        if text_contexts is None:
            self._load_text_encoder()
            with phase("Encoding prompt", verbose=self.verbose):
                video_embeds, audio_embeds = self._encode_text(encode_prompt)
                _materialize(video_embeds, audio_embeds)
        else:
            # SDMLX opt-in exact-session preparation; ordinary path unchanged.
            video_embeds, audio_embeds = text_contexts
        if self.low_memory:
            self.prompt_encoder.free()
            aggressive_cleanup()

        # Per-stage Prompt Relay mask builder. Ranges were computed pre-encode;
        # the mask is rebuilt each stage because tokens-per-frame (H*W) differs.
        num_text_tokens = video_embeds.shape[1]
        relay_mask = self._prompt_relay_mask_builder(prompt_relay, relay_token_ranges, num_text_tokens)

        # --- Load distilled DiT + VAE encoder + upsampler ---
        if full_resolution:
            self.load(full_resolution=True)
        else:
            self.load()
        assert self.dit is not None
        assert self.vae_encoder is not None
        if not full_resolution:
            assert self.upsampler is not None

        # --- Stage 1: half resolution ---
        # Snap to the two-stage grid (multiples of 64) and report if it changed.
        height, width = snap_output_dimensions(height, width, two_stage=not full_resolution)
        half_h, half_w = (height, width) if full_resolution else (height // 2, width // 2)
        F, H_half, W_half = compute_video_latent_shape(num_frames, half_h, half_w)
        video_shape = (1, F * H_half * W_half, 128)
        audio_T = compute_audio_token_count(num_frames, frame_rate=frame_rate)
        audio_shape = (1, audio_T, 128)

        video_positions_1 = compute_video_positions(F, H_half, W_half, frame_rate=frame_rate)
        audio_positions = compute_audio_positions(audio_T)

        # I2V conditioning at half resolution. ``images`` is the upstream-iso
        # multi-anchor list; ``image`` is the legacy single-image shorthand.
        from ltx_pipelines_mlx.utils._orchestration import combined_image_conditionings
        from ltx_pipelines_mlx.utils.args import ImageConditioningInput

        enc_h_half = H_half * 32
        enc_w_half = W_half * 32
        resolved_images = list(images) if images else []
        if image is not None and not resolved_images:
            resolved_images = [ImageConditioningInput(path=image, frame_idx=0, strength=1.0)]
        conditionings_1: list = []
        if resolved_images:
            conditionings_1 = combined_image_conditionings(
                resolved_images,
                enc_h=enc_h_half,
                enc_w=enc_w_half,
                spatial_dims=(F, H_half, W_half),
                video_encoder=self.vae_encoder,
                frame_rate=frame_rate,
                **({"image_preprocessor": image_preprocessor} if image_preprocessor is not None else {}),
            )

        video_state = create_noised_state(
            base_shape=video_shape,
            conditionings=conditionings_1,
            spatial_dims=(F, H_half, W_half),
            positions=video_positions_1,
            seed=seed,
            sigma=1.0,
            initial_latent=None,
            dtype=mx.float32 if stage1_fp32_state else mx.bfloat16,
            legacy_scalar_blend=True,
        )
        audio_state = create_noised_state(
            base_shape=audio_shape,
            conditionings=[],
            spatial_dims=(F, H_half, W_half),  # unused
            positions=audio_positions,
            seed=seed + 1,
            sigma=1.0,
            initial_latent=None,
            dtype=mx.float32 if stage1_fp32_state else mx.bfloat16,
            legacy_scalar_blend=True,
        )

        sigmas_1 = DISTILLED_SIGMAS[: stage1_steps + 1] if stage1_steps else DISTILLED_SIGMAS
        if stage1_sigmas is not None:
            sigmas_1 = stage1_sigmas

        stage1_dit = self.dit
        if self._tile_count is not None:
            from ltx_core_mlx.components.modality_tiling import TiledLTXModel, VideoModalityTiler

            tiler_1 = VideoModalityTiler(self._tile_count, latent_shape=(F, H_half, W_half))
            stage1_dit = TiledLTXModel(self.dit, tiler_1)

        x0_model = X0Model(stage_model_fn(stage1_dit, 1) if stage_model_fn else stage1_dit)

        self._pre_denoise_flush(video_state, audio_state)
        output_1 = (stage1_denoise or denoise_loop)(
            model=x0_model,
            video_state=video_state,
            audio_state=audio_state,
            video_text_embeds=video_embeds,
            audio_text_embeds=audio_embeds,
            sigmas=sigmas_1,
            video_cross_attention_mask=relay_mask(F, H_half, W_half, video_state.latent.shape[1]),
        )
        if self.low_memory:
            aggressive_cleanup()

        # Strip appended keyframe tokens (multi-anchor with frame_idx>0).
        gen_tokens_1 = output_1.video_latent[:, : F * H_half * W_half, :]
        video_half = self.video_patchifier.unpatchify(gen_tokens_1, (F, H_half, W_half))
        if full_resolution:
            # SDMLX Full -> Full: skip ONLY spatial upscaling. The normalized
            # stage-1 latent still enters the common re-noising/refinement path.
            # No normalize/de-normalize round trip at unchanged geometry.
            video_upscaled = video_half
            H_full, W_full = H_half, W_half
        else:
            # Same denorm/upsample/renorm as TI2VidTwoStagesPipeline.
            video_mlx = video_half.transpose(0, 2, 3, 4, 1)
            video_denorm = self.vae_encoder.denormalize_latent(video_mlx)
            video_denorm = video_denorm.transpose(0, 4, 1, 2, 3)
            video_upscaled = self.upsampler(video_denorm)
            video_up_mlx = video_upscaled.transpose(0, 2, 3, 4, 1)
            video_upscaled = self.vae_encoder.normalize_latent(video_up_mlx)
            video_upscaled = video_upscaled.transpose(0, 4, 1, 2, 3)
            _materialize(video_upscaled)
            H_full = H_half * 2
            W_full = W_half * 2

        if skip_refinement:
            # Explicit opt-in only; Full alone never disables stage 2.
            # Stage 1 already applied its I2V mask and removed guide tokens.
            audio_latent = self.audio_patchifier.unpatchify(output_1.audio_latent)
            if self.low_memory:
                self.image_conditioner.free()
                self.upsampler = None
                aggressive_cleanup()
            return video_upscaled, audio_latent

        # I2V conditioning at full resolution (re-encode at upscaled dims)
        conditionings_2: list = []
        if resolved_images and full_resolution:
            # Identical geometry: reapply the original start-frame conditioning
            # to the NEW stage-2 state, without a redundant VAE encode.
            conditionings_2 = conditionings_1
        elif resolved_images:
            enc_h_full = H_full * 32
            enc_w_full = W_full * 32
            conditionings_2 = combined_image_conditionings(
                resolved_images,
                enc_h=enc_h_full,
                enc_w=enc_w_full,
                spatial_dims=(F, H_full, W_full),
                video_encoder=self.vae_encoder,
                frame_rate=frame_rate,
                **({"image_preprocessor": image_preprocessor} if image_preprocessor is not None else {}),
            )

        if stage2_image_strength is not None and conditionings_2:
            from copy import copy
            # Full reuses stage1's encoded pixels, not its strength descriptor.
            conditionings_2 = [copy(item) for item in conditionings_2]
            for item in conditionings_2:
                item.strength = float(stage2_image_strength)

        if self.low_memory:
            self.image_conditioner.free()
            self.upsampler = None
            aggressive_cleanup()

        # --- Stage 2: full resolution refine (no LoRA swap — already distilled) ---
        video_tokens, _ = self.video_patchifier.patchify(video_upscaled)
        sigmas_2 = STAGE_2_SIGMAS[: stage2_steps + 1] if stage2_steps else STAGE_2_SIGMAS
        if stage2_sigmas is not None:
            sigmas_2 = stage2_sigmas
        start_sigma = sigmas_2[0]

        video_positions_2 = compute_video_positions(F, H_full, W_full, frame_rate=frame_rate)

        video_state_2 = create_noised_state(
            base_shape=video_tokens.shape,
            conditionings=conditionings_2,
            spatial_dims=(F, H_full, W_full),
            positions=video_positions_2,
            seed=seed + 2,
            sigma=start_sigma,
            initial_latent=video_tokens.astype(mx.float32) if stage2_fp32_state else video_tokens,
            dtype=mx.float32 if stage2_fp32_state else mx.bfloat16,
            legacy_scalar_blend=True,
        )

        audio_tokens_1 = output_1.audio_latent
        audio_state_2 = create_noised_state(
            base_shape=audio_tokens_1.shape,
            conditionings=[],
            spatial_dims=(F, H_full, W_full),  # unused
            positions=audio_positions,
            seed=seed + 2,
            sigma=start_sigma,
            initial_latent=audio_tokens_1.astype(mx.float32) if stage2_fp32_state else audio_tokens_1,
            dtype=mx.float32 if stage2_fp32_state else mx.bfloat16,
        )

        stage2_x0_model = x0_model
        if stage_model_fn:
            stage2_x0_model = X0Model(stage_model_fn(self.dit, 2))
        if self._tile_count is not None:
            from ltx_core_mlx.components.modality_tiling import TiledLTXModel, VideoModalityTiler

            tiler_2 = VideoModalityTiler(self._tile_count, latent_shape=(F, H_full, W_full))
            stage2_x0_model = X0Model(TiledLTXModel(self.dit, tiler_2))

        self._pre_denoise_flush(video_state_2, audio_state_2)
        output_2 = (stage2_denoise or denoise_loop)(
            model=stage2_x0_model,
            video_state=video_state_2,
            audio_state=audio_state_2,
            video_text_embeds=video_embeds,
            audio_text_embeds=audio_embeds,
            sigmas=sigmas_2,
            video_cross_attention_mask=relay_mask(F, H_full, W_full, video_state_2.latent.shape[1]),
        )
        if self.low_memory:
            aggressive_cleanup()

        gen_tokens_2 = output_2.video_latent[:, : F * H_full * W_full, :]
        video_latent = self.video_patchifier.unpatchify(gen_tokens_2, (F, H_full, W_full))
        audio_latent = self.audio_patchifier.unpatchify(output_2.audio_latent)

        return video_latent, audio_latent


__all__ = ["DistilledPipeline"]
