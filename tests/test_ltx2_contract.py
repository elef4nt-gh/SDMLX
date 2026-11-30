from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import save_file

from .. import ltx2_contract, ltx2_conversion, nodes
from ..ltx2_conversion import inspect_source, looks_like_ltx2_source
from ..ltx2_conversion.converter import convert_source
from ..ltx2_conversion import loader as conversion_loader
from ..ltx2_conversion.contracts import SourceContract


def _write_package(root: Path, *, variant: str = "dev", pipeline_contract: str = "dev_cfg") -> Path:
    root.mkdir(parents=True)
    transformer_name = {
        "dev": "transformer-dev.safetensors",
        "distilled": "transformer-distilled.safetensors",
        "distilled-1.1": "transformer-distilled-1.1.safetensors",
    }[variant]
    manifest_variant = "dev" if variant == "dev" else "distilled"
    (root / "config.json").write_text(
        json.dumps({"model_version": "2.3.0", "model_type": "AudioVideo", "num_layers": 48}),
        encoding="utf-8",
    )
    (root / "split_model.json").write_text(
        json.dumps(
            {
                "format": "split",
                "model_version": "2.3.0",
                "transformer_variants": [manifest_variant],
                "transformer_file": transformer_name,
                "pipeline_contract": pipeline_contract,
                "missing_components": [],
                "quantized": True,
                "quantization_bits": 8,
                "recipe": "sdmlx-ltx-2.3-community-v1",
            }
        ),
        encoding="utf-8",
    )
    (root / "source_contract.json").write_text(
        json.dumps(
            {
                "family": "ltx2",
                "model_version": "2.3.0",
                "target_variant": variant,
                "pipeline_contract": pipeline_contract,
                "missing_runtime_components": [],
            }
        ),
        encoding="utf-8",
    )
    for name in (
        transformer_name,
        "vae_encoder.safetensors",
        "vae_decoder.safetensors",
        "audio_vae.safetensors",
        "vocoder.safetensors",
    ):
        (root / name).touch()
    save_file(
        {
            "connector.video_embeddings_connector.learnable_registers": torch.zeros((1,)),
            "connector.text_embedding_projection.audio_aggregate_embed.bias": torch.zeros((1,)),
            "connector.text_embedding_projection.audio_aggregate_embed.weight": torch.zeros((1, 1)),
            "connector.text_embedding_projection.video_aggregate_embed.bias": torch.zeros((1,)),
            "connector.text_embedding_projection.video_aggregate_embed.weight": torch.zeros((1, 1)),
        },
        str(root / "connector.safetensors"),
    )
    if pipeline_contract in {"native_distilled", "merged_distilled"}:
        (root / "spatial_upscaler_x2_v1_1.safetensors").touch()
    return root


def _write_ltx_source(root: Path, *, metadata: dict[str, str] | None = None) -> Path:
    tensors = {
        f"model.diffusion_model.transformer_blocks.{block}.scale_shift_table": torch.zeros(
            (9, 1), dtype=torch.float32
        )
        for block in range(48)
    }
    tensors["model.diffusion_model.audio_adaln_single.linear.bias"] = torch.zeros(
        (2,), dtype=torch.float32
    )
    source = root / "community.safetensors"
    save_file(tensors, str(source), metadata=metadata or {"model_version": "2.3.0"})
    return source


def _write_lora_and_transformer(root: Path) -> tuple[Path, Path]:
    target = "transformer_blocks.0.attn1.to_q"
    transformer = root / "transformer-dev.safetensors"
    save_file(
        {f"transformer.{target}.weight": torch.zeros((8, 8), dtype=torch.float32)},
        str(transformer),
    )
    lora = root / "style.safetensors"
    save_file(
        {
            f"diffusion_model.{target}.lora_A.weight": torch.zeros((4, 8), dtype=torch.float32),
            f"diffusion_model.{target}.lora_B.weight": torch.zeros((8, 4), dtype=torch.float32),
        },
        str(lora),
        metadata={
            "modelspec.architecture": "LTX2/lora",
            "ss_sd_model_name": "ltx-2.3-22b-dev.safetensors",
        },
    )
    return lora, transformer


def _write_full_model_down_up_lora(root: Path) -> tuple[Path, Path, Path]:
    transformer_source = "adaln_single.emb.timestep_embedder.linear_1"
    transformer_target = "adaln_single.emb.timestep_embedder.linear1"
    connector_target = "video_embeddings_connector.transformer_1d_blocks.0.attn1.to_out.0"
    transformer = root / "transformer-dev.safetensors"
    connector = root / "connector.safetensors"
    save_file(
        {f"transformer.{transformer_target}.weight": torch.zeros((8, 8))},
        str(transformer),
    )
    save_file(
        {f"connector.{connector_target}.weight": torch.zeros((8, 8))},
        str(connector),
    )
    tensors = {}
    for target in (transformer_source, connector_target):
        prefix = f"diffusion_model.{target}"
        tensors[f"{prefix}.lora_down.weight"] = torch.zeros((4, 8))
        tensors[f"{prefix}.lora_up.weight"] = torch.zeros((8, 4))
        tensors[f"{prefix}.alpha"] = torch.tensor(4.0)
    lora = root / "full-model.safetensors"
    save_file(tensors, str(lora))
    return lora, transformer, connector


def _write_dmd_lora_and_transformer(root: Path) -> tuple[Path, Path]:
    source_targets = (
        "adaln_single.emb.timestep_embedder.linear_1",
        "audio_adaln_single.emb.timestep_embedder.linear_1",
    )
    mapped_targets = tuple(target.replace(".linear_1", ".linear1") for target in source_targets)
    transformer = root / "transformer-dev.safetensors"
    save_file(
        {
            f"transformer.{target}.weight": torch.zeros((8, 8), dtype=torch.float32)
            for target in mapped_targets
        },
        str(transformer),
    )
    tensors = {}
    for target in source_targets:
        tensors[f"diffusion_model.{target}.lora_A.weight"] = torch.zeros((4, 8))
        tensors[f"diffusion_model.{target}.lora_B.weight"] = torch.zeros((8, 4))
    dmd = root / "renamed.safetensors"
    save_file(
        tensors,
        str(dmd),
        metadata={"model_version": "2.3.0", "lora_rank": "384", "lora_alpha": "384"},
    )
    return dmd, transformer


def _write_upscaler_config(package: Path, *, mid_channels: int = 1024) -> None:
    (package / "spatial_upscaler_x2_v1_1_config.json").write_text(
        json.dumps({"config": {"in_channels": 128, "mid_channels": mid_channels}}),
        encoding="utf-8",
    )


class LTX2PackageContractTests(unittest.TestCase):
    def test_runtime_family_resolver_recognizes_ltx2(self):
        self.assertEqual(nodes.sdmlx_runtime_family({"model_family": "ltx2", "type": "ltx2"}), "ltx2")

    def test_converted_package_builds_model_and_codec_handles(self):
        with tempfile.TemporaryDirectory() as temp:
            package = _write_package(Path(temp) / "dev.sdmlx")
            model, clip, vae = ltx2_contract.load_ltx2_package_handles(package)

        self.assertEqual(model["model_family"], "ltx2")
        self.assertEqual(model["pipeline_contract"], "dev_cfg")
        self.assertEqual(model["loras"], [])
        self.assertTrue(clip["external_text_encoder_required"])
        self.assertEqual(vae["codec_contract"], "ltx2_audio_video")

    def test_universal_package_route_does_not_fall_through_to_sdxl(self):
        with tempfile.TemporaryDirectory() as temp:
            package = _write_package(Path(temp) / "dev.sdmlx")
            with mock.patch.object(nodes, "mark_macos_package"):
                model, clip, vae = nodes.load_sdmlx_package(str(package))

        self.assertEqual(model["model_family"], "ltx2")
        self.assertEqual(clip["model_family"], "ltx2")
        self.assertEqual(vae["model_family"], "ltx2")

    def test_universal_package_route_records_complete_connector_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            package = _write_package(Path(temp) / "complete.sdmlx")
            with mock.patch.object(nodes, "mark_macos_package"):
                model, _clip, _vae = nodes.load_sdmlx_package(str(package))

        contract = model["connector_runtime_contract"]
        self.assertEqual(contract["mode"], "base_complete")
        self.assertEqual(contract["supplement_keys"], ())

    def test_universal_package_route_resolves_exact_connector_supplement(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = _write_package(root / "community-dev.sdmlx")
            donor = _write_package(
                root / "official-distilled.sdmlx",
                variant="distilled-1.1",
                pipeline_contract="native_distilled",
            )
            save_file(
                {"connector.video_embeddings_connector.learnable_registers": torch.zeros((1,))},
                str(base / "connector.safetensors"),
            )
            with (
                mock.patch.object(nodes, "cache_dir", return_value=str(root / "unrelated-empty-root")),
                mock.patch.object(nodes, "mark_macos_package"),
            ):
                model, _clip, _vae = nodes.load_sdmlx_package(str(base))

        contract = model["connector_runtime_contract"]
        self.assertEqual(contract["mode"], "base_plus_ltx23_aggregates")
        self.assertEqual(Path(contract["donor_model_dir"]), donor.resolve())
        self.assertEqual(len(contract["supplement_keys"]), 4)

    def test_unvalidated_max_performance_preload_is_not_silent(self):
        with tempfile.TemporaryDirectory() as temp:
            package = _write_package(Path(temp) / "dev.sdmlx")
            with self.assertRaisesRegex(ValueError, "max_performance preload is not promoted"):
                ltx2_contract.load_ltx2_package_handles(package, preload=True)

    def test_conflicting_package_contract_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            package = _write_package(Path(temp) / "bad.sdmlx")
            source = json.loads((package / "source_contract.json").read_text(encoding="utf-8"))
            source["pipeline_contract"] = "merged_distilled"
            (package / "source_contract.json").write_text(json.dumps(source), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "disagree about pipeline_contract"):
                ltx2_contract.load_ltx2_package_handles(package)


class LTX2ConditioningContractTests(unittest.TestCase):
    def test_suite_conditioning_preserves_lab_video_contract(self):
        positive = {
            "model_family": "ltx2",
            "type": "ltx2",
            "text": "A sailboat crossing a calm lake.",
            "clip": {"model_family": "ltx2", "type": "ltx2"},
        }
        negative = {"model_family": "ltx2", "type": "ltx2", "text": ""}
        image = object()

        out_positive, out_negative, latent = nodes.SDMLX_LTX2Conditioning().configure(
            positive,
            width=704,
            height=480,
            frames=49,
            frame_rate=24.0,
            image_strength=1.25,
            negative=negative,
            image=image,
        )

        video = out_positive["ltx2_video"]
        self.assertIs(video, out_negative["ltx2_video"])
        self.assertEqual((video["width"], video["height"]), (704, 448))
        self.assertEqual(
            (video["requested_width"], video["requested_height"]),
            (704, 480),
        )
        self.assertEqual(video["frames"], 49)
        self.assertEqual(video["frame_rate"], 24.0)
        self.assertEqual(video["image_strength"], 1.0)
        self.assertIs(video["image"], image)
        self.assertEqual(latent["pipeline_contract"], "native_distilled")
        self.assertEqual(latent["model_family"], "ltx2")
        self.assertIs(latent["image"], image)

    def test_suite_conditioning_builds_empty_negative_and_rejects_bad_geometry(self):
        positive = {"model_family": "ltx2", "type": "ltx2", "text": "Prompt"}
        _out_positive, out_negative, _latent = nodes.SDMLX_LTX2Conditioning().configure(
            positive,
            width=1280,
            height=720,
            frames=81,
            frame_rate=16.0,
            image_strength=-1.0,
        )
        self.assertEqual(out_negative["text"], "")
        self.assertEqual(out_negative["model_family"], "ltx2")
        self.assertEqual(out_negative["ltx2_video"]["image_strength"], 0.0)

        with self.assertRaisesRegex(ValueError, r"\(frames - 1\) % 8"):
            nodes.SDMLX_LTX2Conditioning().configure(
                positive,
                width=704,
                height=448,
                frames=48,
                frame_rate=24.0,
                image_strength=1.0,
            )
        with self.assertRaisesRegex(ValueError, "frame_rate"):
            nodes.SDMLX_LTX2Conditioning().configure(
                positive,
                width=704,
                height=448,
                frames=49,
                frame_rate=0.0,
                image_strength=1.0,
            )

    def test_suite_conditioning_rejects_cross_family_inputs(self):
        with self.assertRaisesRegex(ValueError, "positive must be LTX-2 conditioning"):
            nodes.SDMLX_LTX2Conditioning().configure(
                {"model_family": "flux2-klein", "text": "Prompt"},
                width=704,
                height=448,
                frames=49,
                frame_rate=24.0,
                image_strength=1.0,
            )

    def test_keyframe_conditioning_builds_sorted_guiding_anchor_contract(self):
        positive = {"model_family": "ltx2", "type": "ltx2", "text": "Prompt"}
        negative = {"model_family": "ltx2", "type": "ltx2", "text": "Avoid blur"}
        start = object()
        middle_late = object()
        middle_early = object()
        end = object()

        out_positive, out_negative, latent = ltx2_contract.build_ltx2_keyframe_conditioning(
            positive,
            negative,
            width=704,
            height=480,
            frames=49,
            frame_rate=24.0,
            start_image=start,
            end_image=end,
            start_strength=0.9,
            end_strength=0.8,
            keyframe_slots=[
                {"slot": 4, "image": middle_late, "frame_index": 32, "strength": 0.6},
                {"slot": 2, "image": middle_early, "frame_index": 16, "strength": 0.7},
            ],
        )

        video = out_positive["ltx2_video"]
        self.assertIs(video, out_negative["ltx2_video"])
        self.assertEqual((video["width"], video["height"]), (704, 448))
        self.assertEqual(video["pipeline_contract"], "keyframe_interpolation")
        self.assertEqual(
            [(item["frame_index"], item["source_slot"]) for item in video["keyframes"]],
            [(0, "start"), (16, 2), (32, 4), (48, "end")],
        )
        self.assertIs(video["keyframes"][0]["image"], start)
        self.assertIs(video["keyframes"][-1]["image"], end)
        self.assertEqual(latent["pipeline_contract"], "keyframe_interpolation")
        self.assertIs(latent["keyframes"], video["keyframes"])

    def test_keyframe_conditioning_rejects_duplicate_and_endpoint_middle_indices(self):
        positive = {"model_family": "ltx2", "type": "ltx2", "text": "Prompt"}
        common = {
            "positive": positive,
            "negative": None,
            "width": 704,
            "height": 448,
            "frames": 49,
            "frame_rate": 24.0,
            "start_image": object(),
            "end_image": object(),
            "start_strength": 1.0,
            "end_strength": 1.0,
        }
        with self.assertRaisesRegex(ValueError, "unique"):
            ltx2_contract.build_ltx2_keyframe_conditioning(
                **common,
                keyframe_slots=[
                    {"slot": 1, "image": object(), "frame_index": 16, "strength": 1.0},
                    {"slot": 3, "image": object(), "frame_index": 16, "strength": 0.5},
                ],
            )
        with self.assertRaisesRegex(ValueError, "strictly between"):
            ltx2_contract.build_ltx2_keyframe_conditioning(
                **common,
                keyframe_slots=[
                    {"slot": 1, "image": object(), "frame_index": 48, "strength": 1.0},
                ],
            )

    def test_keyframe_conditioning_requires_both_endpoint_images_and_finite_strengths(self):
        positive = {"model_family": "ltx2", "type": "ltx2", "text": "Prompt"}
        with self.assertRaisesRegex(ValueError, "start_image and end_image"):
            ltx2_contract.build_ltx2_keyframe_conditioning(
                positive,
                None,
                width=704,
                height=448,
                frames=49,
                frame_rate=24.0,
                start_image=object(),
                end_image=None,
                start_strength=1.0,
                end_strength=1.0,
                keyframe_slots=[],
            )
        with self.assertRaisesRegex(ValueError, "finite"):
            ltx2_contract.build_ltx2_keyframe_conditioning(
                positive,
                None,
                width=704,
                height=448,
                frames=49,
                frame_rate=24.0,
                start_image=object(),
                end_image=object(),
                start_strength=float("nan"),
                end_strength=1.0,
                keyframe_slots=[],
            )


class LTX2AutomaticConversionContractTests(unittest.TestCase):
    def test_suite_converter_writes_q8_product_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = _write_ltx_source(
                root,
                metadata={
                    "model_version": "2.3.0",
                    "reshape_ref": "ltx-2.3-22b-dev.safetensors",
                },
            )
            tensors = {
                f"model.diffusion_model.transformer_blocks.{block}.scale_shift_table": torch.zeros(
                    (9, 1), dtype=torch.float32
                )
                for block in range(48)
            }
            tensors["model.diffusion_model.audio_adaln_single.linear.bias"] = torch.zeros(
                (2,), dtype=torch.float32
            )
            tensors["model.diffusion_model.transformer_blocks.0.attn1.to_q.weight"] = torch.linspace(
                -1.0, 1.0, 128, dtype=torch.float32
            ).reshape(2, 64)
            save_file(
                tensors,
                str(source),
                metadata={
                    "model_version": "2.3.0",
                    "reshape_ref": "ltx-2.3-22b-dev.safetensors",
                },
            )
            output = root / "converted.sdmlx"
            convert_source(
                source,
                output_dir=output,
                variant="dev",
                pipeline_contract="dev_cfg",
                target="q8",
                source_identity={
                    "source_size": source.stat().st_size,
                    "source_content_digest": "abc123",
                },
                conversion_origin="sdmlx_universal_loader",
            )
            split = json.loads((output / "split_model.json").read_text(encoding="utf-8"))
            contract = json.loads((output / "source_contract.json").read_text(encoding="utf-8"))

        self.assertEqual(split["recipe"], "sdmlx-ltx-2.3-community-v1")
        self.assertEqual(contract["target_contract"], "mlx_affine_q8")
        self.assertEqual(contract["conversion_stats"]["target_q8_weights"], 1)
        self.assertEqual(contract["source_identity"]["source_content_digest"], "abc123")
        self.assertEqual(contract["conversion_origin"], "sdmlx_universal_loader")

    def test_structural_probe_and_explicit_dev_resolution(self):
        with tempfile.TemporaryDirectory() as temp:
            source = _write_ltx_source(Path(temp))
            self.assertTrue(looks_like_ltx2_source(source))
            contract = inspect_source(source)

        self.assertIsNone(contract.variant_hint)
        self.assertEqual(conversion_loader.resolve_variant(contract, conversion_loader.SOURCE_CONTRACT_AUTO),
                         ("unclassified", "workflow_selected"))
        self.assertEqual(
            conversion_loader.resolve_variant(contract, conversion_loader.SOURCE_CONTRACT_DEV),
            ("dev", "dev_cfg"),
        )

    def test_authoritative_metadata_resolves_auto(self):
        with tempfile.TemporaryDirectory() as temp:
            source = _write_ltx_source(
                Path(temp),
                metadata={
                    "model_version": "2.3.0",
                    "reshape_ref": "ltx-2.3-22b-dev.safetensors",
                },
            )
            contract = inspect_source(source)

        self.assertTrue(str(contract.variant_evidence).startswith("metadata:"))
        self.assertEqual(
            conversion_loader.resolve_variant(contract, conversion_loader.SOURCE_CONTRACT_AUTO),
            ("dev", "dev_cfg"),
        )

    def test_gguf_is_listed_and_resolved_outside_comfy_extension_filter(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "ltx" / "candidate.gguf"
            model.parent.mkdir()
            model.write_bytes(b"GGUF")
            fake_folder_paths = types.SimpleNamespace(
                get_filename_list=lambda _kind: [],
                get_folder_paths=lambda _kind: [str(root)],
                get_full_path=lambda _kind, _name: None,
            )
            with mock.patch.dict(sys.modules, {"folder_paths": fake_folder_paths}):
                options, _mapping = nodes.sdmlx_checkpoint_display_options()
                resolved = nodes.sdmlx_resolve_checkpoint_path(
                    "diffusion_models/ltx/candidate.gguf"
                )

        self.assertIn("diffusion_models/ltx/candidate.gguf", options)
        self.assertEqual(resolved, str(model.resolve()))

    def test_existing_package_is_reused_by_content_identity(self):
        identity = {
            "source_name": "community.safetensors",
            "source_path": "/old/location/community.safetensors",
            "source_size": 123,
            "source_mtime_ns": 456,
            "source_content_digest": "abc123",
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = _write_package(root / "LTX-2.3" / "community-dev-mlx-q8.sdmlx")
            payload = json.loads((package / "source_contract.json").read_text(encoding="utf-8"))
            payload["source_identity"] = identity
            (package / "source_contract.json").write_text(json.dumps(payload), encoding="utf-8")

            reused = conversion_loader.find_existing_package(
                root,
                {**identity, "source_path": "/new/location/community.safetensors"},
                conversion_loader.SOURCE_CONTRACT_AUTO,
            )

        self.assertEqual(reused, package)

    def test_prepare_is_atomic_and_records_loader_identity(self):
        contract = SourceContract(
            family="ltx2",
            model_version="2.3.0",
            topology="transformer_only",
            source_kind="safetensors",
            quant_contract="dense_f32",
            quant_formats=(),
            tensor_count=49,
            logical_tensor_count=49,
            transformer_blocks=tuple(range(48)),
            components=("transformer",),
            missing_components=(),
            variant_hint="dev",
            variant_evidence="metadata:reshape_ref",
        )
        identity = {
            "source_name": "community.safetensors",
            "source_path": "/models/community.safetensors",
            "source_size": 123,
            "source_mtime_ns": 456,
            "source_content_digest": "abc123",
        }

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "community.safetensors"
            source.touch()

            def fake_convert(_source, *, output_dir, **kwargs):
                Path(output_dir).mkdir(parents=True)
                self.assertEqual(kwargs["source_identity"]["source_content_digest"], "abc123")
                self.assertEqual(kwargs["conversion_origin"], "sdmlx_universal_loader")
                return {"result": {}}

            with (
                mock.patch.object(conversion_loader, "find_existing_package", return_value=None),
                mock.patch.object(conversion_loader, "inspect_source", return_value=contract),
                mock.patch.object(conversion_loader, "convert_source", side_effect=fake_convert),
                mock.patch.object(
                    ltx2_contract,
                    "inspect_ltx2_package",
                    return_value={"variant": "dev", "pipeline_contract": "dev_cfg"},
                ),
            ):
                prepared = conversion_loader.prepare_ltx2_source_package(
                    source,
                    sdmlx_root=root,
                    source_contract_selection=conversion_loader.SOURCE_CONTRACT_AUTO,
                    source_identity=identity,
                )

            package = Path(prepared["package_path"])
            partials = list(package.parent.glob(".*.partial-*"))

        self.assertTrue(prepared["package_path"].endswith("community-dev-mlx-q8.sdmlx"))
        self.assertEqual(partials, [])

    def test_failed_conversion_removes_partial_package(self):
        contract = SourceContract(
            family="ltx2",
            model_version="2.3.0",
            topology="transformer_only",
            source_kind="safetensors",
            quant_contract="dense_f32",
            quant_formats=(),
            tensor_count=49,
            logical_tensor_count=49,
            transformer_blocks=tuple(range(48)),
            components=("transformer",),
            missing_components=(),
            variant_hint="dev",
            variant_evidence="metadata:reshape_ref",
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "community.safetensors"
            source.touch()

            def fail_after_creating_partial(_source, *, output_dir, **_kwargs):
                Path(output_dir).mkdir(parents=True)
                raise RuntimeError("synthetic conversion failure")

            with (
                mock.patch.object(conversion_loader, "find_existing_package", return_value=None),
                mock.patch.object(conversion_loader, "inspect_source", return_value=contract),
                mock.patch.object(
                    conversion_loader,
                    "convert_source",
                    side_effect=fail_after_creating_partial,
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "synthetic conversion failure"):
                    conversion_loader.prepare_ltx2_source_package(
                        source,
                        sdmlx_root=root,
                        source_contract_selection=conversion_loader.SOURCE_CONTRACT_AUTO,
                        source_identity={
                            "source_path": str(source),
                            "source_size": 0,
                            "source_mtime_ns": 1,
                            "source_content_digest": "deadbeef",
                        },
                    )

            self.assertEqual(list((root / "LTX-2.3").glob(".*.partial-*")), [])

    def test_universal_loader_routes_ltx_source_through_package_preparation(self):
        selection = "diffusion_models/ltx/community.safetensors"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "community.safetensors"
            source.touch()
            package = root / "community-dev-mlx-q8.sdmlx"
            expected = ({"model_family": "ltx2"}, {"type": "ltx2"}, {"type": "ltx2"})

            with (
                mock.patch.dict(nodes.SDMLX_CHECKPOINT_DISPLAY_TO_PATH, {selection: selection}),
                mock.patch.object(nodes, "sdmlx_resolve_checkpoint_path", return_value=str(source)),
                mock.patch.object(nodes, "sdmlx_package_from_model_selection", return_value=None),
                mock.patch.object(nodes, "set_memory_assist", return_value="auto"),
                mock.patch.object(nodes, "checkpoint_cache_identity", return_value={
                    "source_path": str(source),
                    "source_size": 0,
                    "source_mtime_ns": 1,
                    "source_content_digest": "abc123",
                }),
                mock.patch.object(ltx2_conversion, "looks_like_ltx2_source", return_value=True),
                mock.patch.object(
                    conversion_loader,
                    "prepare_ltx2_source_package",
                    return_value={"package_path": str(package), "reused": False},
                ) as prepare,
                mock.patch.object(nodes, "load_sdmlx_package", return_value=expected) as load_package,
            ):
                result = nodes.SDMLX_LoaderUniversal().load_ckpt(
                    selection,
                    source_contract=conversion_loader.SOURCE_CONTRACT_DEV,
                )

        self.assertEqual(result, expected)
        prepare.assert_called_once()
        self.assertEqual(
            prepare.call_args.kwargs["source_contract_selection"],
            conversion_loader.SOURCE_CONTRACT_DEV,
        )
        load_package.assert_called_once_with(str(package), preload=False)


class LTX2SingleLoRALoaderTests(unittest.TestCase):
    def _model(self, transformer: Path) -> dict:
        return {
            "model_family": "ltx2",
            "type": "ltx2",
            "pipeline_contract": "dev_cfg",
            "model_dir": str(transformer.parent),
            "transformer": str(transformer),
            "quantization_bits": None,
            "loras": [],
        }

    def test_single_loader_appends_normal_lora_and_passes_clip_through(self):
        with tempfile.TemporaryDirectory() as temp:
            lora, transformer = _write_lora_and_transformer(Path(temp))
            model = self._model(transformer)
            clip = {"model_family": "ltx2", "type": "ltx2"}
            fake_folder_paths = types.SimpleNamespace(get_full_path_or_raise=lambda _kind, _name: str(lora))
            with mock.patch.dict(sys.modules, {"folder_paths": fake_folder_paths}):
                patched, passed_clip = nodes.SDMLX_LoraLoader().load_lora(
                    model,
                    lora_name=lora.name,
                    strength=0.75,
                    mlx_clip=clip,
                )

        self.assertEqual(model["loras"], [])
        self.assertIs(passed_clip, clip)
        self.assertEqual(len(patched["loras"]), 1)
        self.assertEqual(patched["loras"][0]["strength"], 0.75)
        self.assertEqual(patched["loras"][0]["mapped_target_count"], 1)

    def test_single_loader_accepts_comfy_down_up_and_connector_alpha(self):
        with tempfile.TemporaryDirectory() as temp:
            lora, transformer, _connector = _write_full_model_down_up_lora(Path(temp))
            model = self._model(transformer)
            clip = {"model_family": "ltx2", "type": "ltx2"}
            fake_folder_paths = types.SimpleNamespace(get_full_path_or_raise=lambda _kind, _name: str(lora))
            with mock.patch.dict(sys.modules, {"folder_paths": fake_folder_paths}):
                patched, passed_clip = nodes.SDMLX_LoraLoader().load_lora(
                    model,
                    lora_name=lora.name,
                    strength=0.75,
                    mlx_clip=clip,
                )

        self.assertIs(passed_clip, clip)
        self.assertEqual(patched["loras"][0]["layout_counts"], {"down_up": 2})
        self.assertEqual(patched["loras"][0]["alpha_count"], 2)
        self.assertEqual(
            patched["loras"][0]["component_pair_counts"],
            {"connector": 1, "transformer": 1},
        )
        self.assertEqual(patched["loras"][0]["mapped_target_count"], 2)

    def test_ltx2_scheduler_is_rejected_before_model_mutation(self):
        with tempfile.TemporaryDirectory() as temp:
            lora, transformer = _write_lora_and_transformer(Path(temp))
            model = self._model(transformer)
            fake_folder_paths = types.SimpleNamespace(get_full_path_or_raise=lambda _kind, _name: str(lora))
            with mock.patch.dict(sys.modules, {"folder_paths": fake_folder_paths}):
                with self.assertRaisesRegex(ValueError, "does not support LoRA Scheduler"):
                    nodes.SDMLX_LoraLoader().load_lora(
                        model,
                        lora_name=lora.name,
                        strength=1.0,
                        lora_scheduler={"profile": "linear"},
                    )

        self.assertEqual(model["loras"], [])

    def test_distillation_lora_builds_a_separate_transient_execution_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dmd, transformer = _write_dmd_lora_and_transformer(root)
            model = self._model(transformer)

            patched = ltx2_contract.append_ltx2_lora(model, dmd, 0.5)

        self.assertEqual(model["pipeline_contract"], "dev_cfg")
        self.assertNotIn("runtime_dmd", model)
        self.assertEqual(patched["pipeline_contract"], "dev_cfg")
        self.assertEqual(patched["execution_pipeline_contract"], "transient_merged_distilled")
        self.assertEqual(patched["runtime_dmd"]["kind"], "distillation")
        self.assertEqual(patched["runtime_dmd"]["strength"], 0.5)
        self.assertEqual(patched["runtime_dmd"]["mapped_target_count"], 2)
        self.assertEqual(patched["loras"], [])

    def test_distillation_lora_accepts_free_strength_but_requires_dev_base(self):
        with tempfile.TemporaryDirectory() as temp:
            dmd, transformer = _write_dmd_lora_and_transformer(Path(temp))

            patched = ltx2_contract.append_ltx2_lora(self._model(transformer), dmd, .7)
            self.assertEqual(ltx2_contract.runtime_dmd_path(patched)[1], .7)

            merged = {**self._model(transformer), "pipeline_contract": "merged_distilled"}
            with self.assertRaisesRegex(ValueError, "dev_cfg"):
                ltx2_contract.append_ltx2_lora(merged, dmd, 0.5)

    def test_distillation_lora_identity_is_checked_before_runtime(self):
        with tempfile.TemporaryDirectory() as temp:
            dmd, transformer = _write_dmd_lora_and_transformer(Path(temp))
            patched = ltx2_contract.append_ltx2_lora(self._model(transformer), dmd, 0.5)

            path, strength = ltx2_contract.runtime_dmd_path(patched)
            self.assertEqual(path, str(dmd.resolve()))
            self.assertEqual(strength, 0.5)

            dmd.touch()
            with self.assertRaisesRegex(ValueError, "changed after inspection"):
                ltx2_contract.runtime_dmd_path(patched)

    def test_distillation_lora_cannot_be_attached_twice(self):
        with tempfile.TemporaryDirectory() as temp:
            dmd, transformer = _write_dmd_lora_and_transformer(Path(temp))
            patched = ltx2_contract.append_ltx2_lora(self._model(transformer), dmd, 0.5)

            with self.assertRaisesRegex(ValueError, "already attached"):
                ltx2_contract.append_ltx2_lora(patched, dmd, 0.5)

    def test_single_loader_resolves_an_explicit_v11_upscaler_donor_for_dmd(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base_package = _write_package(root / "base.sdmlx")
            donor = _write_package(
                root / "official.sdmlx",
                variant="distilled-1.1",
                pipeline_contract="native_distilled",
            )
            _write_upscaler_config(donor)
            dmd, transformer = _write_dmd_lora_and_transformer(root)
            model = {
                **self._model(transformer),
                "model_dir": str(base_package),
                "transformer": str(transformer),
            }
            fake_folder_paths = types.SimpleNamespace(get_full_path_or_raise=lambda _kind, _name: str(dmd))
            with (
                mock.patch.dict(sys.modules, {"folder_paths": fake_folder_paths}),
                mock.patch.object(nodes, "cache_dir", return_value=str(root)),
            ):
                patched, _clip = nodes.SDMLX_LoraLoader().load_lora(
                    model,
                    lora_name=dmd.name,
                    strength=0.5,
                )

        self.assertEqual(patched["runtime_dmd"]["upscaler_model_dir"], str(donor.resolve()))

    def test_single_loader_rejects_dmd_when_no_compatible_upscaler_is_installed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base_package = _write_package(root / "base.sdmlx")
            dmd, transformer = _write_dmd_lora_and_transformer(root)
            model = {
                **self._model(transformer),
                "model_dir": str(base_package),
                "transformer": str(transformer),
            }
            fake_folder_paths = types.SimpleNamespace(get_full_path_or_raise=lambda _kind, _name: str(dmd))
            with (
                mock.patch.dict(sys.modules, {"folder_paths": fake_folder_paths}),
                mock.patch.object(nodes, "cache_dir", return_value=str(root)),
            ):
                with self.assertRaisesRegex(ValueError, "v1.1 spatial upscaler"):
                    nodes.SDMLX_LoraLoader().load_lora(
                        model,
                        lora_name=dmd.name,
                        strength=0.5,
                    )


class LTX2MultiLoRALoaderTests(unittest.TestCase):
    @staticmethod
    def _model(transformer: Path) -> dict:
        return {
            "model_family": "ltx2",
            "type": "ltx2",
            "pipeline_contract": "dev_cfg",
            "model_dir": str(transformer.parent),
            "transformer": str(transformer),
            "quantization_bits": None,
            "loras": [],
        }

    def test_multi_loader_appends_normal_loras_in_slot_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first, transformer = _write_lora_and_transformer(root)
            second = root / "detail.safetensors"
            second.write_bytes(first.read_bytes())
            model = self._model(transformer)
            clip = {"model_family": "ltx2", "type": "ltx2"}
            paths = {first.name: first, second.name: second}
            fake_folder_paths = types.SimpleNamespace(
                get_full_path_or_raise=lambda _kind, name: str(paths[name])
            )
            with mock.patch.dict(sys.modules, {"folder_paths": fake_folder_paths}):
                patched, passed_clip = nodes.SDMLX_MultiLoraLoader().load_loras(
                    model,
                    mlx_clip=clip,
                    slot_count=3,
                    lora_1=first.name,
                    strength_1=0.6,
                    lora_2=second.name,
                    strength_2=0.35,
                    enabled_3=False,
                )
            runtime_paths = ltx2_contract.runtime_lora_paths(patched)

        self.assertEqual(model["loras"], [])
        self.assertIs(passed_clip, clip)
        self.assertEqual(
            [entry["path"] for entry in patched["loras"]],
            [str(first.resolve()), str(second.resolve())],
        )
        self.assertEqual(
            [entry["strength"] for entry in patched["loras"]],
            [0.6, 0.35],
        )
        self.assertEqual(
            runtime_paths,
            [(str(first.resolve()), 0.6), (str(second.resolve()), 0.35)],
        )

    def test_multi_loader_rejects_dmd_before_mutating_the_input_handle(self):
        with tempfile.TemporaryDirectory() as temp:
            dmd, transformer = _write_dmd_lora_and_transformer(Path(temp))
            model = self._model(transformer)
            fake_folder_paths = types.SimpleNamespace(
                get_full_path_or_raise=lambda _kind, _name: str(dmd)
            )
            with mock.patch.dict(sys.modules, {"folder_paths": fake_folder_paths}):
                with self.assertRaisesRegex(ValueError, "Single LoRA Loader"):
                    nodes.SDMLX_MultiLoraLoader().load_loras(
                        model,
                        slot_count=1,
                        lora_1=dmd.name,
                        strength_1=0.5,
                    )

        self.assertEqual(model["loras"], [])
        self.assertNotIn("runtime_dmd", model)


if __name__ == "__main__":
    unittest.main()
