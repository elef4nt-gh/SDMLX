from __future__ import annotations

import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import load_file, save_file

from .. import ltx2_contract, nodes
from ..ltx2_conversion import dmd
from .test_ltx2_contract import (
    _write_dmd_lora_and_transformer,
    _write_package,
    _write_upscaler_config,
)


_BASE_CONNECTOR_KEY = "connector.video_embeddings_connector.learnable_registers"
_DISTILLED_CONNECTOR_KEYS = (
    "connector.text_embedding_projection.audio_aggregate_embed.bias",
    "connector.text_embedding_projection.audio_aggregate_embed.weight",
    "connector.text_embedding_projection.video_aggregate_embed.bias",
    "connector.text_embedding_projection.video_aggregate_embed.weight",
)


def _write_bake_fixture(root: Path):
    base = _write_package(root / "community-dev-mlx-q8.sdmlx")
    (base / "quantize_config.json").write_text(
        json.dumps({"quantization": {"bits": 8, "group_size": 64}}),
        encoding="utf-8",
    )
    lora, transformer = _write_dmd_lora_and_transformer(root)
    shutil.copyfile(transformer, base / "transformer-dev.safetensors")
    donor = _write_package(
        root / "official-distilled.sdmlx",
        variant="distilled-1.1",
        pipeline_contract="native_distilled",
    )
    _write_upscaler_config(donor)
    save_file(
        {_BASE_CONNECTOR_KEY: torch.full((2,), 7.0)},
        str(base / "connector.safetensors"),
    )
    save_file(
        {
            _BASE_CONNECTOR_KEY: torch.full((2,), 1.0, dtype=torch.bfloat16),
            _DISTILLED_CONNECTOR_KEYS[0]: torch.full((2,), 2.0, dtype=torch.bfloat16),
            _DISTILLED_CONNECTOR_KEYS[1]: torch.full((2, 2), 3.0, dtype=torch.bfloat16),
            _DISTILLED_CONNECTOR_KEYS[2]: torch.full((2,), 4.0, dtype=torch.bfloat16),
            _DISTILLED_CONNECTOR_KEYS[3]: torch.full((2, 2), 5.0, dtype=torch.bfloat16),
        },
        str(donor / "connector.safetensors"),
    )
    model, _clip, _vae = ltx2_contract.load_ltx2_package_handles(base)
    return model, lora, donor


def _copy_base_transformer(plan, destination):
    shutil.copyfile(plan["base_transformer"], destination)


def _merge_connector(plan, destination):
    tensors = load_file(plan["base_connector"])
    donor = load_file(plan["donor_connector"])
    for key in plan["connector_supplement_keys"]:
        tensors[key] = donor[key]
    save_file(tensors, str(destination))


class LTX2PersistentDMDConverterTests(unittest.TestCase):
    def test_plan_is_visible_merged_distilled_and_requires_a_clean_dev_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model, lora, donor = _write_bake_fixture(root)
            plan = dmd.plan_ltx2_dmd_package(
                model,
                lora_path=lora,
                sdmlx_root=root / "models" / "SDMLX",
                donor_model_dir=donor,
            )

            self.assertEqual(plan["source_variant"], "dev")
            self.assertEqual(plan["source_pipeline_contract"], "dev_cfg")
            self.assertEqual(plan["target_variant"], "distilled-1.1")
            self.assertEqual(plan["pipeline_contract"], "merged_distilled")
            self.assertEqual(plan["strength"], 0.5)
            self.assertEqual(set(plan["connector_supplement_keys"]), set(_DISTILLED_CONNECTOR_KEYS))
            self.assertEqual(Path(plan["output"]).parent.name, "LTX-2.3")
            self.assertTrue(Path(plan["output"]).name.endswith("-dmd05-mlx-q8.sdmlx"))

            with self.assertRaisesRegex(ValueError, "normal LoRA"):
                dmd.plan_ltx2_dmd_package(
                    {**model, "loras": [{"path": "style.safetensors"}]},
                    lora_path=lora,
                    sdmlx_root=root / "models" / "SDMLX",
                    donor_model_dir=donor,
                )

    def test_prepare_builds_valid_container_then_reuses_it_recursively(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model, lora, donor = _write_bake_fixture(root)
            sdmlx_root = root / "models" / "SDMLX"
            writes = []

            def writer(plan, destination):
                writes.append(str(destination))
                _copy_base_transformer(plan, destination)

            first = dmd.prepare_ltx2_dmd_package(
                model,
                lora_path=lora,
                sdmlx_root=sdmlx_root,
                donor_model_dir=donor,
                fusion_writer=writer,
                connector_writer=_merge_connector,
            )
            output = Path(first["package_path"])
            inspected = ltx2_contract.inspect_ltx2_package(output)
            source = json.loads((output / "source_contract.json").read_text(encoding="utf-8"))
            connector = load_file(output / "connector.safetensors")

            self.assertTrue(first["built"])
            self.assertFalse(first["reused"])
            self.assertEqual(len(writes), 1)
            self.assertEqual(inspected["variant"], "distilled-1.1")
            self.assertEqual(inspected["pipeline_contract"], "merged_distilled")
            self.assertEqual(source["conversion_origin"], "sdmlx_speed_patch_converter")
            self.assertEqual(source["recipe"], "sdmlx-ltx-2.3-dmd-bake-v2")
            self.assertEqual(source["dmd_bake"]["strength"], 0.5)
            self.assertTrue(torch.equal(connector[_BASE_CONNECTOR_KEY], torch.full((2,), 7.0)))
            self.assertEqual(connector[_BASE_CONNECTOR_KEY].dtype, torch.float32)
            self.assertEqual(connector[_DISTILLED_CONNECTOR_KEYS[0]].dtype, torch.bfloat16)
            self.assertEqual(set(connector), {_BASE_CONNECTOR_KEY, *_DISTILLED_CONNECTOR_KEYS})
            self.assertEqual(
                source["donor_components"]["connector"]["supplement_keys"],
                list(_DISTILLED_CONNECTOR_KEYS),
            )

            source.pop("recipe")
            (output / "source_contract.json").write_text(
                json.dumps(source),
                encoding="utf-8",
            )

            moved = sdmlx_root / "LTX-2.3" / "sorted" / output.name
            moved.parent.mkdir()
            output.replace(moved)
            second = dmd.prepare_ltx2_dmd_package(
                model,
                lora_path=lora,
                sdmlx_root=sdmlx_root,
                donor_model_dir=donor,
                fusion_writer=writer,
                connector_writer=_merge_connector,
            )

            self.assertFalse(second["built"])
            self.assertTrue(second["reused"])
            self.assertEqual(Path(second["package_path"]).resolve(), moved.resolve())
            self.assertEqual(len(writes), 1)

    def test_force_rebuild_is_atomic_and_failure_keeps_existing_package(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model, lora, donor = _write_bake_fixture(root)
            sdmlx_root = root / "models" / "SDMLX"
            first = dmd.prepare_ltx2_dmd_package(
                model,
                lora_path=lora,
                sdmlx_root=sdmlx_root,
                donor_model_dir=donor,
                fusion_writer=_copy_base_transformer,
                connector_writer=_merge_connector,
            )
            output = Path(first["package_path"])
            original_manifest = (output / "source_contract.json").read_bytes()

            def fail_writer(_plan, _destination):
                raise RuntimeError("synthetic fusion failure")

            with self.assertRaisesRegex(RuntimeError, "synthetic fusion failure"):
                dmd.prepare_ltx2_dmd_package(
                    model,
                    lora_path=lora,
                    sdmlx_root=sdmlx_root,
                    donor_model_dir=donor,
                    force_rebuild=True,
                    fusion_writer=fail_writer,
                    connector_writer=_merge_connector,
                )

            self.assertTrue(output.is_dir())
            self.assertEqual((output / "source_contract.json").read_bytes(), original_manifest)
            leftovers = [path for path in output.parent.iterdir() if ".partial-" in path.name]
            self.assertEqual(leftovers, [])

    def test_incomplete_legacy_output_is_rebuilt_in_place(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model, lora, donor = _write_bake_fixture(root)
            sdmlx_root = root / "models" / "SDMLX"
            first = dmd.prepare_ltx2_dmd_package(
                model,
                lora_path=lora,
                sdmlx_root=sdmlx_root,
                donor_model_dir=donor,
                fusion_writer=_copy_base_transformer,
                connector_writer=_merge_connector,
            )
            output = Path(first["package_path"])
            save_file(
                {_BASE_CONNECTOR_KEY: torch.full((2,), 7.0)},
                str(output / "connector.safetensors"),
            )

            repaired = dmd.prepare_ltx2_dmd_package(
                model,
                lora_path=lora,
                sdmlx_root=sdmlx_root,
                donor_model_dir=donor,
                fusion_writer=_copy_base_transformer,
                connector_writer=_merge_connector,
            )

            self.assertTrue(repaired["built"])
            self.assertFalse(repaired["reused"])
            self.assertEqual(Path(repaired["package_path"]), output)
            self.assertEqual(
                set(load_file(output / "connector.safetensors")),
                {_BASE_CONNECTOR_KEY, *_DISTILLED_CONNECTOR_KEYS},
            )

    def test_converter_dispatches_ltx_and_preserves_existing_patch_outputs(self):
        converter = nodes.SDMLX_SpeedPatchConverter()
        model = {
            "model_family": "ltx2",
            "model_dir": "/models/base.sdmlx",
            "pipeline_contract": "dev_cfg",
            "loras": [],
        }
        prepared = {
            "package_path": "/models/SDMLX/LTX-2.3/base-dmd05-mlx-q8.sdmlx",
            "built": True,
            "reused": False,
            "mapped_target_count": 1660,
        }
        loaded_model = {"model_family": "ltx2", "pipeline_contract": "merged_distilled"}
        loaded_vae = {"model_family": "ltx2", "model_dir": prepared["package_path"]}
        fake_folder_paths = types.SimpleNamespace(
            get_full_path_or_raise=lambda _kind, _name: "/models/loras/official-dmd.safetensors"
        )
        with (
            mock.patch.dict(sys.modules, {"folder_paths": fake_folder_paths}),
            mock.patch.object(
                nodes,
                "supported_speed_lora_info",
                return_value={"operation": "ltx2_dmd_merge"},
            ),
            mock.patch.object(nodes, "resolve_ltx2_dmd_upscaler_model_dir", return_value="/models/donor.sdmlx"),
            mock.patch.object(dmd, "prepare_ltx2_dmd_package", return_value=prepared) as bake,
            mock.patch.object(
                nodes,
                "load_sdmlx_package",
                return_value=(loaded_model, {"type": "ltx2"}, loaded_vae),
            ),
            mock.patch.object(nodes, "cache_dir", return_value="/models/SDMLX"),
        ):
            speed_patch, message, converted_model, converted_vae = converter.convert(
                "LTX/official-dmd.safetensors",
                force_rebuild=True,
                sdmlx_model=model,
            )

        self.assertEqual(speed_patch, nodes.SPEED_PATCH_NONE)
        self.assertIn("merged_distilled", message)
        self.assertIs(converted_model, loaded_model)
        self.assertIs(converted_vae, loaded_vae)
        bake.assert_called_once()
        self.assertTrue(bake.call_args.kwargs["force_rebuild"])

        patch_result = {
            "label": "Lightning / 4-step",
            "built": False,
            "modules": 8,
            "path": "/models/patch.sdmlxpatch",
        }
        with (
            mock.patch.object(
                nodes,
                "supported_speed_lora_info",
                return_value={"package": "patch.sdmlxpatch"},
            ),
            mock.patch.object(nodes, "resolve_lora_path_or_raise", return_value="/models/patch.safetensors"),
            mock.patch.object(nodes, "build_speed_patch_from_lora", return_value=patch_result),
        ):
            speed_patch, message, passed_model, passed_vae = converter.convert(
                "patch.safetensors",
                sdmlx_model=model,
            )

        self.assertEqual(speed_patch, "Lightning / 4-step")
        self.assertIn("already exists", message)
        self.assertIs(passed_model, model)
        self.assertIsNone(passed_vae)


if __name__ == "__main__":
    unittest.main()
