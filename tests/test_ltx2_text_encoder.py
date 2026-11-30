from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from .release_scope import RELEASE_030
from .. import ltx2_text_encoder, nodes


def _write_fake_gemma_payload(root: Path) -> dict[str, int]:
    root.mkdir(parents=True, exist_ok=True)
    payloads = {
        "README.md": b"Gemma test payload\n",
        "added_tokens.json": b"{}\n",
        "chat_template.json": b"{}\n",
        "config.json": json.dumps(
            {
                "architectures": ["Gemma3ForConditionalGeneration"],
                "model_type": "gemma3",
                "quantization": {"bits": 4, "group_size": 64},
                "text_config": {
                    "hidden_size": 3840,
                    "num_hidden_layers": 48,
                },
            }
        ).encode("utf-8"),
        "generation_config.json": b"{}\n",
        "model-00001-of-00002.safetensors": b"first-shard",
        "model-00002-of-00002.safetensors": b"second-shard",
        "model.safetensors.index.json": json.dumps(
            {
                "weight_map": {
                    "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                    "model.layers.47.self_attn.q_proj.weight": "model-00002-of-00002.safetensors",
                }
            }
        ).encode("utf-8"),
        "preprocessor_config.json": b"{}\n",
        "processor_config.json": b"{}\n",
        "special_tokens_map.json": b"{}\n",
        "tokenizer.json": b"{}\n",
        "tokenizer.model": b"tokenizer-model",
        "tokenizer_config.json": b"{}\n",
    }
    for name, payload in payloads.items():
        (root / name).write_bytes(payload)
    return {name: len(payload) for name, payload in payloads.items()}


def _finish_fake_package(root: Path, sizes: dict[str, int]) -> None:
    with mock.patch.object(ltx2_text_encoder, "LTX2_GEMMA_SOURCE_FILES", sizes):
        ltx2_text_encoder._validate_pinned_payload(root)
        ltx2_text_encoder._write_package_metadata(root)


class LTX2TextEncoderPackageTests(unittest.TestCase):
    def test_upstream_stale_index_is_not_runtime_shard_authority(self):
        with tempfile.TemporaryDirectory() as temp:
            package = Path(temp) / "gemma.sdmlx"
            sizes = _write_fake_gemma_payload(package)
            stale_index = {
                "metadata": {"total_size": 24_374_650_080},
                "weight_map": {
                    f"model.layers.{index}.self_attn.q_proj.weight": (
                        f"model-{index + 1:05d}-of-00005.safetensors"
                    )
                    for index in range(5)
                },
            }
            (package / "model.safetensors.index.json").write_text(
                json.dumps(stale_index),
                encoding="utf-8",
            )
            sizes["model.safetensors.index.json"] = (
                package / "model.safetensors.index.json"
            ).stat().st_size

            with mock.patch.object(ltx2_text_encoder, "LTX2_GEMMA_SOURCE_FILES", sizes):
                ltx2_text_encoder._validate_pinned_payload(package)
                ltx2_text_encoder._write_package_metadata(package)
                contract = ltx2_text_encoder.inspect_ltx2_gemma_text_encoder(package)

        self.assertEqual(
            contract["weight_shards"],
            [
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
            ],
        )

    def test_inspector_accepts_valid_pinned_package(self):
        with tempfile.TemporaryDirectory() as temp:
            package = Path(temp) / "gemma.sdmlx"
            sizes = _write_fake_gemma_payload(package)
            _finish_fake_package(package, sizes)
            with mock.patch.object(ltx2_text_encoder, "LTX2_GEMMA_SOURCE_FILES", sizes):
                contract = ltx2_text_encoder.inspect_ltx2_gemma_text_encoder(package)

        self.assertEqual(contract["architecture"], "gemma3")
        self.assertEqual(contract["quantization"]["bits"], 4)
        self.assertEqual(contract["hidden_layers"], 48)

    def test_inspector_rejects_wrong_quantization(self):
        with tempfile.TemporaryDirectory() as temp:
            package = Path(temp) / "gemma.sdmlx"
            sizes = _write_fake_gemma_payload(package)
            config = json.loads((package / "config.json").read_text(encoding="utf-8"))
            config["quantization"]["bits"] = 8
            (package / "config.json").write_text(json.dumps(config), encoding="utf-8")
            sizes["config.json"] = (package / "config.json").stat().st_size
            with mock.patch.object(ltx2_text_encoder, "LTX2_GEMMA_SOURCE_FILES", sizes):
                with self.assertRaisesRegex(ValueError, "4-bit/group-64"):
                    ltx2_text_encoder._validate_pinned_payload(package)

    def test_recursive_lookup_reuses_moved_package(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "SDMLX"
            package = root / "sorted" / "encoders" / "gemma.sdmlx"
            sizes = _write_fake_gemma_payload(package)
            _finish_fake_package(package, sizes)
            with mock.patch.object(ltx2_text_encoder, "LTX2_GEMMA_SOURCE_FILES", sizes):
                resolved = ltx2_text_encoder.find_ltx2_gemma_text_encoder(root)

        self.assertEqual(resolved, package.resolve())

    @unittest.skipUnless(RELEASE_030, "0.3.0 uses manually placed Gemma sources")
    def test_manual_source_is_required_then_packaged_and_reused(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "models" / "SDMLX"
            source = root.parent / "text_encoders" / "gemma-3-12b-it-4bit"
            def offline(**kwargs):
                self.fail("Gemma provisioning attempted a network download")
            with mock.patch("folder_paths.get_folder_paths", return_value=[]):
                with self.assertRaises(FileNotFoundError) as missing:
                    ltx2_text_encoder.ensure_ltx2_gemma_text_encoder(root, downloader=offline)
                self.assertIn(str(source), str(missing.exception))
                sizes = _write_fake_gemma_payload(source)
                with mock.patch.object(ltx2_text_encoder, "LTX2_GEMMA_SOURCE_FILES", sizes):
                    package = ltx2_text_encoder.ensure_ltx2_gemma_text_encoder(root, downloader=offline)
                    for filename in sizes:
                        self.assertEqual((package / filename).read_bytes(), (source / filename).read_bytes())
                        self.assertFalse((package / filename).samefile(source / filename))
                    source.rename(source.with_name("moved-original"))
                    self.assertEqual(ltx2_text_encoder.ensure_ltx2_gemma_text_encoder(root, downloader=offline), package)

    @unittest.skipIf(RELEASE_030, "Development downloader contract")
    def test_first_use_download_is_atomic_and_reused(self):
        with tempfile.TemporaryDirectory() as temp:
            prototype = Path(temp) / "prototype"
            sizes = _write_fake_gemma_payload(prototype)
            root = Path(temp) / "models" / "SDMLX"
            calls = []

            def downloader(**kwargs):
                calls.append(kwargs)
                target = Path(kwargs["local_dir"])
                _write_fake_gemma_payload(target)
                (target / ".cache" / "huggingface").mkdir(parents=True)

            with mock.patch.object(ltx2_text_encoder, "LTX2_GEMMA_SOURCE_FILES", sizes):
                package = ltx2_text_encoder.ensure_ltx2_gemma_text_encoder(
                    root,
                    downloader=downloader,
                )
                reused = ltx2_text_encoder.ensure_ltx2_gemma_text_encoder(
                    root,
                    downloader=lambda **_kwargs: self.fail("existing package downloaded again"),
                )

            self.assertEqual(package, reused)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["repo_id"], ltx2_text_encoder.LTX2_GEMMA_REPO_ID)
            self.assertEqual(calls[0]["revision"], ltx2_text_encoder.LTX2_GEMMA_REVISION)
            self.assertTrue((package / "manifest.json").is_file())
            self.assertTrue((package / "NOTICE").is_file())
            self.assertFalse((package / ".cache").exists())
            self.assertFalse((package.parent / f".{package.name}.partial").exists())
            self.assertFalse((package.parent / f".{package.name}.download.lock").exists())

    @unittest.skipIf(RELEASE_030, "Development downloader contract")
    def test_failed_download_keeps_only_resumable_partial(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "SDMLX"

            def downloader(**kwargs):
                target = Path(kwargs["local_dir"])
                (target / "partial.bin").write_bytes(b"partial")
                raise OSError("network interrupted")

            with self.assertRaisesRegex(RuntimeError, "resumable partial package"):
                ltx2_text_encoder.ensure_ltx2_gemma_text_encoder(root, downloader=downloader)

            parent = root / ltx2_text_encoder.LTX2_GEMMA_PACKAGE_SUBDIR
            self.assertTrue((parent / f".{ltx2_text_encoder.LTX2_GEMMA_PACKAGE_NAME}.partial").is_dir())
            self.assertFalse((parent / f".{ltx2_text_encoder.LTX2_GEMMA_PACKAGE_NAME}.download.lock").exists())

    def test_existing_lab_directory_is_adopted_without_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "lab" / "gemma-3-12b-it-4bit"
            sizes = _write_fake_gemma_payload(source)
            root = Path(temp) / "models" / "SDMLX"
            with mock.patch.object(ltx2_text_encoder, "LTX2_GEMMA_SOURCE_FILES", sizes):
                package = ltx2_text_encoder.adopt_existing_ltx2_gemma_text_encoder(source, root)
                contract = ltx2_text_encoder.inspect_ltx2_gemma_text_encoder(package)

            self.assertFalse(source.exists())
            self.assertEqual(contract["package_path"], str(package.resolve()))


class LTX2PublicCLIPContractTests(unittest.TestCase):
    def test_clip_loader_keeps_existing_types_and_adds_ltx2(self):
        type_options = nodes.SDMLX_CLIPLoader.INPUT_TYPES()["required"]["type"][0]
        # Other model families may extend the common loader without removing
        # or reordering the established LTX-era choices.
        self.assertEqual(type_options[:3], ["qwen_image", "flux2", "ltx2"])
        self.assertEqual(type_options.count("ltx2"), 1)

    def test_clip_loader_builds_ltx2_handle_from_container(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "SDMLX"
            package = root / ltx2_text_encoder.LTX2_GEMMA_PACKAGE_SUBDIR / ltx2_text_encoder.LTX2_GEMMA_PACKAGE_NAME
            sizes = _write_fake_gemma_payload(package)
            _finish_fake_package(package, sizes)
            with (
                mock.patch.object(ltx2_text_encoder, "LTX2_GEMMA_SOURCE_FILES", sizes),
                mock.patch.object(nodes, "cache_dir", return_value=str(root)),
                mock.patch.object(nodes, "mark_macos_package"),
            ):
                clip, = nodes.SDMLX_CLIPLoader().load_clip(
                    ltx2_text_encoder.LTX2_GEMMA_DISPLAY_NAME,
                    "ltx2",
                )

        self.assertEqual(clip["model_family"], "ltx2")
        self.assertEqual(clip["type"], "ltx2")
        self.assertEqual(clip["gemma_model_id"], str(package.resolve()))

    def test_text_encoder_package_is_not_listed_as_diffusion_package(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "SDMLX"
            package = root / ltx2_text_encoder.LTX2_GEMMA_PACKAGE_SUBDIR / ltx2_text_encoder.LTX2_GEMMA_PACKAGE_NAME
            sizes = _write_fake_gemma_payload(package)
            _finish_fake_package(package, sizes)
            with (
                mock.patch.object(ltx2_text_encoder, "LTX2_GEMMA_SOURCE_FILES", sizes),
                mock.patch.object(nodes, "cache_dir", return_value=str(root)),
                mock.patch.object(nodes, "mark_macos_package"),
            ):
                package_options = nodes.sdmlx_package_options()
                text_options, _mapping = nodes.sdmlx_text_encoder_display_options()

        self.assertNotIn("text_encoders/gemma-3-12b-it-4bit.sdmlx", package_options)
        self.assertIn(ltx2_text_encoder.LTX2_GEMMA_DISPLAY_NAME, text_options)

    def test_generic_text_encode_matches_deferred_ltx_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            package = Path(temp) / "gemma.sdmlx"
            sizes = _write_fake_gemma_payload(package)
            _finish_fake_package(package, sizes)
            with mock.patch.object(ltx2_text_encoder, "LTX2_GEMMA_SOURCE_FILES", sizes):
                clip = ltx2_text_encoder.ltx2_clip_from_text_encoder(package)
                conditioning, = nodes.SDMLX_CLIPTextEncode().encode(clip, "A quiet ocean at dusk")

        self.assertEqual(conditioning["model_family"], "ltx2")
        self.assertEqual(conditioning["type"], "ltx2")
        self.assertEqual(conditioning["text"], "A quiet ocean at dusk")
        self.assertIs(conditioning["clip"], clip)


if __name__ == "__main__":
    unittest.main()
