"""File ownership and migration tests; no model loads or network traffic."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from .. import qwen21_assets as assets
from ..ltx25_community import readable_destination as ltx_destination


class PortableTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.library = self.root / "packages"
        self.library.mkdir()
        self.source = self.root / "originals"
        for name in ("text_encoder/model.safetensors", "processor/tokenizer.json",
                     "vae/diffusion_pytorch_model.safetensors", "scheduler/scheduler_config.json",
                     "model_index.json", "LICENSE", "transformer/config.json"):
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
        # A source symlink must become an independent normal file.
        self.encoder = self.root / "encoder.safetensors"
        self.encoder.write_bytes(b"encoder")
        (self.source / "text_encoder/extra.safetensors").symlink_to(self.encoder)
        self.checkpoint = self.root / "community.safetensors"
        self.checkpoint.write_bytes(b"checkpoint weights")
        self.patches = [
            mock.patch.object(assets, "roots", return_value=[self.library]),
            mock.patch.object(assets, "inspect_checkpoint", side_effect=self.inspect),
            mock.patch.object(assets, "_valid_source", side_effect=lambda p: Path(p).resolve()),
            mock.patch.object(assets, "ensure_shared_companions", return_value=(self.source, self.source)),
            mock.patch.object(assets, "_build_shared_package", side_effect=assets._build_package),
            mock.patch.object(assets, "ensure_companions", return_value=self.source),
        ]
        for patch in self.patches:
            patch.start()
            self.addCleanup(patch.stop)

    def inspect(self, path):
        path = Path(path).resolve(strict=True)
        st = path.stat()
        return {"path": str(path), "file_identity": [str(path), st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino],
                "header_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "tensor_count": 297, "native_targets": 297, "dtypes": ["BF16"]}

    def build(self):
        return Path(assets.prepare_checkpoint(self.checkpoint, self.library)[0]["model_path"])

    def test_delete_originals_move_package_and_load_offline(self):
        package = self.build()
        self.assertEqual(package.name, "community.sdmlx")
        self.assertFalse(any(p.is_symlink() for p in package.rglob("*")))
        self.assertNotEqual(self.encoder.stat().st_ino, (package / "text_encoder/extra.safetensors").stat().st_ino)
        self.checkpoint.unlink()
        self.encoder.unlink()
        shutil.rmtree(self.source)
        nested = self.library / "sorted"
        nested.mkdir()
        moved = package.rename(nested / "renamed.sdmlx")
        model, clip, vae = assets.package_handles(moved)
        for handle in (model, clip, vae):
            self.assertEqual(Path(handle["source"]), moved.resolve())
        self.assertEqual(Path(model["transformer_checkpoint"]["path"]).read_bytes(), b"checkpoint weights")
        manifest = json.loads((moved / "manifest.json").read_text())
        self.assertEqual(manifest["source"], ".")
        self.assertEqual(manifest["transformer_checkpoint"]["path"], "transformer/model.safetensors")

    def test_modifying_original_does_not_change_package(self):
        package = self.build()
        self.encoder.write_bytes(b"changed")
        self.assertEqual((package / "text_encoder/extra.safetensors").read_bytes(), b"encoder")

    def test_clone_package_needs_reserve_not_total_logical_bytes(self):
        from .. import package_files
        from types import SimpleNamespace
        with mock.patch.object(package_files.sys, "platform", "darwin"), \
                mock.patch.object(package_files, "_clone_file", side_effect=shutil.copy2), \
                mock.patch.object(shutil, "disk_usage", return_value=SimpleNamespace(free=2 * 1024**3 + 1)):
            package = self.build()
        self.assertTrue((package / "manifest.json").is_file())

    def test_copy_fallback_space_failure_leaves_no_package(self):
        from .. import package_files
        from types import SimpleNamespace
        with mock.patch.object(package_files.sys, "platform", "darwin"), \
                mock.patch.object(package_files, "_clone_file", side_effect=OSError("unsupported")), \
                mock.patch.object(shutil, "disk_usage", return_value=SimpleNamespace(free=2 * 1024**3 + 1)), \
                self.assertRaisesRegex(RuntimeError, "insufficient"):
            self.build()
        self.assertFalse(list(self.library.glob("*.sdmlx")))
        self.assertFalse(list(self.library.glob(".qwen21-package-*")))

    def test_public_loader_uses_package_after_originals_deleted(self):
        from .. import nodes
        package = self.build()
        self.checkpoint.unlink()
        self.encoder.unlink()
        shutil.rmtree(self.source)
        model, clip, vae = nodes.load_sdmlx_package(package)
        self.assertEqual(Path(model["source"]), package.resolve())
        self.assertEqual(clip["source"], vae["source"])

    def test_managed_clip_reuses_portable_source_without_download(self):
        package = self.build()
        self.checkpoint.unlink()
        self.encoder.unlink()
        shutil.rmtree(self.source)
        self.patches[-1].stop()  # Exercise real ensure_companions discovery.
        with mock.patch.object(assets, "_download") as download:
            self.assertEqual(assets.ensure_companions(self.library), package.resolve())
            download.assert_not_called()

    def test_migrate_preserves_legacy_and_sorted_parent(self):
        parent = self.library / "sorted"
        legacy = parent / "community-qwen21-012345abcdef.sdmlx"
        legacy.mkdir(parents=True)
        saved = {"package_format": assets.LEGACY_FORMAT, "base_model_family": assets.FAMILY,
                 "source": str(self.source), "transformer_checkpoint": self.inspect(self.checkpoint)}
        (legacy / "manifest.json").write_text(json.dumps(saved))
        package = self.build()
        self.assertEqual(package, parent / "community.sdmlx")
        self.assertEqual(json.loads((legacy / "manifest.json").read_text()), saved)
        self.assertEqual(self.build(), package)
        self.checkpoint.unlink()
        shutil.rmtree(self.source)
        self.assertEqual(Path(assets.load_package(legacy)[0]["model_path"]), package)

    def test_failed_copy_does_not_publish_or_damage_sources(self):
        with mock.patch.object(assets, "_clone_copy", side_effect=OSError("disk error")):
            with self.assertRaises(OSError):
                self.build()
        self.assertTrue(self.checkpoint.exists())
        self.assertEqual([p for p in self.library.iterdir() if p.name != ".qwen21-packages.lock"], [])

    def test_truncated_package_rejected(self):
        package = self.build()
        (package / "transformer/model.safetensors").write_bytes(b"short")
        with self.assertRaisesRegex(ValueError, "changed"):
            assets.package_handles(package)

    def test_external_link_rejected_even_if_contents_match(self):
        package = self.build()
        weight = package / "transformer/model.safetensors"
        weight.unlink()
        weight.symlink_to(self.checkpoint)
        with self.assertRaisesRegex(ValueError, "external"):
            assets.package_handles(package)

    def test_hardlink_rejected_even_if_contents_match(self):
        package = self.build()
        weight = package / "transformer/model.safetensors"
        weight.unlink()
        os.link(self.checkpoint, weight)
        with self.assertRaisesRegex(ValueError, "independent"):
            assets.package_handles(package)

    def test_missing_inventory_entry_rejected(self):
        package = self.build()
        manifest = json.loads((package / "manifest.json").read_text())
        del manifest["files"]["text_encoder/extra.safetensors"]
        with self.assertRaisesRegex(ValueError, "inventory"):
            assets.package_handles(package, manifest)

    def test_disk_reserve_checked_before_copy(self):
        from types import SimpleNamespace
        with mock.patch.object(assets.shutil, "disk_usage", return_value=SimpleNamespace(free=0)), \
                mock.patch.object(assets, "_clone_copy") as copy:
            with self.assertRaisesRegex(RuntimeError, "insufficient"):
                self.build()
            copy.assert_not_called()

    def test_path_traversal_rejected(self):
        package = self.build()
        manifest = json.loads((package / "manifest.json").read_text())
        manifest["files"]["../community.safetensors"] = 1
        with self.assertRaisesRegex(ValueError, "Non-local"):
            assets.package_handles(package, manifest)

    def test_name_collision_uses_number_without_overwriting(self):
        occupied = self.library / "community.sdmlx"
        occupied.mkdir()
        (occupied / "keep").write_text("user data")
        self.assertEqual(self.build().name, "community-2.sdmlx")
        self.assertEqual((occupied / "keep").read_text(), "user data")

    def test_ltx_readable_name_and_collision(self):
        first = ltx_destination(self.library, "redgraft.safetensors")
        self.assertEqual(first.name, "redgraft-mlx-q8.sdmlx")
        first.mkdir()
        self.assertEqual(ltx_destination(self.library, "redgraft.safetensors").name, "redgraft-mlx-q8-2.sdmlx")


if __name__ == "__main__":
    unittest.main()
