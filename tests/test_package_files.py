"""Tiny filesystem probes, never load model weights."""
from pathlib import Path
from types import SimpleNamespace
import shutil
import sys
import tempfile
import unittest
from unittest import mock

from .. import package_files as files


class PackageFilesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.write_bytes(b"original payload" * 100)
        self.target = self.root / "target"

    def fake_clone(self, source, target):
        shutil.copy2(source, target)

    def test_clone_not_rejected_by_full_logical_size(self):
        with mock.patch.object(files.sys, "platform", "darwin"), \
                mock.patch.object(files, "_clone_file", side_effect=self.fake_clone), \
                mock.patch.object(files.shutil, "disk_usage", return_value=SimpleNamespace(free=101)):
            self.assertEqual(files.clone_or_copy(self.source, self.target, reserve_bytes=100), "apfs_clone")
        self.source.write_bytes(b"modified")
        self.source.unlink()
        self.assertEqual(self.target.read_bytes(), b"original payload" * 100)
        self.assertEqual(self.target.stat().st_nlink, 1)

    def test_fallback_requires_payload_space_and_preserves_target(self):
        self.target.write_bytes(b"previous valid file")
        with mock.patch.object(files.sys, "platform", "darwin"), \
                mock.patch.object(files, "_clone_file", side_effect=OSError("unsupported")), \
                mock.patch.object(files.shutil, "disk_usage", return_value=SimpleNamespace(free=101)), \
                self.assertRaisesRegex(RuntimeError, "insufficient"):
            files.clone_or_copy(self.source, self.target, reserve_bytes=100, overwrite=True)
        self.assertEqual(self.target.read_bytes(), b"previous valid file")
        self.assertFalse(list(self.root.glob(".sdmlx-copy-*")))

    def test_failed_clone_partial_file_removed_before_copy(self):
        def fail(source, target):
            Path(target).write_bytes(b"partial")
            raise OSError("unsupported")
        with mock.patch.object(files.sys, "platform", "darwin"), \
                mock.patch.object(files, "_clone_file", side_effect=fail):
            self.assertEqual(files.clone_or_copy(self.source, self.target), "copy")
        self.assertEqual(self.target.read_bytes(), self.source.read_bytes())

    def test_copy_failure_not_published(self):
        with mock.patch.object(files.sys, "platform", "other"), \
                mock.patch.object(files.shutil, "copy2", side_effect=OSError("disk full")), \
                self.assertRaises(OSError):
            files.clone_or_copy(self.source, self.target)
        self.assertFalse(self.target.exists())
        self.assertFalse(list(self.root.glob(".sdmlx-copy-*")))

    def test_source_change_rejected(self):
        def mutate(source, target):
            shutil.copy2(source, target)
            self.source.write_bytes(b"changed")
        with mock.patch.object(files.sys, "platform", "darwin"), \
                mock.patch.object(files, "_clone_file", side_effect=mutate), \
                self.assertRaisesRegex(ValueError, "Source changed"):
            files.clone_or_copy(self.source, self.target)
        self.assertFalse(self.target.exists())

    def test_tree_dereferences_links_and_rejects_cycles(self):
        tree = self.root / "tree"
        tree.mkdir()
        (tree / "linked").symlink_to(self.source)
        files.clone_or_copy_tree(tree, self.target)
        self.source.unlink()
        self.assertFalse((self.target / "linked").is_symlink())
        self.assertEqual((self.target / "linked").stat().st_nlink, 1)
        (tree / "linked").unlink()
        (tree / "cycle").symlink_to(tree, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "Cyclic"):
            files.clone_or_copy_tree(tree, self.root / "rejected")
        self.assertFalse((self.root / "rejected").exists())

    def test_same_file_and_accidental_overwrite_rejected(self):
        with self.assertRaises(ValueError):
            files.clone_or_copy(self.source, self.source, overwrite=True)
        self.target.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            files.clone_or_copy(self.source, self.target)

    def test_suite_existing_copy_routes_use_shared_helper(self):
        from .. import nodes, flux2_nodes
        with mock.patch.object(files, "clone_or_copy", return_value="apfs_clone") as copy:
            self.assertEqual(nodes.clone_or_copy_file(self.source, self.target), "apfs_clone")
            self.assertEqual(flux2_nodes._flux2_clone_or_copy(self.source, self.target), "apfs_clone")
            self.assertEqual(copy.call_count, 2)
        tree = self.root / "directory"
        tree.mkdir()
        with mock.patch.object(files, "clone_or_copy_tree", return_value="apfs_clone") as copy:
            self.assertEqual(flux2_nodes._flux2_copy_dir_into_package(tree, self.target), "apfs_clone")
            copy.assert_called_once_with(tree.resolve(), self.target)

    @unittest.skipUnless(sys.platform == "darwin", "macOS clone integration")
    def test_actual_apfs_clone_independent(self):
        self.assertEqual(files.clone_or_copy(self.source, self.target), "apfs_clone")
        self.source.write_bytes(b"modified")
        self.source.unlink()
        self.assertEqual(self.target.read_bytes(), b"original payload" * 100)


if __name__ == "__main__":
    unittest.main()
