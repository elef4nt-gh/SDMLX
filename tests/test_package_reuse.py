"""Bounded file-content/storage gates, no model, server or dependency changes."""
from pathlib import Path
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

from .. import package_files as files
from .. import package_reuse as reuse


class PackageReuseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.root = self.base / 'models/SDMLX'
        self.root.mkdir(parents=True)
        self.data = bytes(range(256)) * 8192
        self.donor = self.root / 'Existing.sdmlx/encoder.safetensors'
        self.donor.parent.mkdir()
        self.donor.write_bytes(self.data)
        self.fresh = self.root / '.conversion-stage/payload/renamed.bin'
        self.fresh.parent.mkdir(parents=True)
        self.fresh.write_bytes(self.data)

    def test_full_content_not_filename_authorizes_reuse(self):
        path, identity = reuse.find_identical_file(self.fresh, self.fresh)
        self.assertEqual(path, self.donor)
        self.assertEqual(identity, reuse.file_identity(self.donor))

    @unittest.skipUnless(sys.platform == 'darwin', 'APFS fixture')
    def test_new_serialized_file_reused_and_independent_on_source_delete(self):
        old_inode = self.fresh.stat().st_ino
        old_mtime = self.fresh.stat().st_mtime_ns
        self.assertTrue(reuse.reuse_identical_file(self.fresh))
        self.assertNotEqual(self.fresh.stat().st_ino, old_inode)
        self.assertNotEqual(self.fresh.stat().st_ino, self.donor.stat().st_ino)
        self.assertEqual(self.fresh.stat().st_nlink, 1)
        self.assertFalse(self.fresh.is_symlink())
        self.assertEqual(self.fresh.stat().st_mtime_ns, old_mtime)
        self.donor.write_bytes(b'changed donor')
        self.donor.unlink()
        self.assertEqual(self.fresh.read_bytes(), self.data)

    def test_equal_size_and_samples_are_not_equality(self):
        with self.fresh.open('r+b') as stream:
            stream.seek(200000);stream.write(b'changed')
        self.assertEqual(reuse._sample(self.fresh, len(self.data)), reuse._sample(self.donor, len(self.data)))
        self.assertIsNone(reuse.find_identical_file(self.fresh, self.fresh))
        self.assertFalse(reuse.reuse_identical_file(self.fresh))

    def test_full_hash_rechecks_modified_file(self):
        before = reuse.file_digest(self.donor)
        self.donor.write_bytes(b'X' * len(self.data))
        self.assertNotEqual(before, reuse.file_digest(self.donor))

    @unittest.skipUnless(sys.platform == 'darwin', 'APFS fixture')
    def test_copy_fallback_reuses_verified_destination_volume_file(self):
        source = self.base / 'source-on-other-volume'
        source.write_bytes(self.data)
        os.utime(source, ns=(1700000000000000000, 1700000000000000000))
        target = self.root / '.new-package/payload/text.bin'
        target.parent.mkdir(parents=True)
        original = files._clone_file
        def clone(src, dst):
            if Path(src) == source:
                raise OSError('simulated cross-volume clone failure')
            return original(src, dst)
        with mock.patch.object(files, '_clone_file', side_effect=clone), \
                mock.patch.object(files.shutil, 'copy2', side_effect=AssertionError('unnecessary full copy')):
            self.assertEqual(files.clone_or_copy(source, target), 'apfs_clone')
        self.assertEqual(target.read_bytes(), self.data)
        self.assertEqual(target.stat().st_mtime_ns, source.stat().st_mtime_ns)
        self.assertEqual(target.stat().st_nlink, 1)

    def test_non_darwin_preserves_independent_serialized_file(self):
        with mock.patch.object(reuse, 'sys', platform='linux'), \
                mock.patch.object(files, '_clone_file') as clone:
            original = self.fresh.read_bytes()
            self.assertFalse(reuse.reuse_identical_file(self.fresh))
            self.assertEqual(self.fresh.read_bytes(), original)
            clone.assert_not_called()

    @unittest.skipUnless(sys.platform == 'darwin', 'Requires the Darwin clone path')
    def test_donor_change_during_clone_does_not_publish(self):
        original = self.fresh.read_bytes()
        def mutate(src, dst):
            Path(src).write_bytes(b'changed')
            shutil.copy2(src, dst)
        with mock.patch.object(files, '_clone_file', side_effect=mutate), \
                self.assertRaisesRegex(ValueError, 'changed before reuse'):
            reuse.reuse_identical_file(self.fresh)
        self.assertEqual(self.fresh.read_bytes(), original)

    def test_unavailable_clone_keeps_serialized_file(self):
        with mock.patch.object(files, '_clone_file', side_effect=OSError('no APFS')):
            self.assertFalse(reuse.reuse_identical_file(self.fresh))
        self.assertEqual(self.fresh.read_bytes(), self.data)

    def test_scope_is_bounded_and_partial_stages_are_not_donors(self):
        other = self.base / 'unrelated/target'
        other.parent.mkdir()
        self.assertEqual(reuse.library_roots(other), ())
        self.assertIsNone(reuse.find_identical_file(self.fresh, other))
        self.donor.unlink()
        hidden = self.root / '.unfinished/partial'
        hidden.parent.mkdir();hidden.write_bytes(self.data)
        self.assertIsNone(reuse.find_identical_file(self.fresh, self.fresh))

    def test_identical_bytes_in_registered_companion_library_are_discovered(self):
        self.donor.unlink()
        library = self.root.parent / 'text_encoders/nested/model.safetensors'
        library.parent.mkdir(parents=True);library.write_bytes(self.data)
        self.assertEqual(reuse.find_identical_file(self.fresh, self.fresh)[0], library)

    def test_published_files_are_not_rewritten_by_candidate_search(self):
        before = reuse.file_identity(self.donor)
        reuse.find_identical_file(self.fresh, self.fresh)
        self.assertEqual(reuse.file_identity(self.donor), before)


class ConversionReuseTests(unittest.TestCase):
    def test_ltx23_real_serialization_keeps_bytes_and_reuses_second_connector(self):
        import numpy as np
        from types import SimpleNamespace
        from ..ltx2_conversion.converter import _convert_component, ConversionStats
        from ..ltx2_conversion.sources import SourceTensor
        values = np.arange(256 * 2048, dtype=np.float32).reshape(256, 2048)
        source = SimpleNamespace(read_dense=lambda tensor: values, is_quantized=lambda tensor: False)
        tensor = SourceTensor('model.diffusion_model.video_embeddings_connector.learnable_registers',
                              values.shape, 'F32', 'connector', 'tiny fixture', None)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'models/SDMLX/LTX-2.3'
            outputs = [root / 'first.sdmlx', root / 'second.sdmlx']
            for output in outputs:
                output.mkdir(parents=True)
                self.assertEqual(_convert_component(source, 'connector', [tensor], output,
                    variant='dev', target='q8', group_size=64, shared_stats={}, stats=ConversionStats()), 1)
            left, right = [output / 'connector.safetensors' for output in outputs]
            self.assertEqual(left.read_bytes(), right.read_bytes())
            self.assertNotEqual(left.stat().st_ino, right.stat().st_ino)
            self.assertEqual(right.stat().st_nlink, 1)
            if sys.platform == 'darwin':
                self._assert_shared(left, right)

    def test_sdxl_real_array_serialization_reuses_exact_bytes(self):
        import numpy as np
        from .. import nodes
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'SDMLX/SDXL'
            arrays = {'vae.test': np.arange(524288, dtype=np.float32)}
            paths = []
            for name in ('first.sdmlx', 'second.sdmlx'):
                parent = root / name;parent.mkdir(parents=True)
                paths.append(Path(nodes.save_arrays_file(str(parent / 'vae'), arrays)))
            self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())
            self.assertNotEqual(paths[0].stat().st_ino, paths[1].stat().st_ino)
            if sys.platform == 'darwin':
                self._assert_shared(*paths)

    def test_ltx25_private_worker_uses_verified_shared_copy_helper(self):
        from .. import ltx25_convert_worker as worker
        with mock.patch.object(worker, 'support', return_value=files) as support, \
                mock.patch.object(files, 'clone_or_copy', return_value='apfs_clone') as clone:
            self.assertEqual(worker.clone_copy('source', 'target'), 'apfs_clone')
            support.assert_called_once_with('package_files')
            clone.assert_called_once_with('source', 'target')

    def _assert_shared(self, left, right):
        import fcntl
        import struct
        def physical(path):
            with path.open('rb') as stream:
                return fcntl.fcntl(stream.fileno(), 65, struct.pack('<Iqq', 0, path.stat().st_size, 0))
        self.assertEqual(physical(left), physical(right))


if __name__ == '__main__':
    unittest.main(verbosity=2)
