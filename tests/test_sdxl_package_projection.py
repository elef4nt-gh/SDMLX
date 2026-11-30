import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import load_file, save_file

from .. import nodes


class SDXLPackageProjectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.package = self.root / "old.sdmlx"
        self.package.mkdir()
        self.key = "text_projection.weight"
        self.raw = np.arange(9, dtype=np.float16).reshape(3, 3)
        self.expected = {self.key: self.raw.T, "other": np.array([5], dtype=np.float16)}
        self.digest = nodes.weight_group_digest(self.expected)

    def write_old(self, weights, digest):
        save_file(weights, str(self.package / "clip_g.safetensors"))
        entry = {"storage": "package", "filename": "clip_g.safetensors", "digest": digest}
        (self.package / "manifest.json").write_text(json.dumps({"components": {"clip_g": entry}}))

    def test_old_projection_corrected_only_with_full_checksum(self):
        self.write_old({**self.expected, self.key: self.raw}, self.digest)
        for _ in range(2):
            loaded = nodes.load_cached_weight_group(self.package, "clip_g")
            np.testing.assert_array_equal(loaded[self.key], self.raw.T)
        np.testing.assert_array_equal(load_file(str(self.package / "clip_g.safetensors"))[self.key], self.raw)
        self.write_old({self.key: self.raw, "other": self.expected["other"] + 1}, self.digest)
        with self.assertRaisesRegex(ValueError, "CLIP-G checksum mismatch"):
            nodes.load_cached_weight_group(self.package, "clip_g")

    def test_no_digest_keeps_legacy_layout(self):
        self.write_old({**self.expected, self.key: self.raw}, None)
        loaded = nodes.load_cached_weight_group(self.package, "clip_g")
        np.testing.assert_array_equal(loaded[self.key], self.raw)

    def test_writer_supplies_contiguous_arrays_and_preserves_scalar_shape(self):
        arrays = {**self.expected, "scalar": np.array(1, dtype=np.float16)}
        with patch("safetensors.numpy.save_file", wraps=save_file) as writer:
            path = nodes.save_arrays_file(str(self.root / "component"), arrays)
        passed, _ = writer.call_args.args
        self.assertTrue(passed[self.key].flags.c_contiguous)
        stored = load_file(path)
        for key, value in arrays.items():
            np.testing.assert_array_equal(stored[key], value)

    def test_save_with_legacy_donor_writes_correct_payload(self):
        self.write_old({**self.expected, self.key: self.raw}, self.digest)
        target = self.root / "new.sdmlx"
        target.mkdir()
        with patch.object(nodes, "cache_dir", return_value=str(self.root)):
            entry = nodes.save_package_component(target, "clip_g", self.expected, reuse_existing=True)
        stored = load_file(str(target / entry["filename"]))
        np.testing.assert_array_equal(stored[self.key], self.raw.T)
        self.assertEqual(nodes.weight_group_digest(stored), self.digest)
        np.testing.assert_array_equal(load_file(str(self.package / "clip_g.safetensors"))[self.key], self.raw)

    def test_correct_npz_package(self):
        np.savez(self.package / "clip_g.npz", **self.expected)
        entry = {"storage": "package", "filename": "clip_g.npz", "digest": self.digest}
        (self.package / "manifest.json").write_text(json.dumps({"components": {"clip_g": entry}}))
        loaded = nodes.load_cached_weight_group(self.package, "clip_g")
        np.testing.assert_array_equal(loaded[self.key], self.raw.T)
