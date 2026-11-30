import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from .. import ltx25_community as community, ltx25_lab as lab, ltx25_redgraft as profile
from ..ltx25_convert_worker import TensorWriter


class CommunityTests(unittest.TestCase):
    def test_content_identity_survives_move_and_rename(self):
        identity = dict(source_content_digest="abc", source_size=123, source_path="/a", source_name="old")
        moved = dict(identity, source_path="/b", source_name="new")
        self.assertEqual(community.identity_key(identity), community.identity_key(moved))
        self.assertNotEqual(community.identity_key(identity), community.identity_key(dict(moved, source_size=124)))

    def test_auto_never_guesses_redgraft_from_filename(self):
        from ..ltx2_conversion import safetensors_io
        with patch.object(safetensors_io,'read_header',return_value=SimpleNamespace(metadata={'model_version':'2.5.0'})):
            self.assertEqual(community.resolve_source_profile('redgraft.safetensors','auto'),community.WORKFLOW_PROFILE)

    def test_auto_uses_declared_recipe_only_and_keeps_legacy_override(self):
        from ..ltx2_conversion import safetensors_io
        for metadata in ({'model_version':'2.5.0','sampling_profile':community.PROFILE},
                         {'model_version':'2.5.0','profile':community.PROFILE,'sdmlx_profile':community.PROFILE}):
            with patch.object(safetensors_io,'read_header',return_value=SimpleNamespace(metadata=metadata)):
                self.assertEqual(community.resolve_source_profile('any-name.safetensors','auto'),community.PROFILE)
        for metadata in ({'model_version':'2.5.0','profile':'native_distilled'},
                         {'model_version':'2.5.0','profile':community.PROFILE,'sampling_profile':'other'}):
            with patch.object(safetensors_io,'read_header',return_value=SimpleNamespace(metadata=metadata)):
                self.assertEqual(community.resolve_source_profile('redgraft.safetensors','auto'),community.WORKFLOW_PROFILE)
        with patch.object(safetensors_io,'read_header',return_value=SimpleNamespace(metadata={'model_version':'2.3.0'})):
            with self.assertRaisesRegex(ValueError,'model_version'):
                community.resolve_source_profile('redgraft.safetensors','auto')
        with patch.object(safetensors_io,'read_header',side_effect=AssertionError('legacy admission unchanged')):
            self.assertEqual(community.resolve_source_profile('legacy',community.SELECTION),community.PROFILE)
        with self.assertRaisesRegex(ValueError,'Unsupported'):
            community.resolve_source_profile('legacy','unknown')

    def test_auto_reuses_existing_validated_package_without_source_profile(self):
        from ..ltx2_conversion import safetensors_io
        with tempfile.TemporaryDirectory() as temp:
            package=Path(temp)/'renamed.sdmlx';package.mkdir()
            identity={'source_content_digest':'known-content','source_size':123}
            (package/'manifest.json').write_text(json.dumps(dict(package_format=community.FORMAT,
                source_identity=identity,profile=community.PROFILE,recipe=community.RECIPE)))
            with patch.object(community,'inspect_package',return_value=package) as inspect, \
                 patch.object(safetensors_io,'read_header',side_effect=AssertionError('cache is authoritative')):
                self.assertEqual(community.prepare('moved.safetensors',temp,'auto',identity),package)
            inspect.assert_called_once_with(package.resolve())

    def test_auto_does_not_bypass_validation_of_an_existing_package(self):
        with tempfile.TemporaryDirectory() as temp:
            package=Path(temp)/'invalid.sdmlx';package.mkdir()
            identity={'source_content_digest':'known-content','source_size':123}
            (package/'manifest.json').write_text(json.dumps(dict(package_format=community.FORMAT,
                source_identity=identity,profile=community.PROFILE,recipe=community.RECIPE)))
            with patch.object(community,'inspect_package',side_effect=ValueError('invalid inventory')):
                with self.assertRaisesRegex(ValueError,'invalid inventory'):
                    community.prepare('source.safetensors',temp,'auto',identity)

    def test_format_is_distinct_from_native(self):
        self.assertNotEqual(community.FORMAT, lab.PACKAGE_FORMAT)
        self.assertTrue(lab.is_package({"package_format": community.FORMAT}))
        self.assertFalse(lab.is_package({"package_format": "unknown"}))

    def test_invalid_community_does_not_pass_as_native(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "manifest.json").write_text(json.dumps({"package_format": community.FORMAT}))
            with self.assertRaisesRegex(ValueError, "community package contract"):
                lab.inspect_package(temp)

    def test_writer_roundtrip_all_target_dtypes(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("Requires MLX")
        import numpy as np
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tiny.safetensors"
            writer = TensorWriter(path)
            expected = {}
            for dtype in (mx.float32, mx.float16, mx.bfloat16, mx.uint32):
                value = mx.arange(256).reshape(4, 64).astype(dtype)
                key = str(dtype)
                writer.add(key, value)
                expected[key] = value
            writer.close()
            actual = mx.load(str(path))
            for key, value in expected.items():
                self.assertEqual(actual[key].dtype, value.dtype)
                np.testing.assert_array_equal(np.asarray(actual[key].astype(mx.float32)), np.asarray(value.astype(mx.float32)))

    def test_reference_adapter_is_instance_local(self):
        from types import FunctionType
        calls = []
        def state(**kwargs):
            calls.append(kwargs)
            return kwargs
        def stage2(self):
            return create_noised_state(seed=44, sigma=LTX_2_5_STAGE_2_DISTILLED_SIGMAS[0])
        scope = dict(stage2.__globals__, create_noised_state=state,
                     LTX_2_5_DISTILLED_SIGMAS=list(profile.STAGE1),
                     LTX_2_5_STAGE_2_DISTILLED_SIGMAS=[.909375, .725, .421875, 0],
                     ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET=20000)
        class Fake:
            _stage2 = FunctionType(stage2.__code__, scope)
            def _run_denoise_loop(self, **kwargs):
                return kwargs
        first, untouched = Fake(), Fake()
        profile.configure(first)
        self.assertEqual(first._stage2(), {"seed": 42, "sigma": .85})
        self.assertEqual(untouched._stage2(), {"seed": 44, "sigma": .909375})
        result = first._run_denoise_loop(noise_seed_offset=20000, sigmas=profile.STAGE2, ancestral=True)
        self.assertFalse(result["ancestral"])
        self.assertFalse(first._run_denoise_loop(noise_seed_offset=10000, sigmas=profile.STAGE1, ancestral=True)["ancestral"])
        self.assertTrue(untouched._run_denoise_loop(noise_seed_offset=10000, sigmas=profile.STAGE1, ancestral=True)["ancestral"])
        self.assertEqual(scope["LTX_2_5_STAGE_2_DISTILLED_SIGMAS"][0], .909375)
