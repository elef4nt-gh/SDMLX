import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from .. import nodes, qwen21_assets as assets


class SharedPackageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.library = self.root / 'SDMLX'
        self.library.mkdir()
        self.vae_library = self.root / 'vae'
        self.vae_library.mkdir()
        self.donor = self.root / 'donor'
        for name in ('text_encoder/model.safetensors', 'processor/tokenizer.json',
                     'vae/config.json', 'vae/diffusion_pytorch_model.safetensors',
                     'scheduler/scheduler_config.json', 'model_index.json', 'LICENSE'):
            path = self.donor / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
        self.checkpoint = self.root / 'community.safetensors'
        self.checkpoint.write_bytes(b'independent checkpoint')
        patches = [
            mock.patch.object(nodes, 'cache_dir', return_value=str(self.library)),
            mock.patch.object(assets, 'roots', side_effect=lambda key: [self.vae_library] if key == 'vae' else [self.library]),
            mock.patch.object(assets, 'inspect_checkpoint', side_effect=self.inspect),
            mock.patch.object(assets, 'validate_source', side_effect=self.validate_source),
            mock.patch.object(assets, 'validate_encoder_source', side_effect=self.validate_encoder),
            mock.patch.object(assets, 'find_companions', return_value=self.donor),
            mock.patch.object(assets, '_download', side_effect=AssertionError('unexpected download')),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def inspect(self, path):
        path = Path(path).resolve(strict=True)
        st = path.stat()
        return {'path': str(path), 'file_identity': [str(path), st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino],
                'header_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'tensor_count': 297, 'native_targets': 297, 'dtypes': ['BF16']}

    def validate_encoder(self, root):
        root = Path(root).resolve()
        for name in ('text_encoder/model.safetensors', 'processor/tokenizer.json'):
            if not (root / name).is_file():
                raise ValueError('missing encoder')
        return root, 1

    def validate_source(self, root, **kwargs):
        root = Path(root).resolve()
        self.validate_encoder(root)
        for name in ('vae/config.json', 'vae/diffusion_pytorch_model.safetensors',
                     'scheduler/scheduler_config.json', 'model_index.json'):
            if not (root / name).is_file():
                raise ValueError('missing component')
        return root, {}

    def test_new_package_uses_shared_components_after_originals_removed(self):
        model, clip, vae = assets.prepare_checkpoint(self.checkpoint, self.library)
        package = Path(model['model_path'])
        manifest = json.loads((package / 'manifest.json').read_text())
        self.assertEqual(manifest['package_format'], assets.SHARED_FORMAT)
        self.assertEqual(set(manifest['files']), {'transformer/model.safetensors'})
        self.assertFalse((package / 'text_encoder').exists())
        self.assertFalse((package / 'vae').exists())
        self.assertEqual(Path(clip['source']), assets.shared_encoder_path(self.library).resolve())
        self.assertEqual(Path(vae['source']), Path(model['source']))
        self.checkpoint.unlink()
        shutil.rmtree(self.donor)
        with mock.patch.object(assets, 'find_companions', side_effect=AssertionError('old donor used')):
            loaded, loaded_clip, loaded_vae = nodes.load_sdmlx_package(package)
        self.assertEqual(Path(loaded['transformer_checkpoint']['path']).read_bytes(), b'independent checkpoint')
        self.assertEqual(loaded_clip['source'], clip['source'])
        self.assertEqual(loaded_vae['source'], vae['source'])

    def test_existing_shared_assets_reused_and_missing_fails_without_overwrite(self):
        source, encoder = assets.ensure_shared_companions(self.library)
        with mock.patch.object(assets, 'find_companions', side_effect=AssertionError('unexpected donor')):
            self.assertEqual(assets.ensure_shared_companions(self.library), (source, encoder))
            (source / 'vae/config.json').unlink()
            with self.assertRaisesRegex(ValueError, 'incomplete|invalid'):
                assets.ensure_shared_companions(self.library)

    def test_occupied_shared_vae_is_not_overwritten(self):
        target = self.vae_library / f'Qwen-Image-2.1-HF-{assets.REVISION[:12]}'
        target.mkdir()
        (target / 'keep').write_text('user data')
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            assets.ensure_shared_companions(self.library)
        self.assertEqual((target / 'keep').read_text(), 'user data')

    def test_existing_matching_v2_still_reused(self):
        descriptor = self.inspect(self.checkpoint)
        existing = self.library / 'old.sdmlx'
        existing.mkdir()
        (existing / 'manifest.json').write_text(json.dumps({'package_format': assets.FORMAT,
            'provenance': {'transformer_checkpoint': descriptor}}))
        with mock.patch.object(assets, 'package_handles', return_value=('model', 'clip', 'vae')), \
             mock.patch.object(assets, 'ensure_shared_companions', side_effect=AssertionError('should reuse')):
            self.assertEqual(assets.prepare_checkpoint(self.checkpoint, self.library), ('model', 'clip', 'vae'))

    def test_two_new_checkpoints_share_encoder_and_vae(self):
        first, clip, vae = assets.prepare_checkpoint(self.checkpoint, self.library)
        self.assertEqual(assets.prepare_checkpoint(self.checkpoint, self.library)[0]['model_path'], first['model_path'])
        second = self.root / 'second.safetensors'
        second.write_bytes(b'different checkpoint')
        model2, clip2, vae2 = assets.prepare_checkpoint(second, self.library)
        self.assertNotEqual(first['model_path'], model2['model_path'])
        self.assertEqual(clip['source'], clip2['source'])
        self.assertEqual(vae['source'], vae2['source'])
        for model in (first, model2):
            self.assertFalse((Path(model['model_path']) / 'text_encoder').exists())

    def test_v3_rejects_changed_payload_and_external_link(self):
        model, _, _ = assets.prepare_checkpoint(self.checkpoint, self.library)
        package = Path(model['model_path'])
        payload = package / 'transformer/model.safetensors'
        payload.unlink()
        payload.symlink_to(self.checkpoint)
        with self.assertRaisesRegex(ValueError, 'external'):
            assets.package_handles(package)

    def test_v3_does_not_overwrite_occupied_package(self):
        occupied = self.library / 'community.sdmlx'
        occupied.mkdir()
        (occupied / 'keep').write_text('user data')
        model, _, _ = assets.prepare_checkpoint(self.checkpoint, self.library)
        self.assertEqual(Path(model['model_path']).name, 'community-2.sdmlx')
        self.assertEqual((occupied / 'keep').read_text(), 'user data')

    def test_shared_vae_symlink_cannot_depend_on_donor(self):
        target = self.vae_library / f'Qwen-Image-2.1-HF-{assets.REVISION[:12]}'
        target.mkdir()
        (target / 'vae').symlink_to(self.donor / 'vae', target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'must not link'):
            assets.ensure_shared_companions(self.library)
        self.assertTrue((self.donor / 'vae/config.json').exists())

    def test_fresh_install_never_downloads_automatically(self):
        with mock.patch.object(assets, 'find_companions', return_value=None), \
             mock.patch.object(assets, '_download') as fetch:
            with self.assertRaisesRegex(FileNotFoundError, 'qwen3vl_8b_bf16'):
                assets.prepare_checkpoint(self.checkpoint, self.library)
            fetch.assert_not_called()

    def test_shared_components_discovered_in_other_registered_sdmlx_root(self):
        other = self.root / 'other-sdmlx'
        other.mkdir()
        assets.adopt_encoder(self.donor, other)
        with mock.patch.object(assets, 'roots', side_effect=lambda key:
                [self.vae_library] if key == 'vae' else [self.library, other]):
            source, encoder = assets.ensure_shared_companions(self.library)
            self.assertEqual(encoder, assets.shared_encoder_path(other).resolve())
            self.assertTrue(source.is_relative_to(other.resolve()))
            self.assertEqual(assets.ensure_shared_companions(self.library), (source, encoder))
            self.assertFalse(assets.shared_encoder_path(self.library).exists())
