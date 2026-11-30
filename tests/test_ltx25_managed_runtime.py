import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from .. import ltx25_lab, ltx25_runtime_source, ltx25_worker


class ManagedRuntimeTests(unittest.TestCase):
    def test_default_and_explicit_override(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ltx25_lab.runtime_python(), Path(ltx25_lab.__file__).resolve().parent / '.venv-ltx25/bin/python3')
        with mock.patch.dict(os.environ, {'SDMLX_LTX25_PYTHON': '/tmp/explicit/python'}):
            self.assertEqual(ltx25_lab.runtime_python(), Path('/tmp/explicit/python'))

    def test_source_inventory_rejects_changed_and_added_files(self):
        ltx25_runtime_source.verify_source()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'source'
            shutil.copytree(ltx25_runtime_source.ROOT, root)
            original = root / 'packages/ltx-core-mlx/src/ltx_core_mlx/__init__.py'
            original.write_text('changed')
            with self.assertRaisesRegex(RuntimeError, 'source changed'):
                ltx25_runtime_source.verify_source(root)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'source'
            shutil.copytree(ltx25_runtime_source.ROOT, root)
            (root / 'packages/ltx-core-mlx/src/unexpected.py').write_text('changed')
            with self.assertRaisesRegex(RuntimeError, 'inventory changed'):
                ltx25_runtime_source.verify_source(root)

    def test_worker_checks_managed_distribution_contents(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        installed = Path(temp.name)
        for name in ('ltx-core-mlx', 'ltx-pipelines-mlx'):
            shutil.copytree(ltx25_runtime_source.ROOT / 'packages' / name / 'src', installed, dirs_exist_ok=True)
        class Dist:
            version = '0.15.12'
            def __init__(self, name):
                self.source = ltx25_runtime_source.ROOT / 'packages' / name
            def read_text(self, name):
                return json.dumps({'url': self.source.as_uri()})
            def locate_file(self, name):
                return installed / name
        with mock.patch.object(importlib.metadata, 'distribution', side_effect=Dist), \
             mock.patch('subprocess.check_output', side_effect=AssertionError('managed source must not require git')):
            ltx25_worker.verify_runtime(ltx25_runtime_source.COMMIT)
            with self.assertRaisesRegex(RuntimeError, 'revision mismatch'):
                ltx25_worker.verify_runtime('wrong revision')
            (installed / 'ltx_core_mlx/__init__.py').write_text('changed')
            with self.assertRaisesRegex(RuntimeError, 'differs from pinned source'):
                ltx25_worker.verify_runtime(ltx25_runtime_source.COMMIT)

    def test_explicit_legacy_distribution_still_checks_git(self):
        class Dist:
            version = '0.15.12'
            def read_text(self, name):
                return json.dumps({'url': 'file:///tmp/legacy-ltx-source'})
        with mock.patch.object(importlib.metadata, 'distribution', return_value=Dist()), \
             mock.patch('subprocess.check_output', side_effect=['wrong revision']):
            with self.assertRaisesRegex(RuntimeError, 'pinned Lab build'):
                ltx25_worker.verify_runtime(ltx25_runtime_source.COMMIT)

    def test_setup_owns_only_new_directory_and_never_overwrites(self):
        script = Path(ltx25_lab.__file__).with_name('install_ltx25_runtime.py')
        spec = importlib.util.spec_from_file_location('test_ltx25_setup', script)
        module = importlib.util.module_from_spec(spec)
        with mock.patch.dict('sys.modules', {'ltx25_runtime_source': ltx25_runtime_source}):
            spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'runtime'
            with mock.patch.object(module, 'DESTINATION', dest), \
                 mock.patch.object(module.sys, 'version_info', (3, 13)), \
                 mock.patch.object(module.venv, 'create'), \
                 mock.patch.object(module.subprocess, 'run') as run:
                module.main()
                self.assertEqual(run.call_count, 5)
                with self.assertRaisesRegex(SystemExit, 'refusing to overwrite'):
                    module.main()
                self.assertTrue(dest.is_dir())
            shutil.rmtree(dest)
            with mock.patch.object(module, 'DESTINATION', dest), \
                 mock.patch.object(module.sys, 'version_info', (3, 13)), \
                 mock.patch.object(module.venv, 'create', side_effect=RuntimeError('failed')):
                with self.assertRaisesRegex(RuntimeError, 'failed'):
                    module.main()
                self.assertFalse(dest.exists())
