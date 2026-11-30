"""Owned subprocess lifecycle plus weight-free generation isolation gates."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mlx.core as mx

from .. import qwen21_prompt_session as session, qwen21_prompt_worker as worker
from .. import qwen21_prompt as pe, nodes


class PromptSessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.owner = session.PromptSession()
        self.addCleanup(self.owner.release)
        self.spawn = subprocess.Popen
        def start(command, **kwargs):
            command[1] = str(Path(__file__).with_name('fixtures')/'qwen_pe_session_worker.py')
            return self.spawn(command, **kwargs)
        patcher = patch.object(session.subprocess, 'Popen', side_effect=start)
        self.start = patcher.start()
        self.addCleanup(patcher.stop)

    def run_request(self, name, key='same', interrupt=lambda: None, **request):
        root = self.root/name
        root.mkdir()
        (root/'request.json').write_text(json.dumps(request))
        return self.owner.run(sys.executable, root, key, self.root/'worker.log', interrupt)

    def test_same_model_two_requests_one_process_and_serial_execution(self):
        first = self.run_request('one', prompt='one')
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(self.run_request, name, prompt=name) for name in ('two','three')]
            results = [future.result() for future in futures]
        self.assertTrue(all(r['pid'] == first['pid'] for r in results))
        self.assertEqual(sorted(r['count'] for r in results), [2,3])
        self.assertEqual({r['text'] for r in results}, {'two','three'})
        self.assertEqual(self.start.call_count, 1)

    def test_model_replacement_releases_predecessor_and_manual_release(self):
        self.run_request('one')
        old = self.owner.process
        result = self.run_request('two', key='new')
        self.assertIsNotNone(old.poll())
        self.assertEqual(result['count'], 1)
        new = self.owner.process
        self.assertTrue(self.owner.release())
        self.assertIsNotNone(new.poll())
        self.assertFalse(self.owner.release())

    def test_crash_error_and_cancel_release_owned_process(self):
        for name, options in [('crash', {'crash': True}), ('error', {'error': True}),
                              ('cancel', {'delay': 1})]:
            root = self.root/name
            def interrupt():
                if name == 'cancel' and (root/'started').exists():
                    raise InterruptedError('fixture cancel')
            with self.subTest(name=name), self.assertRaises((RuntimeError, InterruptedError)):
                self.run_request(name, interrupt=interrupt, **options)
            self.assertIsNone(self.owner.process)
        self.assertEqual(self.start.call_count, 3)

    def test_idle_exit_then_fresh_process_and_eof_exit(self):
        with patch.object(session, 'IDLE_SECONDS', .15):
            self.run_request('one')
        old = self.owner.process
        self.assertEqual(old.wait(timeout=3), 0)
        self.assertEqual(self.run_request('two')['count'], 1)
        process = self.owner.process
        process.stdin.close()
        self.assertEqual(process.wait(timeout=3), 0)

    def test_model_and_runtime_identity_changes_key(self):
        model = self.root/'model'; model.mkdir()
        file = model/'config.json'; file.write_text('{}')
        first = session.session_key(model, sys.executable, 't2i')
        file.write_text('{"change":true}')
        second = session.session_key(model, sys.executable, 't2i')
        self.assertNotEqual(first, second)
        self.assertNotEqual(second, session.session_key(model, sys.executable, 'i2i'))

    def test_manual_unload_hook_delegates_but_internal_and_node_unload_keep_warm(self):
        from comfy_execution.utils import CurrentNodeContext
        original = Mock(return_value='native result')
        management = SimpleNamespace(unload_all_models=original)
        with patch.object(session, 'release') as release:
            session.install_unload_hook(management)
            installed = management.unload_all_models
            session.install_unload_hook(management)
            self.assertIs(management.unload_all_models, installed)
            session.unload_for_generation(management)
            with CurrentNodeContext('fixture', 'node'):
                management.unload_all_models()
            release.assert_not_called()
            self.assertEqual(management.unload_all_models(), 'native result')
            release.assert_called_once()
            self.assertEqual(original.call_count, 3)

    def test_suite_cache_clear_respects_component_filter(self):
        with patch.object(session, 'release', return_value=True) as release, \
             patch.object(nodes, 'clear_krea2_model_cache', return_value=({'unet':0,'clip':0,'vae':0,'other':0},0)), \
             patch.object(nodes, 'release_mlx_cache_memory'):
            nodes.clear_sdmlx_model_cache({'vae'})
            release.assert_not_called()
            removed, _ = nodes.clear_sdmlx_model_cache({'clip'})
            self.assertEqual(removed['clip'], 1)
            release.assert_called_once()

    def test_existing_node_resident_route_and_one_shot_switch(self):
        model = self.root/'model'; model.mkdir()
        clip = {'type':'qwen21-pe', 'pe_type':'qwen21_pe_t2i'}
        with patch.object(pe, 'ensure_pe_model', return_value=model), \
             patch.object(pe, 'ensure_python', return_value=sys.executable), \
             patch.object(pe.folder_paths, 'get_user_directory', return_value=str(self.root)), \
             patch.object(pe.comfy.model_management, 'unload_all_models'), \
             patch.object(session, 'install_unload_hook'), \
             patch.object(session.SESSION, 'run', return_value={'text':'answer'}) as run, \
             patch.object(nodes, 'MEMORY_CACHE_POLICY', {'mode':'balanced'}):
            result = pe.SDMLXTextGenerateQwen21.execute(clip, 'prompt', 32, {'sampling_mode':'off'})
            self.assertEqual(result.result, ('answer',''))
            run.assert_called_once()
        schema = pe.SDMLXTextGenerateQwen21.define_schema()
        self.assertEqual(schema.inputs[-1].id, 'keep_model_loaded')

    def test_low_memory_keeps_original_one_shot_path_and_releases_resident(self):
        clip = {'type':'qwen21-pe','pe_type':'qwen21_pe_t2i'}
        def one_shot(command, log):
            (Path(command[-1])/'result.json').write_text('{"text":"one shot"}')
        with patch.object(pe,'ensure_pe_model',return_value=self.root), \
             patch.object(pe,'ensure_python',return_value=sys.executable), \
             patch.object(pe.folder_paths,'get_user_directory',return_value=str(self.root)), \
             patch.object(pe.comfy.model_management,'unload_all_models'), \
             patch.object(pe,'run_process',side_effect=one_shot) as run, \
             patch.object(session,'release') as release, \
             patch.object(session.SESSION,'run') as resident, \
             patch.object(nodes,'MEMORY_CACHE_POLICY',{'mode':'low_memory'}):
            result = pe.SDMLXTextGenerateQwen21.execute(clip,'prompt',32,{'sampling_mode':'off'})
            self.assertEqual(result.result,('one shot',''))
            release.assert_called_once()
            run.assert_called_once()
            resident.assert_not_called()


class RequestIsolationTests(unittest.TestCase):
    def test_warm_seed_positions_history_and_image_state_are_request_local(self):
        language = SimpleNamespace(_position_ids='stale', _rope_deltas='stale')
        model = SimpleNamespace(language_model=language, config=SimpleNamespace(image_token_id=99))
        processor = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda *a,**kw: [1,99,2]))
        calls = []
        def generate(model, processor, prompt, **kwargs):
            self.assertIsNone(language._position_ids)
            self.assertIsNone(language._rope_deltas)
            self.assertNotIn('prompt_cache', kwargs)
            self.assertNotIn('vision_cache', kwargs)
            language._position_ids = prompt
            language._rope_deltas = prompt
            calls.append(kwargs)
            return SimpleNamespace(text=str(mx.random.uniform(shape=(3,)).tolist()))
        load = Mock(return_value=(model, processor))
        modules = {'mlx_vlm': SimpleNamespace(load=load),
                   'mlx_vlm.generate': SimpleNamespace(generate=generate)}
        with patch.dict(sys.modules, modules), tempfile.TemporaryDirectory() as temp:
            import numpy as np
            path = Path(temp)/'pixels.npz'
            np.savez(path, pixel_values=np.zeros((4,3),np.float32), image_grid_thw=np.array([[1,2,2]]))
            request = {'model_path':'unused','prompt':'first','max_tokens':3,
                       'image_data':str(path),'sampling':{'sampling_mode':'off','seed':42}}
            resident = worker.ResidentQwen()
            first = resident.run(request,'same')
            second = resident.run(dict(request,prompt='second', image_data=None),'same')
            cold = worker.ResidentQwen().run(dict(request,prompt='second', image_data=None),'cold')
            self.assertEqual(first, second)
            self.assertEqual(second, cold)
            self.assertEqual(load.call_count, 2)
            self.assertIn('pixel_values', calls[0])
            self.assertNotIn('pixel_values', calls[1])
            self.assertIsNone(language._position_ids)
            self.assertIsNone(language._rope_deltas)


if __name__ == '__main__':
    unittest.main()
