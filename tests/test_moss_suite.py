"""Bounded MOSS Suite contracts. No downloads, trained weights or server startup.

Candidate adapted from source SHA256
ffadf0de74be8aeb82572cf5c72ed9fb63b607febfd82650e2a1aa5900551eb5.
Native arithmetic has independent AST-oracle tests in the parity handoff;
this module keeps Suite routing/ownership and explicit historical-HF coverage.
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import json
import os
import sys
import tempfile
import unittest
import numpy as np
import torch
import mlx.core as mx
mx.set_default_device(mx.cpu)
from mlx.utils import tree_flatten
from safetensors.torch import save_file

from .release_scope import RELEASE_030, MOSS_SCHEDULER
from .. import nodes
from .. import moss_assets as assets, moss_nodes as suite
from ..moss_native import sampling, worker, backend, text_runtime, comfy_inputs
from ..moss_native.contract import Config, shapes, admit_transformer, header
from ..moss_native.model import Transformer
from ..moss_native.lora import attach, inspect_adapter

SUITE_ROOT = Path(nodes.__file__).resolve().parent
WORKSPACE = Path(os.environ.get('SDMLX_TEST_WORKSPACE', SUITE_ROOT.parent))


def descriptor(path, component):
    return {'type': assets.FAMILY, 'model_family': assets.FAMILY, 'component': component,
            'path': str(path), 'identity': assets.component_identity(path), 'loras': []}


def adapter(path, dim=3072):
    prefix = 'diffusion_model.layers.0.proj.q'
    save_file({prefix+'.lora_down.weight': torch.full((2, dim), .01),
               prefix+'.lora_up.weight': torch.full((dim, 2), .02),
               prefix+'.alpha': torch.tensor(4.)}, str(path))


class FamilyAndDispatch(unittest.TestCase):
    def test_normal_loader_routes_and_portable_package_reader(self):
        from .. import flux_nodes
        handles = ({'type': assets.FAMILY}, {'type': assets.FAMILY}, {'type': assets.FAMILY})
        with mock.patch.object(nodes, 'sdmlx_resolve_checkpoint_path', return_value='/model'), \
             mock.patch.object(nodes, 'set_memory_assist', return_value='auto'), \
             mock.patch.object(nodes, 'mark_macos_package'), \
             mock.patch.object(assets, 'looks_like_checkpoint', return_value=True), \
             mock.patch.object(assets, 'prepare_checkpoint', return_value=handles):
            handles[0]['model_path'] = '/package'
            self.assertEqual(nodes.SDMLX_LoaderUniversal().load_ckpt('model'), handles)
        with mock.patch.object(flux_nodes, '_full_diffusion_model_path', return_value=Path('/model')), \
             mock.patch.object(assets, 'looks_like_checkpoint', return_value=True), \
             mock.patch.object(assets, 'model_handle', return_value=handles[0]):
            self.assertEqual(flux_nodes.SDMLXFluxNativeLoader().load('model'), (handles[0],))
        with mock.patch.object(nodes, 'sdmlx_text_encoder_path', return_value=('/encoder', 'text_encoders', 'encoder')), \
             mock.patch.object(assets, 'clip_handle', return_value=handles[1]):
            self.assertEqual(nodes.SDMLX_CLIPLoader().load_clip('encoder', 'moss_image'), (handles[1],))
        with mock.patch.object(nodes, 'read_cache_manifest', return_value={'package_format': assets.FORMAT}), \
             mock.patch.object(assets, 'load_package', return_value=handles):
            self.assertEqual(nodes.load_sdmlx_package('/package'), handles)

    def test_auto_text_prefers_int8_over_w4_structurally(self):
        import folder_paths
        with mock.patch.object(folder_paths, 'get_filename_list', return_value=['first', 'second']), \
             mock.patch.object(folder_paths, 'get_full_path', side_effect=lambda c, n: n), \
             mock.patch.object(assets, 'clip_matches', return_value=True), \
             mock.patch.object(assets, 'component_headers', side_effect=lambda p:
                ({}, {'desc': {'format': 'asym_w4a8_int8' if p == 'first' else 'int8_tensorwise'}})):
            self.assertEqual(assets._default_clip(), 'second')

    def test_existing_surfaces_and_explicit_curve(self):
        required = nodes.SDMLX_LoaderUniversal.INPUT_TYPES()['required']
        self.assertEqual(list(required), ['ckpt_name', 'memory_assist'])
        fields = nodes.SDMLX_KSampler.INPUT_TYPES()['required']
        self.assertEqual(fields['scheduler'][1]['default'], 'simple')
        self.assertEqual(fields['scheduler'][0], nodes.SCHEDULERS+[MOSS_SCHEDULER])
        self.assertNotIn(MOSS_SCHEDULER, nodes.SDMLX_KSamplerAdvanced.INPUT_TYPES()['required']['scheduler'][0])
        self.assertIn('moss_image', nodes.SDMLX_CLIPLoader.INPUT_TYPES()['required']['type'][0])
        self.assertEqual(nodes.sdmlx_runtime_family({'type': assets.FAMILY}), assets.FAMILY)
        with self.assertRaisesRegex(RuntimeError, 'contradictory'):
            nodes.sdmlx_runtime_family({'type': assets.FAMILY, 'model_family': 'sdxl'})

    @unittest.skipUnless(RELEASE_030, "0.3.0 DMD8 recipe")
    def test_dmd8_uses_the_original_eight_step_curve(self):
        from ..moss_native.comfy_inputs import sampling_curve
        # Captured from the validated predecessor's eight-step scheduler.
        expected = np.array([1., .968, .926, .871, .791, .671, .46300002932548523, .024, 0.], np.float32)
        np.testing.assert_array_equal(sampling_curve("MOSSImageScheduler", 8), expected)

    def test_family_and_physical_vae_boundary(self):
        model = {'type': assets.FAMILY}
        with mock.patch.object(assets, 'resolve_vae', return_value='small'):
            nodes.require_sdmlx_runtime_pairing('test', model, allowed={assets.FAMILY},
                vae={'type': 'flux2-klein'}, positive={'type': assets.FAMILY})
            with self.assertRaisesRegex(RuntimeError, 'conditioning'):
                nodes.require_sdmlx_runtime_pairing('test', model, allowed={assets.FAMILY},
                    positive={'type': 'qwen21'})
        with self.assertRaises(ValueError):
            assets.resolve_vae({'type': 'flux2-klein', 'vae_path': '/missing/full.safetensors'})

    def test_zero_out_is_encoded_zero_not_empty_text(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'encoder'; path.write_bytes(b'encoder')
            clip = descriptor(path, 'clip')
            clip.update(tokenizer=str(path), tokenizer_identity=assets.component_identity(path))
            condition = nodes.SDMLX_CLIPTextEncode().encode(clip, 'a cat')[0]
            zero = nodes.SDMLX_ConditioningZeroOut().zero_out(condition)[0]
            self.assertEqual(zero['text'], 'a cat')
            self.assertNotIn('zero_out', condition)
            with mock.patch.object(text_runtime, 'encode', return_value=[
                    (np.ones((1, 3, 4096), np.float32), np.ones((1, 3), bool))]):
                context, mask = suite.encode_conditions([zero], 2, lambda: None)[0]
            self.assertEqual(context.shape, (2, 3, 4096))
            self.assertFalse(bool(mx.any(context).item()))
            self.assertTrue(mask.all())

    def test_normal_single_multi_lora_order_and_clip_passthrough(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source = root/'model'; source.write_bytes(b'model')
            path = root/'adapter.safetensors'; adapter(path)
            model = descriptor(source, 'model'); clip = object()
            with mock.patch.object(nodes, 'resolve_lora_path_or_raise', return_value=str(path)):
                patched, passed = nodes.SDMLX_LoraLoader().load_lora(model, 'dmd', -.5, mlx_clip=clip)
                self.assertIs(passed, clip)
                multi, passed = nodes.SDMLX_MultiLoraLoader().load_loras(patched, mlx_clip=clip,
                    slot_count=2, lora_1='more', strength_1=.25, lora_2='off', strength_2=0.)
            self.assertIs(passed, clip)
            self.assertEqual([e['strength_model'] for e in multi['loras']], [-.5, .25])
            self.assertEqual(model['loras'], [])
            self.assertIs(suite.append_lora(model, '/missing', 0., schedule={}), model)
            with self.assertRaisesRegex(ValueError, 'Scheduler'):
                suite.append_lora(model, path, 1., schedule={})
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                inspect_adapter(path)

    def test_canvas_and_seed_semantics(self):
        from comfy.sample import prepare_noise_inner
        self.assertEqual(suite.canvas_shape({'samples': torch.zeros(2, 4, 128, 128)}), (2, 128, 64, 64))
        shape = (2, 128, 2, 3)
        for seed, indices in ((42, None), (42, [1, 1]), (2**64-1, None)):
            with self.subTest(seed=seed, indices=indices):
                actual = np.array(suite.seeded_noise(shape, seed, indices))
                expected = prepare_noise_inner(torch.empty(shape, dtype=torch.float32, device='cpu'),
                    torch.Generator(device='cpu').manual_seed(seed), indices).numpy()
                np.testing.assert_array_equal(actual, expected)
        for value in ({'samples': torch.ones(1, 4, 4, 4)},
                      {'samples': torch.zeros(1, 4, 3, 4)},
                      {'samples': torch.zeros(1, 4, 4, 4), 'noise_mask': None},
                      {'samples': torch.zeros(1, 128, 4, 4), 'type': 'qwen21'}):
            with self.assertRaises(ValueError): suite.canvas_shape(value)
        with self.assertRaises(ValueError): suite.seeded_noise(shape, 2**64)
        with self.assertRaises(ValueError): suite.seeded_noise(shape, 42, [0])

    def test_sampler_dispatch_uses_requested_recipe_and_decoder(self):
        from comfy.model_sampling import ModelSamplingDiscreteFlow
        from comfy.samplers import simple_scheduler
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); path = root/'model'; path.write_bytes(b'model')
            model = descriptor(path, 'model')
            conditions = [(mx.ones((1, 3, 4096), dtype=mx.bfloat16), np.ones((1, 3), bool))]*2
            # The local Comfy can predate native MOSS; arithmetic has a separate
            # current-M5 AST oracle. Dispatch consumes the actual host curve.
            with torch.device('cpu'):
                curve = simple_scheduler(ModelSamplingDiscreteFlow(SimpleNamespace(
                    sampling_settings={'shift': 5., 'multiplier': 1.})), 8).numpy()
            features = np.zeros((8, 1, 256), np.float32)
            rotary = np.zeros((1, 7, 128), np.float32)
            derived = {'timestep_features': features, 'positive_rotary_sin_cos': rotary}
            def run(request, arrays, interrupt, progress=None):
                self.assertEqual(request['action'], 'sample')
                self.assertEqual((request['steps'], request['cfg']), (8, 1.))
                self.assertEqual(request['execution_contract'], comfy_inputs.EXECUTION_CONTRACT)
                self.assertEqual(request['precision'], 'fp32')
                self.assertEqual(request['lora_temporary_dtype'], 'float16')
                self.assertNotIn('negative', arrays)
                np.testing.assert_array_equal(arrays['curve'], curve)
                np.testing.assert_array_equal(arrays['timestep_features'], features)
                np.testing.assert_array_equal(arrays['positive_rotary_sin_cos'], rotary)
                return {'latent': np.zeros((1, 128, 2, 2), np.float32)}
            with mock.patch.object(assets, 'resolve_vae', return_value='vae'), \
                 mock.patch.object(suite, 'resolve_vae', return_value='vae'), \
                 mock.patch.object(suite, 'encode_conditions', return_value=conditions[:1]) as encode, \
                 mock.patch.object(comfy_inputs, 'sampling_curve', return_value=curve) as schedule, \
                 mock.patch.object(comfy_inputs, 'model_precision', return_value='fp32') as precision, \
                 mock.patch.object(comfy_inputs, 'derived_inputs', return_value=(derived, 'float16')) as derive, \
                 mock.patch.object(backend, 'run', side_effect=run), \
                 mock.patch.object(suite, 'vae_execute', return_value='image') as decode:
                image, latent = nodes.SDMLX_KSampler().sample(model, {'type': assets.FAMILY},
                    {'type': assets.FAMILY}, {'type': assets.FAMILY}, {'samples': torch.zeros(1, 4, 4, 4)},
                    42, 8, 1., 'euler', 'simple', False, 1., 'None', 1., 'off', False)
                self.assertEqual(image, 'image'); decode.assert_called_once()
                self.assertEqual(latent['model_family'], assets.FAMILY)
                self.assertEqual(len(encode.call_args.args[0]), 1)
                schedule.assert_called_once_with('simple', 8)
                precision.assert_called_once_with(str(path))
                np.testing.assert_array_equal(derive.call_args.args[0], curve)
                self.assertEqual(derive.call_args.args[1:], ((1, 128, 2, 2), {'positive': 3}))
                curve = sampling.sigmas(8)
                schedule.return_value = curve
                _, retained = suite.sample(model, {}, {}, {}, {'samples': torch.zeros(1, 4, 4, 4)},
                    42, 8, 1., 'euler', 'moss', decode=False)
                schedule.assert_called_with('moss', 8)
                self.assertEqual(tuple(retained['samples'].shape), (1, 128, 2, 2))
                with self.assertRaisesRegex(ValueError, 'canvas'):
                    suite.sample(model, {}, {}, {}, {}, 42, 8, 1., 'heun', 'beta', .5)

    def test_decode_checks_shape_and_family(self):
        latent = {'type': assets.FAMILY, 'model_family': assets.FAMILY,
                  'samples': torch.zeros(1, 128, 2, 3)}
        with mock.patch.object(suite, 'resolve_vae', return_value='small'), \
             mock.patch.object(backend, 'run', return_value={'image': np.zeros((1, 32, 48, 3), np.float32)}):
            result = nodes.SDMLX_VAEDecode().decode(latent, {'type': 'flux2-klein'})[0]
            self.assertEqual(tuple(result.shape), (1, 32, 48, 3))
            with self.assertRaises(ValueError): suite.vae_execute({}, {**latent, 'type': 'qwen21'})
        with self.assertRaisesRegex(ValueError, 'Encode'):
            suite.vae_execute({}, None, encode=True)


class NumericalAndWorker(unittest.TestCase):
    def test_preview_preserves_real_mlx_transformer_output(self):
        from ..moss_native.preview import PreviewWriter, read_preview
        c = Config(dim=32, ffn_dim=48, num_heads=2, num_layers=23,
                   text_dim=16, freq_dim=16, latent_channels=128)
        mx.random.seed(42)
        model = Transformer(c)
        model.load_weights([(k, v.astype(mx.bfloat16))
                            for k, v in tree_flatten(model.parameters())], strict=True)
        rng = np.random.default_rng(42)
        noise = mx.array(rng.standard_normal((1, 128, 2, 3)).astype(np.float32))
        context = mx.array(rng.standard_normal((1, 3, 16)).astype(np.float32)).astype(mx.bfloat16)
        positive = (context, np.ones((1, 3), bool))
        negative = (context * .3, positive[1])
        curve = np.array([1., .6, .2, 0.], dtype=np.float32)
        for cfg in (1., 3.):
            with self.subTest(cfg=cfg), tempfile.TemporaryDirectory() as temp:
                frames = []
                writer = PreviewWriter(temp)
                def capture(step, total, x0):
                    writer.capture(step, total, x0)
                    frames.append(read_preview(temp, step, total))
                recipe = sampling.Recipe(steps=3, cfg=cfg)
                without = sampling.sample(model, noise, positive, negative, recipe, curve=curve)
                with_preview = sampling.sample(model, noise, positive, negative, recipe,
                                               curve=curve, preview_callback=capture)
                np.testing.assert_array_equal(np.array(without), np.array(with_preview))
                self.assertEqual(len(frames), 3)
                self.assertTrue(all(frame.shape == (4, 6, 3) for frame in frames))

    def test_recorded_full_headers_admit_and_reject_foreign_geometry(self):
        from ..moss_native.contract import admit_text
        snapshot = WORKSPACE/'moss_image_lab/reference/m5_headers.json'
        if not snapshot.is_file(): self.skipTest('Workspace-only historical header snapshot')
        records = json.loads(snapshot.read_text())['files']
        report = admit_transformer({k: v for k, v in records[0]['header'].items() if k != '__metadata__'})
        self.assertEqual(report['tensors'], 379)
        for entry in records[1:3]:
            report = admit_text(entry['header'], entry['quant_descriptors'])
            self.assertEqual(report['learned_language_tensors'], 426)
        wrong = dict(records[0]['header']); wrong['video_embedder.weight'] = {**wrong['video_embedder.weight'], 'shape': [3072, 64]}
        with self.assertRaises(ValueError): admit_transformer(wrong)
        small = WORKSPACE/'moss_suite_preparation/assets/vae/moss_image_small_vae.safetensors'
        if small.exists(): self.assertTrue(assets.vae_matches(small))

    def test_explicit_hf_sft_and_dmd_curves_match_accepted_lab_sampler(self):
        # Historical sampler oracle only: do not send the retired HF contract
        # through the new native worker or compare its changed DiT arithmetic.
        source = WORKSPACE/'moss_image_lab/sampling.py'
        if not source.is_file():
            self.skipTest('Workspace-only historical HF sampler oracle')
        spec = importlib.util.spec_from_file_location('_moss_historical_hf_sampler', source)
        historical = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {spec.name: historical}):
            spec.loader.exec_module(historical)
        rng = np.random.default_rng(12)
        noise = rng.standard_normal((1, 8, 1, 2)).astype(np.float32)
        context = rng.standard_normal((1, 3, 16)).astype(np.float32)
        mask = np.ones((1, 3), bool)
        def velocity(x, t, context, mask, skip_layers=()):
            return (x*.125 + mx.mean(context) + (len(skip_layers)*.03125)).astype(mx.bfloat16)
        for steps, cfg in ((8, 1.), (50, 3.)):
            with self.subTest(steps=steps):
                np.testing.assert_array_equal(sampling.sigmas(steps), historical.sigmas(steps))
                pair = (mx.array(context).astype(mx.bfloat16), mask)
                negative = (mx.array(context*.3).astype(mx.bfloat16), mask)
                expected = historical.sample(velocity, mx.array(noise), pair, negative,
                                             historical.Recipe(steps=steps, cfg=cfg))
                actual = sampling.sample(velocity, mx.array(noise), pair, negative,
                    sampling.Recipe(steps=steps, cfg=cfg), execution_contract='hf')
                np.testing.assert_array_equal(np.array(actual), np.array(expected))

    def test_historical_unmerged_adapter_keeps_alpha_and_signed_strength(self):
        c = Config(dim=32, ffn_dim=48, num_heads=2, num_layers=1, text_dim=16, freq_dim=16, latent_channels=8)
        model = Transformer(c); base = model.layers[0].proj['q']
        down, up = mx.full((2, 32), .1), mx.full((32, 2), .2)
        name = 'diffusion_model.layers.0.proj.q'
        state = {name+'.lora_down.weight': down, name+'.lora_up.weight': up, name+'.alpha': mx.array(4.)}
        x = mx.ones((1, 3, 32))
        expected = base(x) + ((x@down.T)@up.T)*(-.5*4/2)
        expected = expected + ((x@down.T)@up.T)*(.25*4/2)
        attach(model, state, -.5, require_complete=False)
        attach(model, state, .25, require_complete=False)
        np.testing.assert_array_equal(np.array(model.layers[0].proj['q'](x)), np.array(expected))
        self.assertIs(model.layers[0].proj['q'].base, base)
        self.assertEqual(inspect_adapter_from_state(state, c)['targets'], 1)

    def test_cancel_reaps_only_owned_child(self):
        import subprocess
        children = []; original = subprocess.Popen
        def start(*args, **kwargs):
            child = original([sys.executable, '-c', 'import time; time.sleep(30)'], **kwargs)
            children.append(child)
            return child
        def interrupted(): raise InterruptedError('test cancellation')
        from .. import qwen21_prompt
        with mock.patch.object(qwen21_prompt, 'ensure_python', return_value=sys.executable), \
             mock.patch.object(backend.subprocess, 'Popen', side_effect=start):
            with self.assertRaises(InterruptedError):
                backend.run({'action': 'sample'}, {}, interrupted)
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].poll())


def inspect_adapter_from_state(state, config):
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/'tiny.safetensors'
        save_file({k: torch.from_numpy(np.array(v.astype(mx.float32))) for k, v in state.items()}, str(path))
        return inspect_adapter(path, config)


class PackageOwnership(unittest.TestCase):
    def test_independent_package_and_rejected_tampering(self):
        from .. import shared_component_reference as refs
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); sources = []
            for name in ('dit', 'text', 'vae', 'tokenizer'):
                path = root/name; path.write_bytes(name.encode()); sources.append(path)
            def clip(path=None, tokenizer=None):
                result = descriptor(Path(path or sources[1]), 'clip')
                result['tokenizer'] = str(tokenizer or sources[3]); return result
            with mock.patch.object(refs, 'roots', return_value=[root.resolve()]), \
                 mock.patch.object(assets, 'model_handle', side_effect=lambda p: descriptor(Path(p), 'model')), \
                 mock.patch.object(assets, 'clip_handle', side_effect=clip), \
                 mock.patch.object(assets, 'vae_handle', side_effect=lambda p=None: descriptor(Path(p or sources[2]), 'vae')):
                handles = assets.prepare_checkpoint(sources[0], root/'packages')
                package = Path(handles[0]['model_path'])
                owned = Path(handles[0]['path'])
                self.assertNotEqual(owned.stat().st_ino, sources[0].stat().st_ino)
                self.assertEqual(owned.stat().st_nlink, 1)
                self.assertEqual(assets.prepare_checkpoint(sources[0], root/'packages')[0]['model_path'], str(package))
                sources[0].write_bytes(b'changed source')
                self.assertEqual(owned.read_bytes(), b'dit')
                owned.unlink(); owned.symlink_to(sources[0])
                with self.assertRaisesRegex(ValueError, 'independent'):
                    assets.load_package(package)

    @unittest.skipIf(RELEASE_030, "Development workflow collection; release examples covered in test_release_workflows")
    def test_workflow_links_socket_order_and_recipes(self):
        root = SUITE_ROOT/'resources/workflows/moss_image'
        self.assertTrue(list(root.glob('*.json')), 'Saved MOSS workflows must be present')
        for path in root.glob('*.json'):
            workflow = json.loads(path.read_text())
            by_id = {n['id']: n for n in workflow['nodes']}
            for number, source, slot, target, index, kind in workflow['links']:
                self.assertIn(number, by_id[source]['outputs'][slot]['links'])
                self.assertEqual(by_id[target]['inputs'][index]['link'], number)
                accepted = by_id[target]['inputs'][index]['type'].split(',')
                self.assertTrue('*' in accepted or kind in accepted, (path.name, kind, accepted))
            self.assertFalse(any(n['type'].startswith('SDMLX_MOSSImageLab') for n in by_id.values()))
            if path.stem == 'SDMLX_MOSS_SFT_Inpaint_Detailer':
                detail = next(n for n in by_id.values() if n['type'] == 'SDMLX_InpaintDetailer')
                self.assertEqual(detail['widgets_values'][11:15], [25, 2.5, 'er_sde', 'simple'])
                continue
            if path.stem == 'SDMLX_MOSS_Hires_Fix_OrcaRouter_Bildbeschreibung':
                by_type = {n['type']: n for n in by_id.values()}
                caption = by_type['SDMLXTextGenerateQwen21']
                hires = by_type['SDMLX_HiresFix']
                def source(node, field):
                    number = next(i['link'] for i in node['inputs'] if i['name'] == field)
                    return next((src, slot) for k, src, slot, *_ in workflow['links'] if k == number)
                self.assertEqual(source(caption, 'image'), source(hires, 'image'))
                self.assertEqual(source(caption, 'system_prompt'), (by_type['SDMLX_LoadPrompt']['id'], 0))
                positive = by_id[source(hires, 'positive')[0]]
                self.assertEqual(source(positive, 'text'), (caption['id'], 0))
                self.assertIs(caption['widgets_values'][10], False)
                continue
            sampler = next(n for n in by_id.values() if n['type'] == 'SDMLX_KSampler')
            recipes = {
                'SDMLX_MOSS_Hires_Fix_Full_Decode': ([25, 2.5, 'er_sde', 'simple'], 0),
                'SDMLX_MOSS_Hires_Fix_Tiled_Decode': ([25, 2.5, 'er_sde', 'simple'], 0),
                'SDMLX_MOSS_Layout_2_Characters': ([25, 2.5, 'er_sde', 'simple'], 0),
                'SDMLX_MOSS_Regional_2_Characters': ([25, 2.5, 'er_sde', 'simple'], 0),
                'SDMLX_MOSS_SFT_BF16': ([50, 3., 'euler', 'moss'], 0),
                'SDMLX_MOSS_DMD8_BF16': ([8, 1., 'euler', 'moss'], 1),
                'SDMLX_MOSS_SFT_Inpaint': ([25, 2.5, 'er_sde', 'simple'], 0),
                'SDMLX_MOSS_Base_AnyPaint': ([8, 1., 'euler', 'simple'], 2),
            }
            recipe, count = recipes[path.stem]
            self.assertEqual(sampler['widgets_values'][2:6], recipe)
            self.assertEqual(sum(n['type'] == 'SDMLX_LoraLoader' for n in by_id.values()), count)


if __name__ == '__main__':
    unittest.main()

class SharedPackageTests(unittest.TestCase):
    def test_moss_reuses_registered_components_and_detects_changes(self):
        from .. import shared_component_reference as refs
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sources = []
            for name in ('dit', 'text', 'vae', 'tokenizer'):
                path = root/name
                path.write_bytes(name.encode())
                sources.append(path)
            def clip(path=None, tokenizer=None):
                result = descriptor(Path(path or sources[1]), 'clip')
                result['tokenizer'] = str(tokenizer or sources[3])
                return result
            with mock.patch.object(refs, 'roots', return_value=[root.resolve()]), \
                 mock.patch.object(assets, 'model_handle', side_effect=lambda p: descriptor(Path(p), 'model')), \
                 mock.patch.object(assets, 'clip_handle', side_effect=clip), \
                 mock.patch.object(assets, 'vae_handle', side_effect=lambda p=None: descriptor(Path(p or sources[2]), 'vae')):
                model, clip_handle, vae_handle = assets.prepare_checkpoint(sources[0], root/'packages')
                package = Path(model['model_path'])
                self.assertEqual(json.loads((package/'manifest.json').read_text())['package_format'], assets.SHARED_FORMAT)
                self.assertFalse((package/'text_encoder').exists())
                self.assertFalse((package/'vae').exists())
                icon=package/'Icon\r'; icon.write_bytes(b'finder icon')
                assets.load_package(package)
                icon.unlink(); icon.symlink_to(sources[1])
                with self.assertRaisesRegex(ValueError,'inventory mismatch'):
                    assets.load_package(package)
                icon.unlink()
                sources[0].unlink()
                model2, clip2, vae2 = assets.load_package(package)
                self.assertEqual(Path(clip2['path']), sources[1].resolve())
                self.assertEqual(Path(vae2['path']), sources[2].resolve())
                sources[1].write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'changed'):
                    assets.load_package(package)
