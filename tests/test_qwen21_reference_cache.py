"""Exact Qwen21 reference cache parity using small actual MLX arrays."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import mlx.core as mx

from .. import nodes, qwen21_nodes
from ..qwen21_native import edit, reference_cache as cache, contract, runtime, residency
from ..qwen21_native import single_file
from ..qwen21_native.native import qwen21_text_encoder
from ..qwen21_native.native.qwen3_vl import qwen3_vl_vision_model
from ..qwen21_native.native.model.qwen21_vae import qwen21_vae

RealVision = qwen3_vl_vision_model.Qwen3VLVisionModel


class ReferenceCacheTests(unittest.TestCase):
    def setUp(self):
        cache.clear()
        self.addCleanup(cache.clear)
        residency.clear()
        self.addCleanup(residency.clear)
        before=nodes.MEMORY_CACHE_POLICY.copy()
        self.addCleanup(nodes.MEMORY_CACHE_POLICY.update,before)
        nodes.MEMORY_CACHE_POLICY['mode']='balanced'
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)/'encoder.safetensors'
        self.root.write_bytes(b'encoder')
        self.vae = Path(self.tmp.name)/'vae.safetensors'
        self.vae.write_bytes(b'vae')
        self.calls = {'vision':0, 'vae':0, 'text':0}
        self.fail_text = False
        self.clear_during_text = False
        self.mutate_during_text = None
        owner = self
        class Vision:
            def __call__(self, patches, grid, return_deepstack=False):
                owner.calls['vision'] += 1
                f = mx.full((4, 3), mx.mean(patches), dtype=mx.bfloat16)
                return f, [f * mx.array(i+1, dtype=mx.bfloat16) for i in range(3)]
        class VAE:
            def encode(self, image):
                owner.calls['vae'] += 1
                return image[:, :1, ::16, ::16] * 0.25
        class Text:
            def __call__(self, ids, **kwargs):
                owner.calls['text'] += 1
                if owner.fail_text:
                    raise RuntimeError('text failed')
                if owner.clear_during_text:
                    cache.clear()
                if owner.mutate_during_text is not None:
                    owner.mutate_during_text()
                features = kwargs['image_embeds']
                value = mx.sum(features.astype(mx.float32)) if features is not None else mx.array(0.)
                deep = kwargs['deepstack']
                if deep is not None:
                    value = value + sum(mx.sum(x.astype(mx.float32)) for x in deep)
                return mx.broadcast_to(ids[:, :, None].astype(mx.float32) + value, (1, ids.shape[1], 4))
        def loader(root, kind, model, interrupt):
            return {'vae':VAE, 'vision':Vision, 'text_encoder':Text}[kind]()
        def layout(tokenizer, prompt, grids, keep_vision=False):
            ids = [len(prompt), 4, len(grids), 9]
            return ids, np.broadcast_to(np.arange(4), (3, 1, 4)).copy(), [1]*len(grids), np.arange(4), list(range(len(grids)))
        names=('patch_size','temporal_patch_size','in_channels','hidden_size','num_heads','intermediate_size',
               'depth','spatial_merge_size','num_position_embeddings','out_hidden_size','deepstack_visual_indexes','hidden_act')
        cfg={k:1 for k in names}
        patches=[mock.patch.object(contract,'validate_encoder_source',side_effect=lambda p:(Path(p),750)),
                 mock.patch.object(single_file,'vision_config',return_value=cfg),
                 mock.patch.object(single_file,'tokenizer_dir',return_value=Path(self.tmp.name)),
                 mock.patch.object(runtime,'load_component',side_effect=loader),
                 mock.patch.object(edit,'load_component',side_effect=loader),
                 mock.patch.object(qwen3_vl_vision_model,'Qwen3VLVisionModel',return_value=None),
                 mock.patch.object(qwen21_vae,'Qwen21VAE',return_value=None),
                 mock.patch.object(qwen21_text_encoder,'Qwen21TextEncoder',return_value=None),
                 mock.patch.object(edit,'prompt_layout',side_effect=layout),
                 mock.patch('transformers.AutoTokenizer.from_pretrained',return_value=object())]
        for p in patches:
            p.start();self.addCleanup(p.stop)
        self.images=[torch.full((1,64,64,3),0.2),torch.full((1,64,64,3),0.7)]
        self.rgba=[torch.cat((im,torch.full((1,64,64,1),0.4)),dim=-1) for im in self.images]

    def run_condition(self, prompt, *, use_cache=True, rgb=None, rgba=None):
        return edit.encode_conditioning(self.root,[prompt,'negative'],
            self.images if rgb is None else rgb,self.rgba if rgba is None else rgba,True,
            vae_root=self.vae,cache_enabled=use_cache)

    def assert_outputs_equal(self, actual, expected):
        for a,b in zip(actual,expected):
            np.testing.assert_array_equal(a['hidden'],b['hidden'])
            self.assertEqual(a['vision_grids'],b['vision_grids'])
            self.assertEqual(a['image_slots'],b['image_slots'])
            self.assertEqual(a['language_tokens'],b['language_tokens'])
            self.assertEqual(len(a['reference_latents']),len(b['reference_latents']))
            for x,y in zip(a['reference_latents'],b['reference_latents']):
                np.testing.assert_array_equal(x,y)

    def test_cold_warm_and_changed_prompt_are_bit_identical(self):
        uncached=self.run_condition('ein Bild',use_cache=False)
        self.calls={k:0 for k in self.calls}
        cold=self.run_condition('ein Bild')
        self.assert_outputs_equal(cold,uncached)
        self.assertEqual(self.calls,{'vision':2,'vae':2,'text':2})
        warm=self.run_condition('ein Bild')
        self.assert_outputs_equal(warm,uncached)
        self.assertEqual(self.calls,{'vision':2,'vae':2,'text':2})
        changed=self.run_condition('日本語 ein anderer Prompt')
        self.assertEqual(self.calls,{'vision':2,'vae':2,'text':3})
        expected=self.run_condition('日本語 ein anderer Prompt',use_cache=False)
        self.assert_outputs_equal(changed,expected)

    def test_detailer_crop_mask_and_extra_reference_order_are_cache_inputs(self):
        crop, mask = self.images
        extra = torch.zeros_like(crop)
        def run(images, cached=True):
            return self.run_condition('edit', rgb=images, rgba=images, use_cache=cached)
        first = run([crop, mask, extra])
        with mock.patch.object(residency, 'get', side_effect=AssertionError('unexpected encoder load')):
            self.assert_outputs_equal(run([crop.clone(), mask, extra]), first)
        for images in ([crop, mask * 0.5, extra], [crop, extra, mask], [extra, mask, crop]):
            changed = run(images)
            self.assertEqual(changed[0]['timings']['text_cache_hits'], 0)
            self.assert_outputs_equal(changed, run(images, cached=False))

    def test_detailer_seed_change_reuses_conditioning_until_mask_changes(self):
        from ..qwen21_assets import component_handles
        clip, _ = component_handles(self.root)
        _, vae = component_handles(self.vae)
        image = torch.ones(1, 64, 64, 3) * .3
        mask = torch.ones(1, 64, 64)
        options = dict(mlx_model={'source': '/model', 'transformer_checkpoint': {}, 'model_family': 'qwen21'},
                       mlx_vae=vae, positive=qwen21_nodes.text_conditioning(clip, 'teapot'),
                       negative=qwen21_nodes.text_conditioning(clip, 'blur'), image=image, mask=mask,
                       crop=1., guide_size=64., guide_size_for=True, max_size=64., resize_method='bilinear',
                       soft_mask=0, soft_mask_strength=1., crop_blend=0, denoise=1., steps=25, cfg=1.,
                       sampler_name='euler', scheduler='simple', force_no_cfg=False, speed_patch='None',
                       patch_strength=1., spectrum_acceleration='off', max_megapixels=1., preview=False)
        arrays = (np.ones((1,64,64,4), np.float32), np.zeros((1,64,4,4), np.float32))
        with mock.patch.object(runtime, 'generate', return_value=arrays), \
             mock.patch.object(qwen21_nodes.comfy.model_management, 'unload_all_models'):
            first = qwen21_nodes.detail_inpaint(seed=42, **options)
            counts = self.calls.copy()
            second = qwen21_nodes.detail_inpaint(seed=43, **options)
            self.assertTrue(torch.equal(first, second))
            self.assertEqual(self.calls, counts)
            mask[:, 24:32, 24:32] = 0.
            qwen21_nodes.detail_inpaint(seed=44, **options)
            self.assertEqual(self.calls['text'], counts['text'] + 1)

    def test_text_only_reuses_each_branch_without_acquiring_an_encoder_on_hit(self):
        def encode(*prompts):
            return edit.encode_conditioning(self.root, prompts, [], [], False)

        cold = encode('positive')
        expected = cold[0]['hidden'].copy()
        cold[0]['hidden'][:] = 0
        with mock.patch.object(residency, 'get', side_effect=AssertionError('unexpected model access')):
            warm = encode('positive')
        np.testing.assert_array_equal(warm[0]['hidden'], expected)
        self.assertEqual(warm[0]['timings']['text_cache_hits'], 1)
        paired = encode('positive', 'other')
        self.assertEqual(self.calls['text'], 2)
        np.testing.assert_array_equal(paired[0]['hidden'], expected)
        self.root.write_bytes(b'changed encoder')
        encode('positive', 'other')
        self.assertEqual(self.calls['text'], 4)
        cache.clear()
        encode('positive')
        self.assertEqual(self.calls['text'], 5)

    def test_text_only_keys_on_tokenization_and_never_reuses_image_conditioning(self):
        self.run_condition('positive', rgb=[], rgba=[])
        images = self.run_condition('positive')
        self.assertEqual(images[0]['timings']['text_cache_hits'], 0)
        with mock.patch.object(edit, 'prompt_layout', return_value=(
                [123], np.zeros((3,1,1), dtype=np.int32), [], [0], [])):
            changed = edit.encode_conditioning(self.root, ['positive'], [], [], False)
        self.assertEqual(changed[0]['timings']['text_cache_hits'], 0)
        self.assertEqual(self.calls['text'], 5)

    def test_seed_change_in_standard_sampler_skips_text_forward(self):
        from ..qwen21_assets import component_handles
        clip, vae = component_handles(self.root)
        positive, = nodes.SDMLX_CLIPTextEncode().encode(clip, 'teapot')
        negative, = nodes.SDMLX_CLIPTextEncode().encode(clip, 'blur')
        canvas = {'samples': torch.zeros(1, 4, 8, 8)}
        model = {'model_family': 'qwen21', 'source': '/model', 'transformer_checkpoint': {}}
        output = np.zeros((1, 64, 64, 4), np.float32), np.zeros((1, 64, 4, 4), np.float32)
        with mock.patch.object(runtime, 'generate', return_value=output), \
             mock.patch.object(qwen21_nodes.comfy.model_management, 'unload_all_models'):
            for seed, cfg, forwards in [(42, 1., 1), (43, 1., 1), (44, 2., 2), (45, 2., 2)]:
                qwen21_nodes.sample(model, vae, positive, negative, canvas, seed, 25, cfg, 'euler', 'simple', 1.)
                self.assertEqual(self.calls['text'], forwards)

    def test_changed_one_image_and_vae_file_invalidate_only_dependencies(self):
        self.run_condition('one')
        changed_rgb=[self.images[0], self.images[1].clone()]
        changed_rgba=[self.rgba[0], self.rgba[1].clone()]
        changed_rgb[1][0,0,0,0]=0.1
        changed_rgba[1][0,0,0,0]=0.1
        self.run_condition('two',rgb=changed_rgb,rgba=changed_rgba)
        self.assertEqual((self.calls['vision'],self.calls['vae']),(3,3))
        self.vae.write_bytes(b'vae changed')
        self.run_condition('three',rgb=changed_rgb,rgba=changed_rgba)
        self.assertEqual((self.calls['vision'],self.calls['vae']),(3,5))
        self.root.write_bytes(b'encoder changed')
        self.run_condition('four',rgb=changed_rgb,rgba=changed_rgba)
        self.assertEqual((self.calls['vision'],self.calls['vae']),(5,5))

    def test_failed_or_cleared_work_does_not_publish(self):
        self.fail_text=True
        with self.assertRaisesRegex(RuntimeError,'text failed'):self.run_condition('fail')
        self.assertEqual(cache.info()['entries'],0)
        self.fail_text=False
        self.clear_during_text=True
        self.run_condition('clear')
        self.assertEqual(cache.info()['entries'],0)

    def test_bounded_eviction_and_explicit_clear(self):
        with mock.patch.object(cache,'MAX_BYTES',16):
            generation=cache.snapshot_generation()
            cache.publish([('a',(np.zeros(12,dtype=np.uint8),)),('b',(np.ones(12,dtype=np.uint8),))],generation)
            self.assertIsNone(cache.get('a'))
            self.assertIsNotNone(cache.get('b'))
            self.assertLessEqual(cache.info()['bytes'],16)
        nodes.clear_sdmlx_model_cache({'clip'})
        self.assertEqual(cache.info()['entries'],0)
        cache.publish([('late',(np.zeros(1,dtype=np.uint8),))],generation)
        self.assertEqual(cache.info()['entries'],0)

    def test_low_memory_policy_clears_cache(self):
        generation=cache.snapshot_generation()
        cache.publish([('a',(np.zeros(8,dtype=np.uint8),))],generation)
        previous=nodes.MEMORY_CACHE_POLICY.copy()
        self.addCleanup(nodes.MEMORY_CACHE_POLICY.update,previous)
        with mock.patch.object(nodes,'configure_mlx_memory_limits'):
            nodes.set_memory_assist('low_memory')
        self.assertEqual(cache.info()['entries'],0)

    def test_family_switch_and_vae_clear_release_reference_cache(self):
        def fill():
            cache.publish([('a',(np.zeros(8,dtype=np.uint8),))],cache.snapshot_generation())
        fill()
        nodes.release_qwen21_for_family_switch(model={'model_family':'qwen21'})
        self.assertEqual(cache.info()['entries'],1)
        nodes.release_qwen21_for_family_switch(model={'model_family':'sdxl'})
        self.assertEqual(cache.info()['entries'],0)
        fill()
        nodes.clear_sdmlx_model_cache({'vae'})
        self.assertEqual(cache.info()['entries'],0)

    def test_real_tiny_vision_model_exact_cache_transport(self):
        model = RealVision(patch_size=16, temporal_patch_size=2, in_channels=3,
            hidden_size=16, num_heads=4, intermediate_size=32, depth=3,
            spatial_merge_size=2, num_position_embeddings=16, out_hidden_size=4,
            deepstack_visual_indexes=[0,1,2])
        mx.eval(model.parameters())
        fallback = edit.load_component.side_effect
        def load(root, kind, placeholder, interrupt):
            return model if kind == 'vision' else fallback(root,kind,placeholder,interrupt)
        cfg=dict(patch_size=16, temporal_patch_size=2, in_channels=3, hidden_size=16,
                 num_heads=4, intermediate_size=32, depth=3, spatial_merge_size=2,
                 num_position_embeddings=16, out_hidden_size=4, deepstack_visual_indexes=[0,1,2],
                 hidden_act='gelu_pytorch_tanh')
        with mock.patch.object(edit,'load_component',side_effect=load), \
             mock.patch.object(single_file,'vision_config',return_value=cfg), \
             mock.patch.object(qwen3_vl_vision_model,'Qwen3VLVisionModel',RealVision):
            expected=edit.encode_conditioning(self.root,['prompt'],self.images[:1],[],False,cache_enabled=False)
            cold=edit.encode_conditioning(self.root,['prompt'],self.images[:1],[],False)
            warm=edit.encode_conditioning(self.root,['prompt'],self.images[:1],[],False)
        self.assert_outputs_equal(cold,expected)
        self.assert_outputs_equal(warm,expected)

    def test_changed_source_or_image_during_warm_hit_is_detected(self):
        self.run_condition('one')
        self.mutate_during_text=lambda:self.root.write_bytes(b'replaced while running')
        with self.assertRaisesRegex(ValueError,'changed'):
            self.run_condition('two')
        self.mutate_during_text=None
        cache.clear()
        self.run_condition('three')
        self.mutate_during_text=lambda:self.images[0].fill_(0.5)
        with self.assertRaisesRegex(ValueError,'image changed'):
            self.run_condition('four')

    def test_reordering_and_vision_only_preserve_values_and_reuse(self):
        original=edit.encode_conditioning(self.root,['first'],self.images,[],False)
        self.assertEqual((self.calls['vision'],self.calls['vae']),(2,0))
        reversed_images=list(reversed(self.images))
        cached=edit.encode_conditioning(self.root,['second'],reversed_images,[],False)
        self.assertEqual((self.calls['vision'],self.calls['vae']),(2,0))
        baseline=edit.encode_conditioning(self.root,['second'],reversed_images,[],False,cache_enabled=False)
        self.assert_outputs_equal(cached,baseline)
        self.assertEqual(original[0]['reference_latents'],[])
        self.assertEqual(cached[0]['vision_grids'],[(1,4,4),(1,4,4)])

    def test_low_memory_conditioner_bypasses_and_clears_reference_cache(self):
        previous=nodes.MEMORY_CACHE_POLICY.copy()
        self.addCleanup(nodes.MEMORY_CACHE_POLICY.update,previous)
        nodes.MEMORY_CACHE_POLICY['mode']='low_memory'
        cache.publish([('cached',(np.zeros(4,dtype=np.uint8),))],cache.snapshot_generation())
        self.run_condition('prompt')
        self.assertEqual(cache.info()['entries'],0)
        first=(self.calls['vision'],self.calls['vae'])
        self.run_condition('other prompt')
        self.assertEqual((self.calls['vision'],self.calls['vae']),(first[0]+2,first[1]+2))

    def test_interrupt_before_publication_leaves_cache_empty(self):
        calls=[]
        def interrupt():
            calls.append(1)
            if len(calls)==5:
                raise RuntimeError('cancelled')
        with self.assertRaisesRegex(RuntimeError,'cancelled'):
            edit.encode_conditioning(self.root,['prompt'],self.images,self.rgba,True,
                interrupt=interrupt,vae_root=self.vae)
        self.assertEqual(cache.info()['entries'],0)
