"""Standard LTX-2.3 sampler paths through prompt encoding, with tiny stand-in weights."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from .. import ltx2_prompt_cache as cache, ltx2_runtime as runtime, nodes
from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime


class DenoisingStarted(Exception):
    pass


class PromptCacheTests(unittest.TestCase):
    def setUp(self):
        activate_vendored_ltx2_runtime()
        from ltx_pipelines_mlx import DistilledPipeline, TI2VidOneStagePipeline
        self.distilled = DistilledPipeline
        self.dev = TI2VidOneStagePipeline
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.gemma = self.root / 'gemma'
        self.gemma.mkdir()
        (self.gemma / 'model.safetensors').write_bytes(b'gemma')
        self.connector = self.root / 'connector.safetensors'
        self.connector.write_bytes(b'connector')
        cache.clear()
        self.addCleanup(cache.clear)
        policy = patch.dict(nodes.MEMORY_CACHE_POLICY, mode='balanced')
        policy.start()
        self.addCleanup(policy.stop)
        self.calls = []

    def pipeline(self, cls):
        pipe = cls(str(self.root), gemma_model_id=str(self.gemma))
        pipe.verbose = False
        runtime.configure_ltx2_pipeline_loras(pipe, {'model_family': 'ltx2', 'model_dir': str(self.root)})
        def encode(text):
            self.calls.append(text)
            value = mx.array([[len(text), 2]], dtype=mx.bfloat16)
            return value, value + 1
        pipe.prompt_encoder.encode = encode
        return pipe

    def render_until_denoising(self, cls, seed, prompt):
        pipe = self.pipeline(cls)
        generate = pipe.generate_two_stage if cls is self.distilled else pipe.generate_one_stage_dev
        with patch.object(pipe, 'load', side_effect=DenoisingStarted), \
             patch.object(pipe.prompt_encoder, 'load', side_effect=AssertionError('unexpected eager Gemma load')), \
             self.assertRaises(DenoisingStarted):
            generate(prompt=prompt, seed=seed, frame_rate=24)

    def test_seed_only_and_changed_positive_in_both_pipelines(self):
        for cls, count in [(self.dev, 2), (self.distilled, 1)]:
            with self.subTest(cls=cls):
                self.calls.clear()
                cache.clear()
                self.render_until_denoising(cls, 42, 'teapot')
                self.render_until_denoising(cls, 43, 'teapot')
                self.assertEqual(len(self.calls), count)
                self.render_until_denoising(cls, 44, 'new prompt')
                self.assertEqual(len(self.calls), count + 1)

    def test_context_values_and_source_invalidation(self):
        pipe = self.pipeline(self.dev)
        first = pipe._encode_text('fox')
        first[0][0, 0] = 77
        warm = self.pipeline(self.distilled)._encode_text('fox')
        np.testing.assert_array_equal(np.array(warm[0].astype(mx.float32)), [[3, 2]])
        self.assertEqual(warm[1].dtype, mx.bfloat16)
        self.assertEqual(len(self.calls), 1)
        self.connector.write_bytes(b'new connector')
        pipe._encode_text('fox')
        (self.gemma / 'tokenizer.json').write_bytes(b'new vocab')
        pipe._encode_text('fox')
        with patch.dict(os.environ, LTX2_GEMMA_MAX_LENGTH='512'):
            pipe._encode_text('fox')
        nodes.clear_sdmlx_model_cache({'clip'})
        pipe._encode_text('fox')
        self.assertEqual(len(self.calls), 5)

    def test_connector_adapters_and_donor_are_part_of_identity(self):
        pipe = self.pipeline(self.distilled)
        adapter = self.root / 'lora.safetensors'
        adapter.write_bytes(b'lora')
        donor = self.root / 'donor.safetensors'
        donor.write_bytes(b'donor')
        def encode(strength, keys):
            return cache.encode(pipe.prompt_encoder, 'fox', adapters=((str(adapter), strength),),
                                supplement=dict(donor_connector=donor, supplement_keys=keys))
        encode(.5, ['a'])
        encode(.5, ['a'])
        encode(.8, ['a'])
        encode(.8, ['b'])
        donor.write_bytes(b'changed donor')
        encode(.8, ['b'])
        self.assertEqual(len(self.calls), 4)

    def test_cache_respects_byte_limit_and_low_memory_policy(self):
        pipe = self.pipeline(self.dev)
        with patch.object(cache, '_MAX_BYTES', 8):
            for prompt in ('ab', 'cd', 'ab'):
                pipe._encode_text(prompt)
        self.assertEqual(self.calls, ['ab', 'cd', 'ab'])
        self.assertEqual(cache.clear(), (1, 8))
        with patch.dict(nodes.MEMORY_CACHE_POLICY, mode='low_memory'):
            pipe._encode_text('same')
            pipe._encode_text('same')
            self.assertEqual(cache.clear(), (0, 0))
            self.assertEqual(self.calls[-2:], ['same', 'same'])

    def test_failed_or_cleared_encodes_do_not_publish(self):
        pipe = self.pipeline(self.dev)
        with patch.object(pipe.prompt_encoder, 'encode', side_effect=RuntimeError('cancelled')), \
             self.assertRaisesRegex(RuntimeError, 'cancelled'):
            pipe._encode_text('fox')
        original = pipe.prompt_encoder.encode
        def interrupted(text):
            cache.clear()
            return original(text)
        with patch.object(pipe.prompt_encoder, 'encode', side_effect=interrupted):
            pipe._encode_text('fox')
        self.assertEqual(cache.clear(), (0, 0))
