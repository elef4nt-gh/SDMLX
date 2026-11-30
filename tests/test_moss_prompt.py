import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .. import moss_prompt
from ..moss_native import backend
from ..qwen21_prompt import SDMLXTextGenerateQwen21


class MossPromptTests(unittest.TestCase):
    def test_packed_convrot_projection_keeps_signed_codes_and_row_scales(self):
        import mlx.core as mx
        from ..moss_native.generation import GenerationLinear
        from ..moss_native.tensor_io import hadamard

        rng = np.random.default_rng(17)
        codes = mx.array(rng.integers(-128, 128, (32, 256), dtype=np.int8))
        x = mx.array(rng.normal(size=(2, 3, 256)).astype(np.float32))
        gains = mx.array(rng.uniform(.01, .05, size=(32, 1)).astype(np.float32))
        source = SimpleNamespace(qdata=codes, scale=gains, _descriptor={'convrot': True})
        expected = x @ ((codes.astype(mx.float32) * gains) @ hadamard(256).T).T
        np.testing.assert_allclose(np.asarray(GenerationLinear(source)(x)), np.asarray(expected),
                                   atol=.0002, rtol=.00001)

    def invoke(self, prompt='Poster', output='A poster', **options):
        handle = {'type': 'moss-image', 'path': 'selected.safetensors', 'tokenizer': 'tokenizer'}
        with patch.object(moss_prompt, 'verify') as verify, \
             patch('comfy.model_management.unload_all_models'), \
             patch.object(backend, 'run', return_value={'text': np.asarray(output)}) as run:
            result = SDMLXTextGenerateQwen21.execute(handle, prompt, 32,
                                                     {'sampling_mode': 'off'}, **options)
        self.assertEqual(verify.call_count, 2)
        request, inputs, _ = run.call_args.args
        self.assertEqual((request['action'], request['path'], request['max_tokens']),
                         ('generate', handle['path'], 32))
        return result.result, request['formatted'], inputs

    def test_official_system_prompt_and_separate_caption(self):
        result, formatted, inputs = self.invoke()
        system = (moss_prompt.ASSETS / 'prompt_enhancer.txt').read_text()
        self.assertEqual(formatted, f'<|im_start|>system\n{system}<|im_end|>\n'
                         '<|im_start|>user\nPoster<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
        self.assertEqual((result, inputs), (('A poster', ''), {}))

    def test_raw_prompt_precedence_and_reasoning_cutoff(self):
        raw = '<|im_start|>assistant\n<think>\n'
        result, formatted, _ = self.invoke(raw, 'unfinished', system_prompt='custom')
        self.assertEqual((formatted, result), (raw, ('', 'unfinished')))
        result, formatted, _ = self.invoke(output='reason</think>caption', thinking=True,
                                            system_prompt='custom')
        self.assertTrue(formatted.startswith('<|im_start|>system\ncustom<|im_end|>'))
        self.assertEqual(result, ('caption', 'reason'))

    def test_no_video_or_forced_speculative_decoding(self):
        for options in ({'video': object()}, {'mtp': '4'}):
            with self.assertRaises(ValueError):
                SDMLXTextGenerateQwen21.execute({'type': 'moss-image'}, 'test', 1, {}, **options)
