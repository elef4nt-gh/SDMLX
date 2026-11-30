"""UI transport parity, no Gemma or video-model inference."""
import unittest
from unittest.mock import patch
import torch

from .release_scope import RELEASE_030

if RELEASE_030:
    raise unittest.SkipTest("Development-only module: msr_prompt")

from ..ltx2_msr_prompt import SDMLXMSRPrompt
from .. import ltx2_msr as msr
from .. import ltx2_text_encoder as text_encoder
from ..ltx2_contract import build_ltx2_video_conditioning


class MSRPromptTests(unittest.TestCase):
    def setUp(self):
        self.clip = {"type": "ltx2", "model_family": "ltx2", "gemma_model_id": "fixture"}

    def assert_same(self, a, b):
        if torch.is_tensor(a):
            self.assertTrue(torch.equal(a, b))
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self.assert_same(a[key], b[key])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for left, right in zip(a, b):
                self.assert_same(left, right)
        else:
            self.assertEqual(a, b)

    def test_schema_registration_and_reference_unchanged(self):
        from .. import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
        node = SDMLXMSRPrompt
        self.assertIs(NODE_CLASS_MAPPINGS['SDMLXMSRPrompt'], node)
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS['SDMLXMSRPrompt'], '🍏 SDMLX MSR Prompt')
        self.assertEqual(list(node.INPUT_TYPES()['required']), ['mlx_clip', 'global_prompt', 'local_prompt'])
        self.assertEqual(node.RETURN_TYPES, ('mlx_conditioning', 'STRING'))
        with patch('folder_paths.get_filename_list', return_value=[]):
            fields = msr.SDMLXLTX2MSRReferenceLab.INPUT_TYPES()
        self.assertEqual(fields['required']['local_prompt'], ('STRING', {'multiline': True, 'default': ''}))
        self.assertEqual(list(fields['optional']), ['profile', 'faceid_reference', 'identity_projector', 'id_strength', 'arcface_mode', 'faceid_reference_2'])

    def test_normal_deferred_conditioning_exact_strings(self):
        with patch.object(text_encoder, 'inspect_ltx2_gemma_text_encoder') as inspect:
            for global_prompt, action in [('  Image 1: person.\n', '  walks slowly.  '), ('', ''), ('ref_t2v: images', '| walks |')]:
                result, local = SDMLXMSRPrompt().encode(self.clip, global_prompt, action)
                expected = text_encoder.ltx2_conditioning_from_text(global_prompt, self.clip)
                self.assertEqual(result, expected)
                self.assertIs(result['clip'], self.clip)
                self.assertEqual(result['text'], global_prompt)
                self.assertEqual(local, action)
            self.assertTrue(inspect.called)

    def test_wrong_encoder_rejected(self):
        with self.assertRaisesRegex(ValueError, 'LTX-2 Gemma'):
            SDMLXMSRPrompt().encode({'type': 'qwen21'}, 'images', 'action')

    def test_reference_output_parity_all_profiles(self):
        model = dict(model_family='ltx2', model_dir='fixture', pipeline_contract='native_distilled')
        guide = torch.zeros(17, 32, 32, 3)
        face = torch.ones(1, 32, 32, 3)
        node = msr.SDMLXLTX2MSRReferenceLab()
        with patch.object(text_encoder, 'inspect_ltx2_gemma_text_encoder'), patch.object(msr, 'validate'):
            negative = text_encoder.ltx2_conditioning_from_text('blur', self.clip)
            for profile in (msr.AUTHOR, msr.CONDITIONING_ONLY, msr.SINGLE_FACEID):
                for global_prompt, action in [('Image 1: person.', ' walks. '), ('ref_t2v: images', '| walks |'), ('', 'walks')]:
                    old = text_encoder.ltx2_conditioning_from_text(global_prompt, self.clip)
                    new, local = SDMLXMSRPrompt().encode(self.clip, global_prompt, action)
                    old_cond = build_ltx2_video_conditioning(old, negative, 64, 128, 17, 24., 1.)
                    new_cond = build_ltx2_video_conditioning(new, negative, 64, 128, 17, 24., 1.)
                    extras = {'profile': profile}
                    if profile == msr.SINGLE_FACEID:
                        extras['faceid_reference'] = face
                    expected = node.configure(model, *old_cond, model, guide, action, **extras)
                    actual = node.configure(model, *new_cond, model, guide, local, **extras)
                    self.assert_same(actual, expected)
                    self.assertEqual(actual[3]['msr']['local_prompt'], 'walks.' if action == ' walks. ' else 'walks')

    def test_empty_or_multiple_local_prompts_still_rejected_by_reference(self):
        handle = dict(model_family='ltx2', width=64, height=64, frames=17, frame_rate=24.)
        with patch.object(text_encoder, 'inspect_ltx2_gemma_text_encoder'):
            for action in ('', ' | ', 'walk | run'):
                positive, local = SDMLXMSRPrompt().encode(self.clip, 'images', action)
                with self.assertRaisesRegex(ValueError, 'one nonempty local prompt'):
                    msr.SDMLXLTX2MSRReferenceLab().configure(handle, positive, handle, handle, handle, None, local)
