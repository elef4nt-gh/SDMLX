"""NAG-only ablation; existing tiny native orchestrator, no checkpoint/video."""
import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from .release_scope import RELEASE_030

if RELEASE_030:
    raise unittest.SkipTest("Development-only module: ltx_msr_nag_toggle")

from .. import ltx2_msr as msr, ltx2_msr_runtime as runtime, ltx2_sampling as sampling
from ..ltx2_msr_math import NAGAttention
from . import test_ltx_msr as fixtures


class NAGToggleTests(unittest.TestCase):
    tearDown = fixtures.MSRTests.tearDown

    def test_existing_schema_and_configure_old_default_on_off_and_no_input_mutation(self):
        handle=dict(type='ltx2',model_family='ltx2',model_dir='fixture',pipeline_contract='native_distilled')
        text=handle|dict(text='references')
        latent=handle|dict(width=64,height=128,frames=17,frame_rate=24.)
        args=(handle,text,text,latent,handle,torch.zeros(17,64,64,3),'action')
        with patch.object(msr,'validate'), patch(msr.__package__+'.ltx2_identity_projector.describe',return_value=None):
            for profile in (msr.AUTHOR,msr.CONDITIONING_ONLY,msr.SINGLE_FACEID):
                omitted=msr.SDMLXLTX2MSRReferenceLab().configure(*args,profile=profile)
                on=msr.SDMLXLTX2MSRReferenceLab().configure(*args,profile=profile,nag_enabled=True)
                off=msr.SDMLXLTX2MSRReferenceLab().configure(*args,profile=profile,nag_enabled=False)
                self.assertIs(omitted[3]['msr']['nag_enabled'],True)
                self.assertIs(on[3]['msr']['nag_enabled'],True)
                self.assertIs(off[3]['msr']['nag_enabled'],False)
                self.assertEqual(on[1:3],off[1:3])
                self.assertIs(on[3]['msr']['reference'],off[3]['msr']['reference'])
            for bad in ('False',None,0,1):
                with self.assertRaisesRegex(ValueError,'nag_enabled'):
                    msr.SDMLXLTX2MSRReferenceLab().configure(*args,nag_enabled=bad)
        self.assertNotIn('msr',latent)
        self.assertNotIn('msr_contract',handle)

    def test_off_never_installs_nag_on_positive_or_negative_but_restores_default_on(self):
        import mlx.core as mx
        originals=(object(),object())
        block=SimpleNamespace(attn2=originals[0],audio_attn2=originals[1])
        model=SimpleNamespace(transformer_blocks=[block])
        control=runtime.MSRControl(sampling.sampling_plan('distilled'),{'msr':{'nag_enabled':False}},42,'p','n')
        control._stage_model=model;control.contexts=(None,None,mx.zeros((1,1,4)),mx.zeros((1,1,4)))
        observed=[]
        def base(owner,stage,**kwargs):
            observed.append(isinstance(block.attn2,NAGAttention))
            with owner.prediction_context(negative=True):
                self.assertIs(block.attn2,originals[0])
                self.assertIs(block.audio_attn2,originals[1])
            if kwargs.get('fail'): raise RuntimeError('cancel')
            return 'result'
        with patch.object(sampling.DistilledControl,'denoise',base):
            self.assertEqual(control.denoise(1),'result')
            control.latent['msr']['nag_enabled']=True
            self.assertEqual(control.denoise(2),'result')
            self.assertIs(block.attn2,originals[0])
            for enabled in (False,True):
                control.latent['msr']['nag_enabled']=enabled
                with self.assertRaisesRegex(RuntimeError,'cancel'):
                    control.denoise(1,fail=True)
                self.assertIs(block.attn2,originals[0])
                self.assertIs(block.audio_attn2,originals[1])
        self.assertEqual(observed,[False,True,False,True])

    def test_off_native_full_half_msr_hybrid_arcface_and_warm_toggle(self):
        for resolution in ('Full','Half → Full'):
            for hybrid,arcface in ((False,False),(True,False),(True,True)):
                with self.subTest(resolution=resolution,hybrid=hybrid,arcface=arcface):
                    fixtures.MSRTests.test_shared_native_pipeline_both_reference_sizes_nag_reuse_and_cleanup(
                        self,hybrid=hybrid,arcface=arcface,resolution=resolution,
                        recipe_mode='distilled',nag_enabled=False)

    def test_on_native_comfy_matches_saved_predecessor(self):
        for resolution in ('Full','Half → Full'):
            fixtures.MSRTests.test_shared_native_pipeline_both_reference_sizes_nag_reuse_and_cleanup(
                self,hybrid=True,resolution=resolution,recipe_mode='distilled',nag_enabled=True)

    def test_off_cfgpp_both_stages_native_guide_and_faceid(self):
        for resolution in ('Full','Half → Full'):
            fixtures.MSRTests.test_shared_native_pipeline_both_reference_sizes_nag_reuse_and_cleanup(
                self,hybrid=True,resolution=resolution,
                methods=('euler_ancestral_cfg_pp','euler_ancestral_cfg_pp'),nag_enabled=False)

    def test_author_off_keeps_eight_steps_codecs_cache_and_metadata(self):
        fixtures.MSRTests.test_full_orchestrator_with_tiny_native_dit(self,nag_enabled=False)

    def test_shared_runtime_only_changes_msr_reporting(self):
        # The shared runner may report OFF, never alter working FaceID math.
        from .. import ltx2_runtime as shared
        before=Path(__file__).resolve().parents[2]/'lab_snapshots/2026-10-17-msr-optional-nag/before/ltx2_runtime.py'
        def tree(path):
            root=ast.parse(path.read_text())
            expected=ast.parse('{"nag_enabled": msr_recipe.get("nag_enabled", True)} if msr_recipe else {}',mode='eval').body
            expected_test=ast.parse('msr_recipe.get("nag_enabled", True)',mode='eval').body
            changes=0
            for call in (n for n in ast.walk(root) if isinstance(n,ast.Call)):
                for keyword in list(call.keywords):
                    if keyword.arg=='nag' and isinstance(keyword.value,ast.IfExp):
                        self.assertEqual(ast.dump(keyword.value.test),ast.dump(expected_test))
                        self.assertIsNone(keyword.value.orelse.value)
                        keyword.value=keyword.value.body
                        changes+=1
                    elif keyword.arg is None and ast.dump(keyword.value)==ast.dump(expected):
                        call.keywords.remove(keyword)
                        changes+=1
            self.assertEqual(changes,0 if path==before else 2)
            return ast.dump(root,include_attributes=False)
        self.assertEqual(tree(Path(shared.__file__)),tree(before))


if __name__=='__main__':
    unittest.main()
