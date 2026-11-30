"""Local small MLX numerics, no trained weights/video/remote execution."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .. import ltx2_timestep_prep as prep, ltx2_sampling as sampling
from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime
activate_vendored_ltx2_runtime()
from ltx_core_mlx.model.transformer.adaln import AdaLayerNormSingle
from ltx_core_mlx.model.transformer.model import LTXModel, LTXModelConfig


class Prelude:
    config = SimpleNamespace(timestep_scale_multiplier=1000., timestep_embedding_dim=32)
    _embed_timestep_per_token = LTXModel._embed_timestep_per_token
    _adaln_per_token = LTXModel._adaln_per_token


def values(batch=1, sigma=.99375, dtype=mx.float32):
    pattern = np.array([sigma, 0., sigma*.5, sigma*.25], np.float32)
    return mx.array(np.resize(pattern, (batch, 512))).astype(dtype)


def run(model, module, times):
    return model._adaln_per_token(module, model._embed_timestep_per_token(times))


def equal(a, b):
    for x, y in zip(a, b):
        assert prep._compare(x, y)['bit_equal']


class GroupedTimestepTests(unittest.TestCase):
    def tearDown(self):
        mx.clear_cache()

    def test_opt_in_validation(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(prep.mode(), 'off')
        for value in ('off', 'verify', 'grouped'):
            with patch.dict(os.environ, {prep.FLAG:value}):
                self.assertEqual(prep.mode(), value)
        with patch.dict(os.environ, {prep.FLAG:'typo'}), self.assertRaises(ValueError):
            prep.mode()

    def test_exact_groups_preserve_batch_and_signed_zero(self):
        for dtype in (mx.float32, mx.float16, mx.bfloat16):
            t = values(2, dtype=dtype)
            t = mx.concatenate((t[:, :510], mx.array([[0., -0.],[-0., 0.]], dtype=dtype)), axis=1)
            reps, inv = prep._group_times(t)
            restored = mx.take(reps.reshape(-1), inv, axis=0).reshape(t.shape)
            self.assertTrue(prep._compare(restored, t)['bit_equal'])
            self.assertEqual(reps.dtype, dtype)
        self.assertIsNone(prep._group_times(mx.arange(1024,dtype=mx.float32)[None,:]))
        self.assertIsNone(prep._group_times(mx.full((1,512),float('nan'))))
        self.assertIsNone(prep._group_times(mx.zeros((1,16))))

    def test_real_adaln_dense_quantized_all_sigmas(self):
        for dtype, quantized in ((mx.float32,False),(mx.bfloat16,False),(mx.bfloat16,True)):
            for count in (4,9):
                mx.random.seed(42+count)
                module = AdaLayerNormSingle(64, count, timestep_dim=32)
                module.set_dtype(dtype)
                if quantized:
                    nn.quantize(module, group_size=32, bits=8)
                model = Prelude()
                worst = 0.
                exact = 0
                for batch in (1,2):
                    for sigma in sampling.STAGE1[:-1]:
                        t = values(batch, sigma)
                        baseline = run(model,module,t)
                        reports = []
                        with prep.grouped_timesteps(model,'verify',reports):
                            actual = run(model,module,t)
                        equal(actual,baseline)
                        self.assertEqual(len(reports),1)
                        self.assertEqual(reports[0]['gemm_rows'],256)
                        self.assertEqual(reports[0]['rows'],batch*512)
                        error=max(x['max_abs'] for x in reports[0]['comparison'])
                        worst=max(worst,error)
                        exact+=int(all(x['bit_equal'] for x in reports[0]['comparison']))
                        self.assertLessEqual(error, 2e-6)
                        with prep.grouped_timesteps(model,'grouped',[]):
                            candidate = run(model,module,t)
                        for a,b in zip(candidate,baseline):
                            self.assertLessEqual(prep._compare(a,b)['max_abs'],2e-6)
                        self.assertNotIn('_adaln_per_token',vars(model))
                print('AdaLN checked',str(dtype),'q8',quantized,'parameters',count,
                      'max_abs',worst,'bit_equal_cases',exact,'of',16)

    @unittest.skipUnless(os.environ.get('SDMLX_TEST_LTX_WIDE')=='1', 'explicit production-width local gate')
    def test_production_width_adaln_short_sequence(self):
        # Real video channel width, short 512-token sequence; no checkpoint.
        for count in (4,9):
            mx.random.seed(42+count)
            module=AdaLayerNormSingle(4096,count,timestep_dim=256)
            module.set_dtype(mx.bfloat16)
            model=Prelude()
            model.config=SimpleNamespace(timestep_scale_multiplier=1000.,timestep_embedding_dim=256)
            reports=[]
            for sigma in (.99375,.725):
                t=values(sigma=sigma)
                baseline=run(model,module,t)
                with prep.grouped_timesteps(model,'verify',reports):
                    actual=run(model,module,t)
                equal(actual,baseline)
            print('Production-width AdaLN',count,'params',reports)
            self.assertLessEqual(max(c['max_abs'] for r in reports for c in r['comparison']),2e-6)
            del module,baseline,actual,model
            mx.clear_cache()

    def test_verify_reports_divergence_but_returns_original(self):
        class ShapeDependentModule:
            num_params=1
            def __call__(self,x):
                return x+x.shape[0],x+x.shape[0]
        model=Prelude();module=ShapeDependentModule();t=values()
        baseline=run(model,module,t);reports=[]
        with prep.grouped_timesteps(model,'verify',reports):
            actual=run(model,module,t)
        equal(actual,baseline)
        self.assertFalse(reports[0]['comparison'][0]['bit_equal'])
        self.assertGreater(reports[0]['comparison'][0]['max_abs'],1.)

    def test_unprofitable_patterns_use_original_arrays(self):
        model = Prelude(); mx.random.seed(4)
        module = AdaLayerNormSingle(32,4,timestep_dim=32)
        for t in (mx.arange(512,dtype=mx.float32)[None,:]/512, mx.ones((2,10))):
            original = run(model,module,t); reports = []
            with prep.grouped_timesteps(model,'grouped',reports):
                candidate = run(model,module,t)
            equal(original,candidate); self.assertEqual(reports,[])

    def test_no_stale_values_after_weight_or_sigma_changes(self):
        model = Prelude(); mx.random.seed(5)
        module = AdaLayerNormSingle(64,4,timestep_dim=32)
        previous = None
        for sigma in (.7,.3):
            module.linear.bias = module.linear.bias + .125
            t=values(sigma=sigma)
            original=run(model,module,t)
            with prep.grouped_timesteps(model,'verify',[]):
                current=run(model,module,t)
            equal(original,current)
            if previous is not None:
                self.assertFalse(prep._compare(previous[0],current[0])['bit_equal'])
            previous=current

    def test_hooks_restore_existing_override_and_exceptions(self):
        model = Prelude()
        custom = lambda t: LTXModel._embed_timestep_per_token(model,t)
        model._embed_timestep_per_token=custom
        with self.assertRaisesRegex(RuntimeError,'deliberate'):
            with prep.grouped_timesteps(model,'grouped',[]):
                raise RuntimeError('deliberate')
        self.assertIs(model._embed_timestep_per_token,custom)
        self.assertNotIn('_adaln_per_token',vars(model))
        before=dict(vars(model))
        with prep.grouped_timesteps(model,'off'):
            self.assertEqual(vars(model),before)

    def test_tiny_full_faceid_forward_default_verify_and_grouped(self):
        mx.random.seed(42)
        model=LTXModel(LTXModelConfig(num_layers=1,video_dim=64,audio_dim=32,
            video_num_heads=2,audio_num_heads=2,video_head_dim=32,audio_head_dim=16,
            av_cross_num_heads=2,av_cross_head_dim=16,video_patch_channels=8,
            audio_patch_channels=8,timestep_embedding_dim=32))
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())
        wrapper=sampling.FaceIDVelocity(model,mx.ones((1,32,8))*.1,mx.zeros((1,32,3)))
        inputs=dict(video_latent=mx.random.normal((1,480,8)),audio_latent=mx.random.normal((1,4,8)),
            timestep=mx.array([.99375]),video_positions=mx.zeros((1,480,3)),
            audio_positions=mx.zeros((1,4,1)),video_text_embeds=mx.ones((1,4,64))*.1,
            audio_text_embeds=mx.ones((1,4,32))*.1)
        # Compare unmodified pre-experiment wrapper, not just two new modes.
        source=Path(__file__).resolve().parents[2]/'lab_snapshots/2026-10-15-ltx-timestep-prep/before-ltx2_sampling.py'
        tree=ast.parse(source.read_text());tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FaceIDVelocity']
        scope={'__package__':sampling.__package__}
        exec(compile(tree,str(source),'exec'),scope)
        for masked in (False,True):
            supplied=dict(inputs)
            if masked:
                supplied['video_timesteps']=mx.concatenate((mx.zeros((1,32)),
                    mx.full((1,32),.99375*.5),mx.full((1,416),.99375)),axis=1)
            baseline=scope['FaceIDVelocity'](model,wrapper.tokens,wrapper.positions)(**supplied)
            with patch.dict(os.environ,{prep.FLAG:'off'}):
                equal(wrapper(**supplied),baseline)
            with patch.dict(os.environ,{prep.FLAG:'verify'}):
                equal(wrapper(**supplied),baseline)
            with patch.dict(os.environ,{prep.FLAG:'grouped'}):
                candidate=wrapper(**supplied)
            differences=[prep._compare(a,b) for a,b in zip(candidate,baseline)]
            print('Tiny full FaceID forward','masked',masked,differences)
            self.assertLessEqual(max(d['max_abs'] for d in differences),.002)
        self.assertNotIn('_adaln_per_token',vars(model))
        self.assertNotIn('_embed_timestep_per_token',vars(model))
        self.assertNotIn('_compute_rope_freqs',vars(model))


if __name__=='__main__': unittest.main()
