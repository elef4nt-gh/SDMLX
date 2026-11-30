"""Isolated candidate tests, no active sampler changes or trained weights."""
import os
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np
import torch
from comfy.ldm.lightricks import model as reference

from .release_scope import RELEASE_030
from .. import ltx2_rope_comfy as candidate
from ..ltx2_identity_math import reference_rope
from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime
activate_vendored_ltx2_runtime()
from ltx_core_mlx.model.transformer.model import LTXModel,LTXModelConfig
from ltx_core_mlx.model.transformer.attention import Attention
from ltx_core_mlx.utils.positions import compute_video_positions,compute_audio_positions
from .test_ltx_rope_comfy_numerics import array,comfy_shell,unpack_tables,reference_rotate,reference_rotate_cos_sin
from .test_ltx_bfs115 import reference as bfs_reference

SNAPSHOT=Path(__file__).resolve().parents[2]/'lab_snapshots/2026-10-17-comfy-rope-candidate'


def tiny_model():
    mx.random.seed(42)
    cfg=LTXModelConfig(num_layers=1,video_dim=64,audio_dim=32,
        video_num_heads=2,video_head_dim=32,audio_num_heads=2,audio_head_dim=16,
        av_cross_num_heads=2,av_cross_head_dim=16)
    model=LTXModel(cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    return model


def inputs():
    def supplied(shape):
        return mx.array(np.sin(np.arange(np.prod(shape),dtype=np.float32)*.173).reshape(shape)).astype(mx.bfloat16)
    return dict(video_latent=supplied((1,18,128)),audio_latent=supplied((1,9,128)),
        timestep=mx.array([.725]),video_text_embeds=supplied((1,4,64)),
        audio_text_embeds=supplied((1,4,32)),video_positions=compute_video_positions(3,2,3,50.),
        audio_positions=compute_audio_positions(9))


class ComfyRoPECandidateTests(unittest.TestCase):
    def test_01_off_never_touches_pipeline_and_mode_validation(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(candidate.mode(),'off')
            with candidate.pipeline_rope(object()):
                pass
        with patch.dict(os.environ,{candidate.FLAG:'broken'}):
            with self.assertRaises(ValueError):candidate.mode()

    def test_02_tables_match_actual_comfy_on_same_coordinates_cpu(self):
        self.check_tables_match_actual_comfy_on_same_coordinates('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(), 'Requires Apple MPS')
    def test_02_tables_match_actual_comfy_on_same_coordinates_mps(self):
        self.check_tables_match_actual_comfy_on_same_coordinates('mps')

    def check_tables_match_actual_comfy_on_same_coordinates(self, device):
        for precision in ('fp32','fp64'):
            for dtype,mdtype in (('float32',mx.float32),('bfloat16',mx.bfloat16)):
                tables=candidate.ComfyTables(precision,device,dtype)
                shell=comfy_shell('float32' if precision=='fp32' else 'float64')
                for fps in (24.,25.,50.):
                    positions=compute_video_positions(13,2,3,fps)
                    for ndim,inner,head in ((3,4096,128),(1,2048,64)):
                        pos=positions if ndim==3 else positions[...,:1]
                        maxima=[20,2048,2048][:ndim]
                        actual=tables(pos,32,head,theta=10000.,max_pos=maxima)
                        tc=torch.from_numpy(array(pos).copy()).transpose(1,2).to(device)
                        expected=shell._precompute_freqs_cis(tc,inner,getattr(torch,dtype),
                            max_pos=maxima,num_attention_heads=32,use_middle_indices_grid=False)
                        for a,b in zip(actual[:2],unpack_tables(expected)[:2]):
                            self.assertEqual(a.dtype,mdtype)
                            np.testing.assert_array_equal(array(a),array(b))
                        q=np.sin(np.arange(32*pos.shape[1]*head,dtype=np.float32)*.173).reshape(1,32,-1,head)
                        actual_q=candidate.split_rotate(mx.array(q).astype(mdtype),*actual[:2])
                        expected_q=reference_rotate(torch.from_numpy(q).to(device=device,dtype=getattr(torch,dtype)),expected)
                        if mdtype==mx.bfloat16:
                            np.testing.assert_array_equal(array(actual_q),array(expected_q))
                        else:
                            np.testing.assert_allclose(array(actual_q),array(expected_q),rtol=0,atol=3e-7)

    def test_03_split_rotation_matches_comfy_rounding_cpu(self):
        self.check_split_rotation_matches_comfy_rounding('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(), 'Requires Apple MPS')
    def test_03_split_rotation_matches_comfy_rounding_mps(self):
        self.check_split_rotation_matches_comfy_rounding('mps')

    def check_split_rotation_matches_comfy_rounding(self, device):
        for dtype,mdtype in ((torch.float32,mx.float32),(torch.bfloat16,mx.bfloat16)):
            for head in (64,128):
                shape=(1,32,65,head)
                index=np.arange(np.prod(shape),dtype=np.float32).reshape(shape)
                for trig in (np.sin,np.cos):
                    values=trig(index*.173)
                    angle=np.sin(index[...,:head//2]*.071)*3.1
                    q=torch.from_numpy(values).to(device=device,dtype=dtype)
                    c=torch.from_numpy(np.cos(angle)).to(device=device,dtype=dtype)
                    s=torch.from_numpy(np.sin(angle)).to(device=device,dtype=dtype)
                    actual=candidate.split_rotate(mx.array(values).astype(mdtype),
                        mx.array(array(c)).astype(mdtype),mx.array(array(s)).astype(mdtype))
                    expected=reference_rotate_cos_sin(q,c,s)
                    error=float(np.max(np.abs(array(actual)-array(expected))))
                    print('comfy_candidate_rotation',dict(device=device,dtype=str(dtype),head=head,max_abs=error))
                    if mdtype==mx.bfloat16:
                        np.testing.assert_array_equal(array(actual),array(expected))
                    else:
                        np.testing.assert_allclose(array(actual),array(expected),rtol=0,atol=3e-7)

    def test_04_instance_hooks_native_aba_weight_identity_and_failure_cleanup_cpu(self):
        self.check_instance_hooks_native_aba_weight_identity_and_failure_cleanup('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(), 'Requires Apple MPS')
    def test_04_instance_hooks_native_aba_weight_identity_and_failure_cleanup_mps(self):
        self.check_instance_hooks_native_aba_weight_identity_and_failure_cleanup('mps')

    def check_instance_hooks_native_aba_weight_identity_and_failure_cleanup(self, device):
        model=tiny_model();kw=inputs()
        before=model(**kw);mx.eval(before)
        weights=dict(tree_flatten(model.parameters()))
        block=model.transformer_blocks[0]
        names=('attn1','audio_attn1','attn2','audio_attn2','audio_to_video_attn','video_to_audio_attn')
        original={name:getattr(block,name) for name in names}
        audit=[]
        with candidate.model_rope(model,'fp64',device=device,audit=audit):
            self.assertIs(block.attn2,original['attn2'])
            self.assertIs(block.audio_attn2,original['audio_attn2'])
            for name in ('attn1','audio_attn1','audio_to_video_attn','video_to_audio_attn'):
                module=getattr(block,name)
                self.assertIs(type(module).__call__.__code__,Attention.__call__.__code__)
                self.assertIs(module.to_q,original[name].to_q)
                self.assertIs(module.q_norm,original[name].q_norm)
            during=dict(tree_flatten(model.parameters()))
            self.assertEqual(set(weights),set(during))
            self.assertTrue(all(weights[k] is during[k] for k in weights))
            changed=model(**kw);mx.eval(changed)
        self.assertEqual(len(audit),4)
        self.assertTrue(all(getattr(block,n) is original[n] for n in names))
        self.assertNotIn('_compute_rope_freqs',vars(model))
        after=model(**kw);mx.eval(after)
        for a,b in zip(before,after):np.testing.assert_array_equal(array(a),array(b))
        self.assertTrue(any(not np.array_equal(array(a),array(b)) for a,b in zip(before,changed)))
        with self.assertRaisesRegex(RuntimeError,'diagnostic failure'):
            with candidate.model_rope(model,'fp32',device='cpu'):
                raise RuntimeError('diagnostic failure')
        self.assertTrue(all(getattr(block,n) is original[n] for n in names))
        self.assertNotIn('_compute_rope_freqs',vars(model))
        for a,b in zip(before,model(**kw)):np.testing.assert_array_equal(array(a),array(b))

    def test_05_pipeline_cached_and_new_model_loader_restore(self):
        for cached in (False,True):
            model=tiny_model()
            loader=lambda *args,**kw:model
            pipe=SimpleNamespace(dit=model if cached else None,
                _load_transformer_with_optional_streaming=loader)
            original=model.transformer_blocks[0].attn1
            with candidate.pipeline_rope(pipe,'fp32',device='cpu'):
                if not cached:pipe.dit=pipe._load_transformer_with_optional_streaming('fixture')
                self.assertIsNot(model.transformer_blocks[0].attn1,original)
                self.assertIs(pipe._load_transformer_with_optional_streaming('same'),model)
            self.assertIs(pipe._load_transformer_with_optional_streaming,loader)
            self.assertIs(model.transformer_blocks[0].attn1,original)
            self.assertNotIn('_compute_rope_freqs',vars(model))

    def test_06_faceid_phase_on_candidate_tables_cpu(self):
        self.check_faceid_phase_on_candidate_tables('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(), 'Requires Apple MPS')
    def test_06_faceid_phase_on_candidate_tables_mps(self):
        self.check_faceid_phase_on_candidate_tables('mps')

    def check_faceid_phase_on_candidate_tables(self, device):
        rotate=bfs_reference()['_rotate_ref_block']
        model=tiny_model()
        positions=compute_video_positions(3,2,3,50.)
        # Use exact same native positions in both reference table generators.
        for precision in ('fp32','fp64'):
            with candidate.model_rope(model,precision,device=device):
                base=model._compute_rope_freqs(positions,32,128)
                with reference_rope(model,12,6):
                    actual=model._compute_rope_freqs(positions,32,128)
                expected=rotate((torch.from_numpy(array(base[0])).to(device=device,dtype=torch.bfloat16),
                    torch.from_numpy(array(base[1])).to(device=device,dtype=torch.bfloat16),True),12,6,2.)
                for a,b in zip(actual[:2],expected[:2]):
                    error=float(np.max(np.abs(array(a)-array(b))))
                    print('candidate_faceid_phase',precision,error)
                    np.testing.assert_array_equal(array(a),array(b))

    def test_07_quantized_weights_are_shared_not_copied_or_mutated(self):
        import mlx.nn as nn
        model=tiny_model();nn.quantize(model,group_size=32,bits=8)
        weights=dict(tree_flatten(model.parameters()))
        with candidate.model_rope(model,'fp32',device='cpu'):
            during=dict(tree_flatten(model.parameters()))
            self.assertEqual(set(weights),set(during))
            self.assertTrue(all(weights[k] is during[k] for k in weights))
            result=model(**inputs());mx.eval(result)
        after=dict(tree_flatten(model.parameters()))
        self.assertTrue(all(weights[k] is after[k] for k in weights))

    @unittest.skipIf(RELEASE_030, "Development MSR or historical unpromoted candidate contract")
    def test_08_unapplied_runtime_copies_only_add_explicit_contexts(self):
        for filename,expected in (('ltx2_runtime.py',2),('ltx2_msr_runtime.py',1)):
            before=ast.parse((SNAPSHOT/'before'/filename).read_text())
            current=ast.parse((SNAPSHOT/'candidate'/filename).read_text())
            removed=[]
            class RemoveDiagnostic(ast.NodeTransformer):
                def visit_ImportFrom(self,node):
                    if node.module=='ltx2_rope_comfy':
                        removed.append('import');return None
                    return node
                def visit_With(self,node):
                    keep=[]
                    for item in node.items:
                        expression=item.context_expr
                        if (isinstance(expression,ast.Call) and
                                isinstance(expression.func,ast.Name) and
                                expression.func.id=='_diagnostic_rope'):
                            self_outer.assertEqual(ast.dump(expression),
                                ast.dump(ast.parse('_diagnostic_rope(pipeline)',mode='eval').body))
                            removed.append('context')
                        else:
                            keep.append(item)
                    node.items=keep
                    return self.generic_visit(node)
            self_outer=self
            normalized=RemoveDiagnostic().visit(current)
            self.assertEqual(removed.count('import'),1)
            self.assertEqual(removed.count('context'),expected)
            self.assertEqual(ast.dump(normalized),ast.dump(before))
            self.assertEqual((SNAPSHOT/'before'/filename).read_bytes(),
                             (Path(__file__).parents[1]/filename).read_bytes())

    @unittest.skipIf(RELEASE_030, "Development MSR or historical unpromoted candidate contract")
    def test_09_sampler_signature_changes_without_new_widgets(self):
        from .. import ltx2_nodes as native
        path=SNAPSHOT/'candidate/ltx2_nodes.py'
        spec=importlib.util.spec_from_file_location('sdmlx_dev._rope_nodes_candidate',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.assertEqual(native.SDMLXLTX2Sampler.INPUT_TYPES(),module.SDMLXLTX2Sampler.INPUT_TYPES())
        with patch.dict(os.environ,{candidate.FLAG:'off'}):
            first=module.SDMLXLTX2Sampler.IS_CHANGED()
        with patch.dict(os.environ,{candidate.FLAG:'fp32'}):
            second=module.SDMLXLTX2Sampler.IS_CHANGED()
        self.assertNotEqual(first,second)
        before=ast.parse((SNAPSHOT/'before/ltx2_nodes.py').read_text())
        current=ast.parse(path.read_text())
        cls=next(n for n in current.body if isinstance(n,ast.ClassDef) and n.name=='SDMLXLTX2Sampler')
        cls.body=[n for n in cls.body if not isinstance(n,ast.FunctionDef) or n.name!='IS_CHANGED']
        self.assertEqual(ast.dump(current),ast.dump(before))

    def test_10_pipeline_failure_and_inherited_loader_restore(self):
        model=tiny_model()
        original=model.transformer_blocks[0].attn1
        class Pipeline:
            dit=model
            def _load_transformer_with_optional_streaming(self,*args):
                if args[0]=='fail':raise RuntimeError('loader failed')
                return model
        pipe=Pipeline()
        for loader_fails in (False,True):
            with self.assertRaises(RuntimeError):
                with candidate.pipeline_rope(pipe,'fp32',device='cpu'):
                    if loader_fails:pipe._load_transformer_with_optional_streaming('fail')
                    raise RuntimeError('body failed')
            self.assertNotIn('_load_transformer_with_optional_streaming',vars(pipe))
            self.assertNotIn('_compute_rope_freqs',vars(model))
            self.assertIs(model.transformer_blocks[0].attn1,original)
            self.assertIs(pipe._load_transformer_with_optional_streaming('ok'),model)

    @unittest.skipIf(RELEASE_030, "Development MSR or historical unpromoted candidate contract")
    def test_11_actual_two_stage_msr_hybrid_arcface_euler_cfgpp(self):
        from ltx_pipelines_mlx import DistilledPipeline
        from . import test_ltx_msr as fixtures
        original=DistilledPipeline.generate_two_stage
        def diagnostic(pipe,*args,**kwargs):
            with candidate.pipeline_rope(pipe,'fp32',device='cpu'):
                return original(pipe,*args,**kwargs)
        fixture=fixtures.MSRTests()
        # Existing cold/warm, both stages, negative branch, two references,
        # ArcFace and failure/cleanup gates exercise the actual native loop.
        with patch.object(DistilledPipeline,'generate_two_stage',diagnostic), \
             patch.dict(os.environ,{'SDMLX_MSR_CONTROL_BEFORE':''}):
            for resolution in ('Full','Half → Full'):
                for hybrid,arcface in ((False,False),(True,False),(True,True)):
                    with self.subTest(resolution=resolution,hybrid=hybrid,arcface=arcface):
                        fixture.test_shared_native_pipeline_both_reference_sizes_nag_reuse_and_cleanup(
                            hybrid=hybrid,arcface=arcface,second=hybrid,resolution=resolution,
                            methods=('euler_ancestral_cfg_pp','euler_ancestral_cfg_pp') if arcface else None)

    @unittest.skipIf(RELEASE_030, "Development MSR or historical unpromoted candidate contract")
    def test_12_candidate_author_body_uses_context_and_restores(self):
        from .. import ltx2_msr_runtime as author
        from . import test_ltx_msr as fixtures
        # Execute the candidate function body using the existing fixture's
        # live module globals so its normal codec/asset stubs still apply.
        source=SNAPSHOT/'candidate/ltx2_msr_runtime.py'
        fn=next(n for n in ast.parse(source.read_text()).body
                if isinstance(n,ast.FunctionDef) and n.name=='_run_msr_pipeline')
        code=compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec')
        scope={};exec(code,author.__dict__,scope)
        audit=[]
        def context(pipe):return candidate.pipeline_rope(pipe,'fp32',device='cpu',audit=audit)
        with patch.object(author,'_run_msr_pipeline',scope['_run_msr_pipeline']), \
             patch.dict(author.__dict__,{'_diagnostic_rope':context}):
            fixtures.MSRTests().test_full_orchestrator_with_tiny_native_dit()
        self.assertTrue(audit)


if __name__=='__main__':unittest.main()
