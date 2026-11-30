"""Execute only selected functions from the exact author registry source.

No third-party node import/registration, models, recognition or remote access.
"""
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace
import types
import unittest
import mlx.core as mx
import numpy as np
import torch
from .. import ltx2_identity_math as math, ltx2_sampling as sampling
from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime
activate_vendored_ltx2_runtime()

SOURCE = Path(__file__).resolve().parents[2] / 'ltx2_lab/external_refs/bfsnodes-1.15.0-registry/source/ltx_identity_overlap.py'
SHA = 'a410bfe4f1b83416a04831a8bf5917e575ade8cbc333eb8ee8a5a559399128ff'


def reference():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SHA:
        raise RuntimeError('BFS 1.15.0 source drift')
    tree = ast.parse(SOURCE.read_text())
    names = {'_install_patches', '_apply_tass_layout', '_rotate_ref_block'}
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = dict(torch=torch, types=types, _dbg=lambda *a: None, _shape=lambda x: None,
              log=SimpleNamespace(info=lambda *a: None), STRATA_SLOT_WIDTH=20.)
    exec(compile(tree, str(SOURCE), 'exec'), ns)
    return ns


class BFS115Tests(unittest.TestCase):
    def test_exact_source_phase_matches_mlx(self):
        angle = np.linspace(-2, 3, 2*3*7*8, dtype=np.float32).reshape(2,3,7,8)
        c, s = np.cos(angle), np.sin(angle)
        expected = reference()['_rotate_ref_block']((torch.tensor(c),torch.tensor(s),True),3,4,2.)
        actual = math.rotate_reference_rope((mx.array(c),mx.array(s),'split'),3,4)
        for a, b in zip(actual[:2], expected[:2]):
            np.testing.assert_allclose(np.asarray(a), b.numpy(), atol=2e-6, rtol=2e-6)

    def test_actual_bfs_hooks_match_single_reference_contract(self):
        from comfy.ldm.lightricks.symmetric_patchifier import SymmetricPatchifier, latent_to_pixel_coords
        from ltx_core_mlx.utils.positions import compute_video_positions
        from ltx_core_mlx.components.patchifiers import VideoLatentPatchifier
        patchifier = SymmetricPatchifier(1, start_end=True)
        ref = torch.arange(1*4*1*2*3,dtype=torch.float32).reshape(1,4,1,2,3)/32
        video = torch.ones(1,4,2,2,3); audio = torch.ones(1,2,4)
        vt, vc = patchifier.patchify(video)
        vc = latent_to_pixel_coords(vc,(8,32,32),True)
        audio_coords = torch.zeros(1,1,2,2)
        class Model:
            vae_scale_factors=(8,32,32)
            causal_temporal_positioning=True
            patchify_proj=staticmethod(lambda x:x)
            def _process_input(self,x,*a,**kw): return [vt,audio],[vc,audio_coords],{}
            def _prepare_timestep(self,t,*a,**kw): return t
            def _prepare_positional_embeddings(self,p,*a):
                n=p[0].shape[2]
                self.raw_pe=[[(torch.ones(1,2,n,8),torch.zeros(1,2,n,8),True),object()], [object(),object()]]
                return self.raw_pe
            def _process_output(self,x,t,*a,**kw): return x,t
        model=Model();model.patchifier=patchifier
        reference()['_install_patches'](model)
        specs=[dict(latent=ref,seg_value=2.,layout='overlap',strata_slot=0)]
        x, p, _ = model._process_input(None,None,None,transformer_options={'_id_ref_specs':specs})
        self.assertIs(x[1],audio);self.assertIs(p[1],audio_coords)
        self.assertEqual(model._id_blocks,[(12,6,2.)])
        tokens,_=VideoLatentPatchifier().patchify(mx.array(ref.numpy()))
        np.testing.assert_array_equal(x[0][:,12:].numpy(),np.asarray(tokens))
        # Comfy retains patch bounds until RoPE; MLX stores their midpoints.
        coords=p[0][:,:,12:].float().mean(-1);coords[:,0]/=24.
        np.testing.assert_allclose(coords.transpose(1,2).numpy(),np.asarray(compute_video_positions(1,2,3,24.)),atol=1e-7)
        times=model._prepare_timestep(torch.tensor([.99375]),1,torch.bfloat16)
        np.testing.assert_array_equal(times.numpy(),np.array([[.99375]*12+[0.]*6],np.float32))
        pe=model._prepare_positional_embeddings(p,24.,torch.float32)
        self.assertIs(pe[0][1],model.raw_pe[0][1]);self.assertIs(pe[1],model.raw_pe[1])
        expect=math.rotate_reference_rope((mx.ones((1,2,18,8)),mx.zeros((1,2,18,8)),'split'),12,6)
        np.testing.assert_allclose(pe[0][0][0].numpy(),np.asarray(expect[0]),atol=2e-6)
        out,ts=model._process_output(x,[times,torch.ones(1,2)],None)
        self.assertEqual(out[0].shape,vt.shape);self.assertIs(out[1],audio)
        self.assertEqual(ts[0].shape,(1,12))
        # No reference leakage when the request no longer carries specs.
        x2,p2,_=model._process_input(None,None,None)
        self.assertEqual(model._id_ref_len,0);self.assertEqual(x2[0].shape,vt.shape)

    def test_exact_author_match_target_preprocessing(self):
        import comfy.utils
        tree=ast.parse(SOURCE.read_text())
        # Verify the active branch remains exactly the documented Comfy operation.
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='LTXIdentityOverlapConditioning')
        apply=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='apply')
        source=ast.unparse(apply)
        self.assertIn("comfy.utils.common_upscale(img1.movedim(-1, 1), tgt_w, tgt_h, 'bilinear', 'center')",source)
        for h,w in ((63,95),(95,63),(64,64)):
            image=torch.linspace(0,1,h*w*3).reshape(1,h,w,3)
            expected=comfy.utils.common_upscale(image.movedim(-1,1),96,64,'bilinear','center').movedim(1,-1)
            self.assertTrue(torch.equal(math.prepare_reference(image,96,64,'portrait'),expected))


if __name__ == '__main__': unittest.main()
