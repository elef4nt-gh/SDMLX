"""Diagnostic only: actual local Comfy AV coordinates/RoPE against native MLX.

No DiT constructors, weights, model generation or production monkeypatches.
Raw precision errors are recorded, not hidden behind permissive parity claims.
Run with COMFYUI_ROOT and optionally SDMLX_ROPE_REPORT for JSON evidence.
"""
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import mlx.core as mx
import numpy as np
import torch

from comfy.ldm.lightricks import model as comfy_model, av_model
from comfy.ldm.lightricks.symmetric_patchifier import (
    SymmetricPatchifier, AudioPatchifier, latent_to_pixel_coords,
)
from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime
from ..ltx2_identity_math import rotate_reference_rope
from .test_ltx_bfs115 import reference as bfs_reference

activate_vendored_ltx2_runtime()
from ltx_core_mlx.utils.positions import compute_video_positions, compute_audio_positions
from ltx_core_mlx.model.transformer.model import LTXModel, LTXModelConfig
from ltx_core_mlx.model.transformer import rope


REPORT = []


def array(value):
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().numpy()
    return np.asarray(value.astype(mx.float32))


def unpack_tables(prepared):
    """Normalize actual Comfy API layouts; never replace reference arithmetic."""
    if len(prepared) == 3:
        return prepared
    matrix,split = prepared
    return matrix[...,0,0].transpose(1,2),matrix[...,1,0].transpose(1,2),split


def reference_rotate(q, prepared):
    if len(prepared) == 3:
        return comfy_model.apply_rotary_emb(q,prepared)
    return comfy_model.apply_rotary_emb(q.transpose(1,2).contiguous(),prepared).transpose(1,2)


def reference_rotate_cos_sin(q,c,s):
    # Select API from actual table preparation, not Comfy version strings.
    shell = comfy_shell('float32')
    probe=shell._precompute_freqs_cis(torch.zeros(1,1,1,device=q.device),
        dim=64,out_dtype=q.dtype,max_pos=[20],num_attention_heads=1,
        use_middle_indices_grid=False)
    if len(probe) == 3:
        return reference_rotate(q,(c,s,True))
    packed=torch.stack((c,-s,s,c),dim=-1).reshape(*c.shape,2,2).transpose(1,2)
    return reference_rotate(q,(packed,True))


def metric(label, actual, expected, **contract):
    a, b = array(actual), array(expected)
    if a.shape != b.shape:
        raise AssertionError((label, a.shape, b.shape))
    delta = a.astype(np.float64) - b.astype(np.float64)
    item = dict(label=label, shape=list(a.shape), max_abs=float(np.abs(delta).max()),
        rms=float(np.sqrt(np.mean(delta**2))), different_fraction=float(np.mean(a != b)),
        finite=bool(np.isfinite(a).all() and np.isfinite(b).all()), **contract)
    REPORT.append(item)
    if not item['finite']:
        raise AssertionError(item)
    return item


def video_coords(frames, height, width):
    coords = SymmetricPatchifier(1, start_end=True).get_latent_coords(
        frames, height, width, 1, torch.device('cpu'))
    return latent_to_pixel_coords(coords, (8, 32, 32), causal_fix=True)


def audio_coords(tokens):
    return AudioPatchifier(1, start_end=True).patchify(torch.zeros(1, 8, tokens, 16))[1]


def midpoint(coords, fps=None):
    coords = coords.float().clone()
    if fps is not None:
        coords[:, 0] *= 1. / fps
    return coords.mean(-1).transpose(1, 2).contiguous()


def comfy_shell(precision):
    # Bypass all weight constructors but run real inherited preparation methods.
    model = av_model.LTXAVModel.__new__(av_model.LTXAVModel)
    torch.nn.Module.__init__(model)
    model.inner_dim = 4096
    model.audio_inner_dim = model.audio_cross_attention_dim = 2048
    model.num_attention_heads = model.audio_num_attention_heads = 32
    model.positional_embedding_max_pos = [20, 2048, 2048]
    model.audio_positional_embedding_max_pos = [20]
    model.use_middle_indices_grid = True
    model.split_positional_embedding = comfy_model.LTXRopeType.SPLIT
    model.freq_grid_generator = (comfy_model.generate_freq_grid_pytorch
        if precision == 'float32' else comfy_model.generate_freq_grid_np)
    return model


def sparse_indices(frames, height, width):
    spatial = sorted({0, width-1, (height//2)*width+width//2,
                      (height-1)*width, height*width-1})
    return np.array([f*height*width+s for f in range(frames) for s in spatial])


def native_freq(positions, heads, dim, maxima=None):
    return LTXModel._compute_rope_freqs(SimpleNamespace(config=LTXModelConfig()),
        positions, heads, dim, max_pos_override=maxima)


class TemporalRoPENumericsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        REPORT.clear()

    @classmethod
    def tearDownClass(cls):
        # Evidence output only, never a checkpoint or production source edit.
        if os.environ.get('SDMLX_ROPE_REPORT'):
            import inspect
            paths = [Path(comfy_model.__file__), Path(av_model.__file__),
                     Path(inspect.getfile(SymmetricPatchifier)),
                     Path(inspect.getfile(compute_video_positions)),
                     Path(inspect.getfile(LTXModel)), Path(rope.__file__), Path(__file__)]
            data = dict(contract='local-no-weights-diagnostic',
                exact_rope_parity_claim=False,
                source_hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                torch_version=torch.__version__, mlx_version=version('mlx'),
                mps_available=torch.backends.mps.is_available(), metrics=REPORT)
            Path(os.environ['SDMLX_ROPE_REPORT']).write_text(json.dumps(data, indent=2)+'\n')
        for label in sorted({row['label'] for row in REPORT}):
            rows = [r for r in REPORT if r['label'] == label]
            print('rope_numeric', json.dumps(dict(label=label, cases=len(rows),
                max_abs=max(r['max_abs'] for r in rows), max_rms=max(r['rms'] for r in rows))))
        mx.clear_cache()

    def test_01_full_half_causal_video_and_audio_coordinates(self):
        for pixels in (1, 9, 97, 121, 193):
            frames = (pixels-1)//8+1
            for height, width in ((22, 14), (11, 7), (40, 22), (20, 11)):
                coords = video_coords(frames, height, width)
                for fps in (24., 25., 50.):
                    expected = midpoint(coords, fps)
                    actual = compute_video_positions(frames, height, width, frame_rate=fps)
                    row = metric('video_coordinates', actual, expected,
                        pixels=pixels, fps=fps, height=height, width=width)
                    self.assertLessEqual(row['max_abs'], 2e-6)
                    np.testing.assert_array_equal(array(actual)[..., 1:], array(expected)[..., 1:])
                    # First latent center is half a pixel-frame, not frame8/2.
                    self.assertAlmostEqual(float(actual[0, 0, 0]), .5/fps, places=7)
        for tokens in (1, 9, 49, 97, 127):
            row = metric('audio_coordinates', compute_audio_positions(tokens),
                         midpoint(audio_coords(tokens)), tokens=tokens)
            self.assertLessEqual(row['max_abs'], 1e-6)

    def test_02_actual_av_preparation_and_rotation(self):
        # Every temporal latent, sparse corners/center at real spatial extents.
        for fps in (24., 25., 50.):
            for height, width in ((22, 14), (40, 22)):
                idx = sparse_indices(13, height, width)
                vc = video_coords(13, height, width)[:, :, idx]
                vp = compute_video_positions(13, height, width, fps)[:, mx.array(idx, dtype=mx.int32)]
                ac = audio_coords(math.ceil(97/fps*25))
                ap = compute_audio_positions(ac.shape[2])
                for precision in ('float32', 'float64'):
                    shell = comfy_shell(precision)
                    for dtype, mdtype in ((torch.float32, mx.float32), (torch.bfloat16, mx.bfloat16)):
                        expected = shell._prepare_positional_embeddings([vc, ac], fps, dtype)
                        actual = [native_freq(vp, 32, 128), native_freq(ap, 32, 64, [20]),
                                  native_freq(vp[..., :1], 32, 64, [20]), native_freq(ap, 32, 64, [20])]
                        pairs = [expected[0][0], expected[1][0], expected[0][1], expected[1][1]]
                        for name, pe, ref in zip(('video', 'audio', 'video_cross', 'audio_cross'), actual, pairs):
                            normalized = unpack_tables(ref)
                            contract = dict(fps=fps, height=height, width=width,
                                precision=precision, dtype=str(dtype), modality=name)
                            for part in range(2):
                                metric('effective_cos_sin', pe[part].astype(mdtype), normalized[part],
                                       part=part, **contract)
                            n, heads, half = pe[0].shape[2], pe[0].shape[1], pe[0].shape[3]
                            # Identical deterministic Q/K, no independent backend RNGs.
                            values = np.sin(np.arange(heads*n*half*2, dtype=np.float32)*.173)
                            values = values.reshape(1, heads, n, half*2)
                            q = torch.from_numpy(values.copy()).to(dtype)
                            mq = mx.array(values).astype(mdtype)
                            result = rope.apply_rope_split(mq, pe[0], pe[1])
                            target = reference_rotate(q, ref)
                            metric('rotated_qk', result, target, **contract)
                            # Separate arithmetic from frequency/trig differences.
                            mc, ms = mx.array(array(normalized[0])).astype(mdtype), mx.array(array(normalized[1])).astype(mdtype)
                            matched = rope.apply_rope_split(mq, mc, ms)
                            metric('rotation_identical_cos_sin', matched, target, **contract)

    def test_03_frequency_grid_angles_and_matched_grid_isolation(self):
        for dims, inner in ((3, 4096), (1, 2048)):
            maxima = [20, 2048, 2048][:dims]
            positions = compute_video_positions(13, 2, 3, 50.)
            positions = positions if dims == 3 else positions[..., :1]
            tc = torch.from_numpy(array(positions)).transpose(1, 2)
            mi = rope.generate_freq_grid(10000., dims, inner)
            mf = rope.compute_freqs(mi, positions, maxima)
            for precision, fn in (('float32', comfy_model.generate_freq_grid_pytorch),
                                  ('float64', comfy_model.generate_freq_grid_np)):
                ti = fn(10000., dims, inner, torch.device('cpu'))
                tf = comfy_model.generate_freqs(ti, tc, maxima, False)
                metric('frequency_grid', mi, ti, dims=dims, precision=precision)
                metric('frequency_angles', mf, tf, dims=dims, precision=precision)
                matched = comfy_model.generate_freqs(torch.from_numpy(array(mi)), tc, maxima, False)
                row = metric('angles_identical_grid', mf, matched, dims=dims, precision=precision)
                self.assertLessEqual(row['max_abs'], .004)
                metric('trig_identical_angles', mx.cos(mf), torch.cos(torch.from_numpy(array(mf))),
                       dims=dims, precision=precision)

    def test_04_reference_ranges_and_actual_bfs_phase(self):
        rotate = bfs_reference()['_rotate_ref_block']
        for fps in (25., 50.):
            main = compute_video_positions(13, 2, 3, fps)
            for ref_frames in (1, 2, 9):
                refs = compute_video_positions(ref_frames, 2, 3, fps)
                positions = mx.concatenate((main, refs), axis=1)
                tc = torch.cat((video_coords(13, 2, 3), video_coords(ref_frames, 2, 3)), dim=2)
                metric('appended_reference_coordinates', positions, midpoint(tc, fps),
                       fps=fps, reference_frames=ref_frames)
                pe = native_freq(positions, 32, 128)
                expected = comfy_shell('float32')._prepare_positional_embeddings(
                    [tc, audio_coords(49)], fps, torch.float32)[0][0]
                expected = unpack_tables(expected)
                for part in range(2):
                    metric('appended_reference_cos_sin', pe[part], expected[part],
                           fps=fps, reference_frames=ref_frames, part=part)
                # MSR guides do not receive the FaceID source phase.
                if ref_frames == 9:
                    continue
                # Actual BFS phase on identical base cos/sin isolates phase math.
                phased = rotate_reference_rope(pe, main.shape[1], refs.shape[1])
                phase_ref = rotate((torch.from_numpy(array(pe[0])), torch.from_numpy(array(pe[1])), True),
                    main.shape[1], refs.shape[1], 2.)
                for part in range(2):
                    np.testing.assert_array_equal(array(phased[part])[..., :main.shape[1], :],
                                                  array(pe[part])[..., :main.shape[1], :])
                    row = metric('reference_phase_identical_base', phased[part], phase_ref[part],
                                 fps=fps, reference_frames=ref_frames, part=part)
                    self.assertLessEqual(row['max_abs'], 2e-6)

    @unittest.skipUnless(torch.backends.mps.is_available(), 'local MPS unavailable')
    def test_05_actual_comfy_mps_backend(self):
        # Same numerical contract on the local Apple PyTorch backend as well
        # as the independent CPU oracle. Still only small coordinate/Q tensors.
        for fps in (24., 25., 50.):
            vc = video_coords(13, 2, 3).to('mps')
            ac = audio_coords(math.ceil(97/fps*25)).to('mps')
            vp = compute_video_positions(13, 2, 3, fps)
            ap = compute_audio_positions(ac.shape[2])
            for precision in ('float32', 'float64'):
                shell = comfy_shell(precision)
                for dtype, mdtype in ((torch.float32, mx.float32), (torch.bfloat16, mx.bfloat16)):
                    expected = shell._prepare_positional_embeddings([vc, ac], fps, dtype)
                    actual = [native_freq(vp, 32, 128), native_freq(ap, 32, 64, [20]),
                              native_freq(vp[..., :1], 32, 64, [20]), native_freq(ap, 32, 64, [20])]
                    pairs = [expected[0][0], expected[1][0], expected[0][1], expected[1][1]]
                    for name, pe, ref in zip(('video','audio','video_cross','audio_cross'),actual,pairs):
                        normalized = unpack_tables(ref)
                        contract = dict(fps=fps, precision=precision, dtype=str(dtype),
                                        modality=name, device='mps')
                        for part in range(2):
                            metric('mps_effective_cos_sin',pe[part].astype(mdtype),normalized[part],part=part,**contract)
                        shape = (1,pe[0].shape[1],pe[0].shape[2],pe[0].shape[3]*2)
                        values = np.sin(np.arange(math.prod(shape),dtype=np.float32)*.173).reshape(shape)
                        mq = mx.array(values).astype(mdtype)
                        q = torch.from_numpy(values.copy()).to(device='mps',dtype=dtype)
                        expected_q = reference_rotate(q,ref)
                        metric('mps_rotated_qk',rope.apply_rope_split(mq,pe[0],pe[1]),expected_q,**contract)
                        mc,ms = mx.array(array(normalized[0])).astype(mdtype),mx.array(array(normalized[1])).astype(mdtype)
                        metric('mps_rotation_identical_cos_sin',rope.apply_rope_split(mq,mc,ms),expected_q,**contract)
        torch.mps.synchronize()
        torch.mps.empty_cache()

    def test_06_wrong_fps_positive_control_is_detectable(self):
        # Show the diagnostic would detect the suspected hidden25fps time base.
        expected = midpoint(video_coords(13, 2, 3), 50.)
        wrong = compute_video_positions(13, 2, 3, 25.)
        row = metric('wrong25_for50_positive_control',wrong,expected)
        self.assertGreater(row['max_abs'],1.)
        np.testing.assert_allclose(array(wrong)[...,0],2*array(expected)[...,0],atol=1e-6)


if __name__ == '__main__':
    unittest.main()
