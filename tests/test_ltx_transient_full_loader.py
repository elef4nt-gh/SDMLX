"""Transient Dev+DMD must implement the native Full/Half load contract."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from .. import ltx2_runtime as runtime


class TransientLoaderTests(unittest.TestCase):
    def test_cold_full_warm_half_and_low_memory_upscaler_reload(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);base=root/'base';base.touch();donor=root/'donor'
            calls=[]
            pipe=SimpleNamespace(model_dir=root,dit=None,upsampler=None,_loaded=False,low_ram_streaming=False)
            pipe._load_transformer_with_optional_streaming=lambda path:(calls.append(('dit',path)) or object())
            pipe._load_vae_encoder=lambda:calls.append(('vae',))
            def up():
                calls.append(('up',pipe.model_dir));pipe.upsampler=object()
            pipe._load_upsampler=up
            with patch.object(runtime,'_transient_dmd_upscaler_dir',return_value=donor):
                runtime._install_transient_dmd_loader(pipe,{'transformer':str(base)})
            pipe.load(full_resolution=True);dit=pipe.dit
            self.assertEqual(calls,[('dit',base.resolve()),('vae',)])
            self.assertIsNone(pipe.upsampler)
            pipe.load(full_resolution=True);self.assertEqual(len(calls),2)
            pipe.load();self.assertEqual(calls[-1],('up',donor))
            self.assertIs(pipe.dit,dit);self.assertEqual(pipe.model_dir,root)
            pipe.load();self.assertEqual(len(calls),3)
            pipe.upsampler=None  # normal low-memory release
            pipe.load(full_resolution=True);self.assertEqual(len(calls),3)
            pipe.load(full_resolution=False);self.assertEqual(len(calls),4)
            self.assertIs(pipe.dit,dit);self.assertEqual(pipe.model_dir,root)

    def test_donor_failure_restores_directory_and_does_not_mark_loaded(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);base=root/'base';base.touch()
            pipe=SimpleNamespace(model_dir=root,dit=object(),upsampler=None,_loaded=False,low_ram_streaming=False)
            pipe._load_vae_encoder=lambda:None
            def fail():raise RuntimeError('donor failed')
            pipe._load_upsampler=fail
            with patch.object(runtime,'_transient_dmd_upscaler_dir',return_value=root/'donor'):
                runtime._install_transient_dmd_loader(pipe,{'transformer':str(base)})
            with self.assertRaisesRegex(RuntimeError,'donor failed'):pipe.load()
            self.assertEqual(pipe.model_dir,root);self.assertFalse(pipe._loaded)

    @unittest.skipUnless(importlib.util.find_spec('mlx_arsenal'),'native runtime dependency unavailable')
    def test_real_pipeline_calls_transient_loader_in_full_and_half(self):
        import mlx.core as mx
        from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime
        from ..ltx2_sampling import sampling_plan,DistilledControl,CUSTOM
        activate_vendored_ltx2_runtime()
        from ltx_pipelines_mlx.distilled import DistilledPipeline
        class Model:
            def __call__(self,video_latent,audio_latent,**kw):return video_latent*.1,audio_latent*.2
        for low_memory in (False,True):
            with self.subTest(low_memory=low_memory),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);base=root/'base';base.touch();donor=root/'donor'
                pipe=DistilledPipeline(temp,low_memory=low_memory)
                loads=[];upscales=[]
                pipe._load_transformer_with_optional_streaming=lambda path:(loads.append(path) or Model())
                def vae():pipe.vae_encoder=SimpleNamespace(normalize_latent=lambda x:x,denormalize_latent=lambda x:x)
                pipe._load_vae_encoder=vae
                def up():
                    self.assertEqual(pipe.model_dir,donor)
                    upscales.append(pipe.model_dir)
                    pipe.upsampler=lambda x:mx.repeat(mx.repeat(x,2,axis=3),2,axis=4)
                pipe._load_upsampler=up
                pipe._pre_denoise_flush=lambda *a:None
                with patch.object(runtime,'_transient_dmd_upscaler_dir',return_value=donor):
                    runtime._install_transient_dmd_loader(pipe,{'transformer':str(base)})
                for full,second in ((True,0),(True,3),(False,3),(False,0),(True,0)):
                    # Normal preparation reloads the VAE after low-memory release.
                    vae()
                    plan=sampling_plan(CUSTOM,8,second,resolution_mode='Full' if full else 'Half → Full')
                    control=DistilledControl(plan,{},42,'p','n')
                    control.contexts=(mx.ones((1,2,4)),mx.ones((1,2,4)),None,None)
                    before=len(upscales)
                    video,audio=pipe.generate_two_stage('p',height=64,width=128,num_frames=9,
                        frame_rate=24.,seed=42,full_resolution=full,**control.kwargs())
                    mx.eval(video,audio)
                    self.assertEqual(control.calls,[8,second])
                    self.assertEqual(video.shape,(1,128,2,2,4))
                    self.assertEqual(pipe.model_dir,root)
                    if full:self.assertEqual(len(upscales),before)
                self.assertEqual(loads,[base.resolve()])
                self.assertEqual(len(upscales),2 if low_memory else 1)
