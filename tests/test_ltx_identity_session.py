"""Small lifecycle/content-identity gates; no trained weights loaded."""
import asyncio
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import mlx.core as mx

from .. import ltx2_identity_session as session
from .. import ltx2_identity_runtime as runtime
from .. import ltx2_runtime
from ..ltx2_identity import CONTRACT, PORTRAIT_TWO_STAGE


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.release_patch=patch.object(ltx2_runtime,"_release_generation_components")
        self.release_mock=self.release_patch.start()
        self.addCleanup(self.release_patch.stop)
        self.addCleanup(session.release)
        session.release()
        self.pipeline=SimpleNamespace(audio_decoder_block=SimpleNamespace(free=Mock()),
                                      video_decoder_block=SimpleNamespace(free=Mock()))

    def test_single_entry_reuse_and_invalidation(self):
        session.retain("a",self.pipeline,(1,2,3,4),"ref","coords")
        entry=session.acquire("a")
        self.assertIs(entry["pipeline"],self.pipeline)
        self.assertEqual(set(entry),{"key","pipeline","contexts","reference_tokens","reference_positions"})
        self.assertIsNone(session.acquire("b"))
        self.release_mock.assert_called_once_with(self.pipeline)
        self.pipeline.audio_decoder_block.free.assert_called_once()
        session.release()
        self.assertEqual(self.release_mock.call_count,1)

    def test_key_tracks_content_geometry_files_and_adapter_strength(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); modeldir=root/"model";gemma=root/"gemma"
            modeldir.mkdir();gemma.mkdir()
            transformer=modeldir/"transformer.safetensors";transformer.write_bytes(b"fixture")
            encoder=gemma/"config.json";encoder.write_text("{}")
            lora=root/"lora.safetensors";lora.write_bytes(b"lora")
            donor=root/"donor.safetensors";donor.write_bytes(b"donor")
            upscaler=root/"upscaler.safetensors";upscaler.write_bytes(b"upscaler")
            model={"model_dir":str(modeldir),"transformer":str(transformer),
                   "loras":[{"path":str(lora),"strength":1.}],
                   "connector_runtime_contract":{"donor_connector":str(donor)}}
            recipe={"profile":"portrait","dynamic":{"path":str(lora)},
                    "reference":torch.zeros(1,32,32,3)}
            def key(**changes):
                args=dict(model=model,gemma=gemma,recipe=recipe,prompt="a",negative="b",width=32,height=32,fps=24.)
                return session.session_key(**(args|changes))
            before=key()
            self.assertEqual(before,key())
            face=torch.zeros(1,32,32,3)
            hybrid=recipe|dict(profile='MSR + FaceID single person (experimental)',faceid_reference=face)
            hkey=key(recipe=hybrid)
            self.assertNotEqual(hkey,before)
            self.assertEqual(hkey,key(recipe=hybrid|dict(faceid_reference=face.clone())))
            self.assertNotEqual(hkey,key(recipe=hybrid|dict(faceid_reference=torch.ones_like(face))))
            self.assertNotEqual(hkey,key(recipe=hybrid|dict(profile='MSR conditioning (experimental)')))
            start=torch.zeros(1,32,32,3)
            with_start=key(start_image=start,image_strength=1.)
            self.assertNotEqual(before,with_start)
            self.assertEqual(with_start,key(start_image=start.clone(),image_strength=1.))
            self.assertNotEqual(with_start,key(start_image=start,image_strength=.5))
            self.assertNotEqual(with_start,key(start_image=torch.ones_like(start),image_strength=1.))
            for changes in ({"prompt":"c"},{"negative":"d"},{"width":64},{"height":64},{"fps":25.},
                            {"model":model|{"loras":[{"path":str(lora),"strength":.5}]}},
                            {"recipe":recipe|{"reference":torch.ones(1,32,32,3)}}):
                self.assertNotEqual(before,key(**changes))
            for path in (transformer,encoder,lora,donor):
                previous=key();path.write_bytes(path.read_bytes()+b"x")
                self.assertNotEqual(previous,key())
            recipe.update(profile=PORTRAIT_TWO_STAGE,upscaler={"path":str(upscaler)})
            previous=key();upscaler.write_bytes(b"changed")
            self.assertNotEqual(previous,key())
            # Shared sampler: no hidden Dynamic, but actual DMD and donor
            # content still invalidate an otherwise identical prepared session.
            recipe.pop("dynamic");recipe.pop("upscaler")
            recipe["profile"]="portrait conditioning (experimental)"
            donor_dir=root/"upscaler-donor";donor_dir.mkdir()
            donor_weight=donor_dir/"upscaler.safetensors";donor_weight.write_bytes(b"up")
            model["runtime_dmd"]={"path":str(lora),"upscaler_model_dir":str(donor_dir),"strength":.5}
            for path in (lora,donor_weight):
                previous=key();path.write_bytes(path.read_bytes()+b"x")
                self.assertNotEqual(previous,key())

    def test_bad_or_interrupted_request_releases_previous_session(self):
        for exc in (ValueError("invalid"), KeyboardInterrupt()):
            session.retain("a",self.pipeline,None,None,None)
            with patch.object(runtime,"_run_identity_pipeline",side_effect=exc):
                with self.assertRaises(type(exc)):
                    runtime.run_identity_pipeline({}, {}, {}, {}, {}, 42, "model standard")
            self.assertIsNone(session.acquire("a"))

    def test_graph_boundary(self):
        graph={"1":{"class_type":"SDMLXLTX2BestFaceIDReferenceLab"},
               "2":{"class_type":"SDMLXLTX2Sampler"},"3":{"class_type":"SaveVideo"}}
        self.assertTrue(session.reusable_graph(graph))
        self.assertFalse(session.reusable_graph({"2":graph["2"]}))
        self.assertFalse(session.reusable_graph(graph|{"4":{"class_type":"KSampler"}}))

    def test_first_running_graph_is_checked_before_retention(self):
        from comfy_execution import utils
        graph={"1":{"class_type":"SDMLXLTX2BestFaceIDReferenceLab"}}
        queue=SimpleNamespace(get_current_queue_volatile=lambda:([(0,"ours",graph)],[]))
        server=SimpleNamespace(PromptServer=SimpleNamespace(instance=SimpleNamespace(prompt_queue=queue)))
        with patch.dict(sys.modules,{"server":server}), \
             patch.object(utils,"get_executing_context",return_value=SimpleNamespace(prompt_id="ours")):
            self.assertTrue(session.retention_allowed())
            graph["2"]={"class_type":"KSampler"}
            self.assertFalse(session.retention_allowed())
        with patch.object(utils,"get_executing_context",return_value=None):
            self.assertTrue(session.retention_allowed())

    def test_other_ltx_sampler_route_releases_portrait_before_execution(self):
        from ..ltx2_nodes import SDMLXLTX2Sampler
        from .. import ltx25_lab
        with patch.object(session,"release") as release, \
             patch.object(ltx25_lab,"run_pipeline",return_value=("f","a","l")) as run:
            output=SDMLXLTX2Sampler().sample({"model_version":"2.5"},{},{},{},{},42,"model standard",30,3.,1.)
        self.assertEqual(output,("f","a","l"))
        release.assert_called_once();run.assert_called_once()

    def test_sheet_runtime_keeps_fixed_recipe_and_nonresident_lifecycle(self):
        counts=dict(construct=0,prompt=0,reference=0,dit=0,configure=0,decode=0)
        loaded_loras=[]
        class Patchifier:
            def patchify(self,x):
                return x.transpose(0,2,3,4,1).reshape(1,-1,128),None
            def unpatchify(self,x,shape=None):
                return x if shape is None else x.reshape(1,*shape,128).transpose(0,4,1,2,3)
        def encode(px):
            counts["reference"]+=1
            return mx.zeros((1,128,1,px.shape[-2]//32,px.shape[-1]//32))
        class Pipeline:
            def __init__(self,*args,**kwargs):
                counts["construct"]+=1
                self.prompt_encoder=SimpleNamespace(free=lambda:None)
                self.image_conditioner=SimpleNamespace(free=lambda:None)
                self.video_decoder_block=SimpleNamespace(free=lambda:None)
                self.audio_decoder_block=SimpleNamespace(free=lambda:None)
                self.vae_encoder=SimpleNamespace(encode=encode,per_channel_statistics=SimpleNamespace(
                    mean_of_means=mx.zeros(128),std_of_means=mx.ones(128)))
                self.video_patchifier=Patchifier();self.audio_patchifier=Patchifier()
                self.dit=None
            def _encode_text_with_negative(self,*args):
                counts["prompt"]+=1
                return tuple(mx.ones(1) for _ in range(4))
            def _load_vae_encoder(self): pass
            def _load_dev_transformer(self):
                counts["dit"]+=1
                loaded_loras.append(list(self._pending_loras))
                return object()
        def configure(pipeline,model):
            counts["configure"]+=1;pipeline._pending_loras=[]
        def decode(pipeline,v,a,fps):
            counts["decode"]+=1
            return torch.zeros(9,64,64,3),{}
        def release(pipeline): pipeline.dit=None
        model=dict(model_family="ltx2",model_dir="test",transformer="test/transformer.safetensors",
                   pipeline_contract="dev_cfg",best_faceid_contract=CONTRACT)
        vae=dict(model_family="ltx2",model_dir="test")
        pos=dict(model_family="ltx2",text="ref_t2v: a")
        neg=dict(model_family="ltx2",text="negative")
        recipe=dict(contract=CONTRACT,profile="character sheet",dynamic={"path":"fixture"},
                    upscaler={"path":"fixture"},refine_seed=42,reference=torch.zeros(1,1024,1536,3))
        latent=dict(frames=9,width=64,height=64,frame_rate=24.,best_faceid=recipe)
        modules={"ltx_pipelines_mlx":SimpleNamespace(TI2VidOneStagePipeline=Pipeline),
                 "ltx_core_mlx.utils.positions":SimpleNamespace(
                     compute_video_positions=lambda f,h,w,**kw:mx.zeros((1,f*h*w,3)),
                     compute_audio_positions=lambda n:mx.zeros((1,n,1)),
                     compute_audio_token_count=lambda *a,**kw:2),
                 "ltx_core_mlx.utils.memory":SimpleNamespace(aggressive_cleanup=lambda:None)}
        with patch.dict(sys.modules,modules), \
             patch.object(runtime,"check_assets"), \
             patch.object(ltx2_runtime,"resolve_gemma_model_id",return_value="gemma"), \
             patch.object(ltx2_runtime,"validate_runtime_versions"), \
             patch.object(ltx2_runtime,"configure_ltx2_pipeline_loras",side_effect=configure), \
             patch.object(ltx2_runtime,"_release_generation_components",side_effect=release), \
             patch.object(ltx2_runtime,"_decode_outputs",side_effect=decode), \
             patch.object(runtime,"_denoise",side_effect=lambda model,v,a,*args:(v,a)), \
             patch.object(session,"install_lifecycle_hooks"), \
             patch.object(session,"retention_allowed",return_value=True), \
             patch.object(session,"session_key",side_effect=lambda m,g,r,p,*args:p):
            upsample=lambda low:mx.repeat(mx.repeat(low,2,axis=-2),2,axis=-1)
            for pipeline_contract in ('dev_cfg','native_distilled','merged_distilled'):
                session.release()
                loaded_loras.clear()
                current_model=model|dict(pipeline_contract=pipeline_contract,best_faceid_profile='character sheet')
                current_recipe=dict(recipe)
                if pipeline_contract != 'dev_cfg':current_recipe.pop('dynamic')
                video=latent|dict(best_faceid=current_recipe)
                with patch.object(runtime,'load_upscaler',return_value=upsample), \
                     patch.object(runtime,'_denoise',side_effect=lambda model,v,a,*args:(v,a)) as denoise:
                    cold=runtime.run_identity_pipeline(current_model,pos,neg,video,vae,42,'model standard')[2]
                    warm=runtime.run_identity_pipeline(current_model,pos,neg,video,vae,43,'model standard')[2]
                self.assertFalse(cold['cache_hit']);self.assertFalse(warm['cache_hit'])
                expected=[('fixture',.6)] if pipeline_contract=='dev_cfg' else []
                self.assertTrue(loaded_loras and all(paths==expected for paths in loaded_loras))
                self.assertEqual([c.args[9] for c in denoise.call_args_list],['euler','cfg++']*2)
                self.assertEqual([c.args[1].shape[1] for c in denoise.call_args_list],[2,8]*2)
                self.assertEqual([len(c.args[8])-1 for c in denoise.call_args_list],[8,3]*2)

    def test_lifecycle_delegates_and_releases_on_unload_other_graph_and_failure(self):
        import comfy.model_management as mm
        execution=SimpleNamespace(PromptExecutor=SimpleNamespace(execute_async=None))
        events=[]
        async def execute(executor,prompt,*args,**kwargs):
            events.append("execute")
            return 17
        with patch.object(session,"_HOOKED",False), \
             patch.dict(sys.modules,{"execution":execution}), \
             patch.object(execution.PromptExecutor,"execute_async",execute), \
             patch.object(mm,"unload_all_models",Mock(return_value=23)) as unload, \
             patch.object(session,"release",side_effect=lambda:events.append("release")):
            session.install_lifecycle_hooks()
            wrapped=execution.PromptExecutor.execute_async
            session.install_lifecycle_hooks()
            self.assertIs(wrapped,execution.PromptExecutor.execute_async)
            graph={"1":{"class_type":"SDMLXLTX2BestFaceIDReferenceLab"}}
            self.assertEqual(asyncio.run(wrapped(SimpleNamespace(success=True),graph)),17)
            self.assertEqual(events,["execute"])
            events.clear()
            asyncio.run(wrapped(SimpleNamespace(success=True),{}))
            self.assertEqual(events,["release","execute"])
            events.clear()
            asyncio.run(wrapped(SimpleNamespace(success=False),graph))
            self.assertEqual(events,["execute","release"])
            self.assertEqual(mm.unload_all_models(),23)
            unload.assert_called_once()
