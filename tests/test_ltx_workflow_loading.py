"""Neutral source admission and existing recipes; tiny weights only, no downloads."""
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import torch
from safetensors.torch import save_file

from .. import ltx2_contract as contract, ltx2_runtime as rt, ltx2_nodes as nodes
from .. import ltx2_identity as face, ltx2_sampling as sampling
from .. import nodes as suite
from ..ltx2_conversion import loader, converter
from .test_ltx2_contract import _write_package, _write_ltx_source


def neutral(root='fixture'):
    return dict(model_family='ltx2',model_version='2.3.0',model_dir=str(root),
                variant='unclassified',pipeline_contract='workflow_selected',loras=[])


class WorkflowLoadingTests(unittest.TestCase):
    def test_real_atomic_import_without_variant_and_content_reuse(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);library=root/'models'
            donor=_write_package(library/'donor.sdmlx',variant='distilled',pipeline_contract='native_distilled')
            (donor/'spatial_upscaler_x2_v1_1_config.json').write_text(json.dumps(
                {'config':{'in_channels':128,'mid_channels':1024}}))
            source=_write_ltx_source(root)
            identity=dict(source_size=source.stat().st_size,source_content_digest='fixture-content')
            result=loader.prepare_ltx2_source_package(source,sdmlx_root=library,
                source_contract_selection='auto',source_identity=identity)
            package=Path(result['package_path'])
            model,clip,vae=contract.load_ltx2_package_handles(package)
            self.assertTrue(contract.is_workflow_source(model))
            self.assertFalse(contract.supports_distilled_base(model),'no fake distilled training claim')
            self.assertEqual(Path(model['transformer']).name,'transformer.safetensors')
            self.assertEqual(model['model_dir'],vae['model_dir'])
            self.assertTrue((package/'spatial_upscaler_x2_v1_1_config.json').is_file())
            provenance=json.loads((package/'source_contract.json').read_text())
            self.assertEqual(provenance['target_variant'],'unclassified')
            self.assertIsNone(provenance['variant_hint'])
            self.assertEqual(provenance['pipeline_contract'],'workflow_selected')
            with patch.object(suite,'set_memory_assist',return_value='auto'), \
                 patch.object(suite,'sdmlx_package_from_model_selection',return_value=None), \
                 patch.object(suite,'sdmlx_resolve_checkpoint_path',return_value=str(source)), \
                 patch.object(suite,'cache_dir',return_value=str(library)), \
                 patch.object(suite,'checkpoint_cache_identity',return_value=identity), \
                 patch.object(suite,'mark_macos_package'), \
                 patch.dict(suite.SDMLX_CHECKPOINT_DISPLAY_TO_PATH,{},clear=True):
                loaded=suite.SDMLX_LoaderUniversal().load_ckpt('diffusion_models/community.safetensors')
                self.assertTrue(contract.is_workflow_source(loaded[0]))
                self.assertEqual(loaded[0]['model_dir'],model['model_dir'])
            source.rename(root/'arbitrary-rename.safetensors')
            again=loader.prepare_ltx2_source_package(root/'arbitrary-rename.safetensors',sdmlx_root=library,
                source_contract_selection='auto',source_identity=identity)
            self.assertTrue(again['reused']);self.assertEqual(Path(again['package_path']),package)
            (root/'arbitrary-rename.safetensors').unlink()
            self.assertTrue(contract.is_workflow_source(contract.load_ltx2_package_handles(package)[0]))

    def test_q8_weights_identical_to_typed_conversion_without_relabeling(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=_write_ltx_source(root)
            tensors={f'model.diffusion_model.transformer_blocks.{i}.scale_shift_table':torch.zeros(9,1)
                     for i in range(48)}
            tensors['model.diffusion_model.audio_adaln_single.linear.bias']=torch.zeros(2)
            tensors['model.diffusion_model.transformer_blocks.0.attn1.to_q.weight']=torch.arange(256).reshape(4,64).float()/256
            save_file(tensors,str(source),metadata={'model_version':'2.3.0'})
            for variant,pipeline in (('dev','dev_cfg'),('unclassified','workflow_selected')):
                converter.convert_source(source,output_dir=root/variant,variant=variant,
                    pipeline_contract=pipeline,target='q8')
            typed=mx.load(str(root/'dev/transformer-dev.safetensors'))
            generic=mx.load(str(root/'unclassified/transformer.safetensors'))
            self.assertEqual(set(typed),set(generic))
            for key in typed:
                self.assertEqual(typed[key].dtype,generic[key].dtype)
                np.testing.assert_array_equal(np.asarray(typed[key].view(mx.uint8)),np.asarray(generic[key].view(mx.uint8)))
            self.assertTrue(any(k.endswith('.scales') for k in generic))

    def test_neutral_donor_cannot_override_source_transformer_config(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);donor=_write_package(root/'donor.sdmlx')
            donor_config={'transformer':{'av_ca_timestep_scale_multiplier':1000}}
            (donor/'embedded_config.json').write_text(json.dumps(donor_config))
            actual={'transformer':{'av_ca_timestep_scale_multiplier':123}}
            source=_write_ltx_source(root,metadata={'model_version':'2.3.0','config':json.dumps(actual)})
            converter.convert_source(source,output_dir=root/'neutral.sdmlx',variant='unclassified',
                pipeline_contract='workflow_selected',components_from=donor)
            self.assertEqual(json.loads((root/'neutral.sdmlx/embedded_config.json').read_text()),actual)

    def test_sampler_uses_same_existing_plans_and_keeps_source_immutable(self):
        text=dict(model_family='ltx2',text='p')
        vae=dict(model_family='ltx2',model_dir='fixture')
        base=neutral();before=copy.deepcopy(base)
        for mode in ('distilled','custom distilled','model standard','distilled custom'):
            for resolution in ('Full','Half → Full'):
                calls=[]
                for model in (base,base|dict(variant='distilled',pipeline_contract='native_distilled')):
                    with patch.object(nodes,'run_distilled_pipeline',return_value=(1,2,3)) as run:
                        nodes.SDMLXLTX2Sampler().sample(model,text,text,text,vae,42,mode,17,2.,.5,
                            stage1_steps=6,stage2_steps=2,resolution_mode=resolution)
                    calls.append(run.call_args)
                self.assertEqual(calls[0].kwargs,calls[1].kwargs)
                self.assertEqual(calls[0].args[1:4],calls[1].args[1:4])
                self.assertEqual(calls[0].args[-1],42)
                self.assertEqual(calls[0].args[0]['pipeline_contract'],'workflow_selected')
                self.assertEqual(calls[0].args[0]['execution_pipeline_contract'],'workflow_distilled')
        for mode in ('dev','custom dev','dev custom'):
            calls=[]
            for model in (base,base|dict(variant='dev',pipeline_contract='dev_cfg')):
                with patch.object(nodes,'run_dev_pipeline',return_value=(1,2,3)) as run:
                    nodes.SDMLXLTX2Sampler().sample(model,text,text,text,model,42,mode,17,2.,.5)
                calls.append(run.call_args)
            self.assertEqual(calls[0].kwargs,calls[1].kwargs)
            self.assertEqual(calls[0].args[-4:],calls[1].args[-4:])
            self.assertEqual(calls[0].args[0]['execution_pipeline_contract'],'workflow_dev')
        self.assertEqual(base,before)
        for pipeline in ('dev_cfg','native_distilled','merged_distilled'):
            model=base|dict(pipeline_contract=pipeline)
            self.assertIs(rt.select_workflow_execution(model,'anything'),model,'typed path is not rebound')

    def test_missing_optional_upscaler_is_execution_capability_not_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);model=neutral(root)
            rt.validate_workflow_capabilities(model,sampling.sampling_plan('distilled',resolution_mode='Full'))
            with self.assertRaisesRegex(ValueError,'Without a DMD LoRA.*separately assigned upscaler donor'):
                rt.validate_workflow_capabilities(model,sampling.sampling_plan('distilled'))
            (root/'spatial_upscaler_x2_v1_1.safetensors').touch()
            (root/'spatial_upscaler_x2_v1_1_config.json').write_text(json.dumps(
                {'config':{'in_channels':128,'mid_channels':1024}}))
            rt.validate_workflow_capabilities(model,sampling.sampling_plan('distilled'))

    def test_explicit_public_recipe_can_use_known_weights_without_relabeling(self):
        text=dict(model_family='ltx2',text='p')
        for source,variant,mode,run_name,expected in (
                ('native_distilled','distilled','dev','run_dev_pipeline','workflow_dev'),
                ('merged_distilled','distilled','custom dev','run_dev_pipeline','workflow_dev')):
            model=neutral()|dict(pipeline_contract=source,variant=variant)
            original=copy.deepcopy(model)
            with patch.object(nodes,run_name,return_value=(1,2,3)) as run:
                nodes.SDMLXLTX2Sampler().sample(model,text,text,text,model,42,mode,17,2.,.5,resolution_mode='Full')
            self.assertEqual(run.call_args.args[0]['pipeline_contract'],source)
            self.assertEqual(run.call_args.args[0]['variant'],variant)
            self.assertEqual(run.call_args.args[0]['execution_pipeline_contract'],expected)
            self.assertEqual(model,original)
        model=neutral()|dict(pipeline_contract='dev_cfg',variant='dev')
        for mode in ('distilled','custom distilled'):
            for resolution in ('Full','Half → Full'):
                with self.assertRaisesRegex(ValueError,'Dev checkpoint.*distilled sampler profile.*no DMD LoRA'):
                    nodes.SDMLXLTX2Sampler().sample(model,text,text,text,model,42,mode,17,2.,.5,resolution_mode=resolution)
            dmd_model=model|dict(runtime_dmd={'upscaler_model_dir':'fixture'})
            self.assertIs(rt.select_workflow_execution(dmd_model,mode),dmd_model)
        # Saved legacy aliases retain their old compatibility/admission rules.
        with self.assertRaises(ValueError):
            nodes.SDMLXLTX2Sampler().sample(neutral()|dict(pipeline_contract='dev_cfg',variant='dev'),
                text,text,text,text,42,'distilled custom',8,1.,0.)

    def test_manifest_loader_uses_declared_file_even_with_generic_neighbor_and_reuses_dit(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();target=root/'transformer-dev.safetensors';target.touch()
            (root/'transformer.safetensors').touch()
            calls=[]
            pipe=SimpleNamespace(_loaded=False,dit=None,upsampler=None,
                _load_transformer_with_optional_streaming=lambda path:(calls.append(('dit',path)) or object()),
                _load_vae_encoder=lambda:calls.append(('vae',)))
            def upscale():calls.append(('up',));pipe.upsampler=object()
            pipe._load_upsampler=upscale
            rt._install_workflow_transformer_loader(pipe,dict(transformer=str(target)))
            pipe.load(full_resolution=True);dit=pipe.dit
            pipe.load(full_resolution=True);pipe.load()
            self.assertEqual(calls,[('dit',target),('vae',),('up',)])
            self.assertIs(pipe.dit,dit)
            pipe.upsampler=None;pipe.load();self.assertEqual(calls[-1],('up',))
            self.assertEqual(len([c for c in calls if c[0]=='dit']),1)

    def test_fixed_author_keyframe_and_25_recipes_are_not_rebound(self):
        text=dict(model_family='ltx2',text='p')
        model=neutral()|dict(pipeline_contract='dev_cfg',variant='dev')
        from .. import ltx2_identity_runtime as identity_runtime, ltx25_lab
        with patch.object(nodes,'select_workflow_execution',side_effect=AssertionError('fixed recipe must not be rebound')):
            with patch.object(identity_runtime,'run_identity_pipeline',return_value=(1,2,3)) as run:
                nodes.SDMLXLTX2Sampler().sample(model,text,text,text|dict(best_faceid={'profile':'portrait'}),
                    model,42,'distilled',30,3.,1.)
                self.assertIs(run.call_args.args[0],model)
                self.assertEqual(run.call_args.args[-1],'model standard')
            with patch.object(nodes,'resolve_ltx2_keyframe_sampler_request'), \
                 patch.object(nodes,'run_keyframe_pipeline',return_value=(1,2,3)) as run:
                nodes.SDMLXLTX2Sampler().sample(model,text,text,text|dict(pipeline_contract='keyframe_interpolation'),
                    model,42,'distilled',30,3.,1.)
                self.assertIs(run.call_args.args[0],model)
            model25=model|dict(model_version='2.5',pipeline_contract='ltx25_lab_native_distilled')
            with patch.object(ltx25_lab,'run_pipeline',return_value=(1,2,3)) as run:
                nodes.SDMLXLTX2Sampler().sample(model25,text,text,text,model25,42,'distilled',30,3.,1.)
                self.assertIs(run.call_args.args[0],model25)
                self.assertEqual(run.call_args.args[-1],'model standard')

    def test_neutral_normal_and_explicit_dmd_adapters_keep_math_and_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);base=root/'transformer.safetensors';base.touch()
            lora=root/'adapter.safetensors';lora.touch()
            model=neutral(root)|dict(transformer=str(base))
            stat=lora.stat()
            entry=dict(path=str(lora),kind='standard_video',file_identity={'size':stat.st_size,'mtime_ns':stat.st_mtime_ns})
            with patch.object(contract,'inspect_ltx2_lora',return_value=entry):
                patched=contract.append_ltx2_lora(model,lora,.7)
            self.assertEqual(contract.runtime_lora_paths(patched),[(str(lora.resolve()),.7)])
            dmd=entry|dict(kind='distillation',classification_source='declared_distillation_and_target_signature')
            with patch.object(contract,'inspect_ltx2_lora',return_value=dmd):
                patched=contract.append_ltx2_lora(model,lora,.5)
            self.assertEqual(patched['pipeline_contract'],'workflow_selected')
            self.assertEqual(contract.runtime_dmd_path(patched),(str(lora.resolve()),.5))
            self.assertEqual(rt.resolve_ltx2_sampler_request(patched,'distilled comfy',8,1.,0.)['route'],'distilled')
            with self.assertRaisesRegex(ValueError,'attached Distill'):
                rt.select_workflow_execution(patched,'dev')
            self.assertNotIn('runtime_dmd',model)

    def test_shared_portrait_accepts_neutral_without_relaxing_special_recipes(self):
        model=neutral()|dict(best_faceid_contract=face.CONTRACT,best_faceid_profile=face.CONDITIONING_ONLY)
        latent=dict(model_family='ltx2',width=64,height=64,frames=9,frame_rate=24.,
                    best_faceid=dict(contract=face.CONTRACT,profile=face.CONDITIONING_ONLY,
                                    refine_seed=42,reference=torch.ones(1,32,32,3)))
        self.assertIs(face.validate_request(model,latent,model),latent['best_faceid'])
        for profile in ('portrait',face.PORTRAIT_TWO_STAGE,'character sheet'):
            with self.assertRaises(ValueError):
                face.validate_request(model|dict(best_faceid_profile=profile),
                    latent|dict(best_faceid=latent['best_faceid']|dict(profile=profile)),model)

    def test_tiny_native_two_stage_bytes_equal_typed_and_neutral(self):
        from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime
        activate_vendored_ltx2_runtime()
        from ltx_pipelines_mlx.distilled import DistilledPipeline
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'spatial_upscaler_x2_v1_1.safetensors').touch()
            (root/'spatial_upscaler_x2_v1_1_config.json').write_text(json.dumps(
                {'config':{'in_channels':128,'mid_channels':1024}}))
            text=dict(model_family='ltx2',text='neutral test')
            latent=dict(model_family='ltx2',width=128,height=64,frames=9,frame_rate=24.,image_strength=1.)
            loads=[]
            class Model:
                def __call__(self,video_latent,audio_latent,**kw):return video_latent*.1,audio_latent*.2
            def factory(directory,**kw):
                pipe=DistilledPipeline(directory,low_memory=False)
                pipe.vae_encoder=SimpleNamespace(normalize_latent=lambda x:x,denormalize_latent=lambda x:x)
                pipe._load_transformer_with_optional_streaming=lambda path:(loads.append(Path(path).name) or Model())
                pipe._load_vae_encoder=lambda:None
                pipe.upsampler=lambda x:mx.repeat(mx.repeat(x,2,axis=-1),2,axis=-2)
                pipe._load_text_encoder=lambda:None
                pipe._encode_text=lambda prompt:(mx.ones((1,2,4)),mx.ones((1,2,4)))
                pipe._pre_denoise_flush=lambda *a:None
                return pipe
            outputs=[]
            # The native transformer filename resolver sees the same generic
            # manifest target. Only trained components/Gemma/decode are replaced.
            (root/'transformer.safetensors').touch()
            (root/'transformer-dev.safetensors').touch()
            with patch('ltx_pipelines_mlx.DistilledPipeline',side_effect=factory), \
                 patch.object(rt,'validate_runtime_versions'), \
                 patch.object(rt,'resolve_gemma_model_id',return_value='fixture'), \
                 patch.object(rt,'_comfy_progress',side_effect=lambda **k:nullcontext()), \
                 patch.object(rt,'_decode_outputs',return_value=(torch.zeros(9,64,128,3),{})):
                for full in (False,True):
                    models=[neutral(root)|dict(transformer=str(root/'transformer.safetensors')),
                            neutral(root)|dict(variant='distilled',pipeline_contract='native_distilled',transformer=str(root/'transformer.safetensors'))]
                    dev = neutral(root) | dict(variant='dev', pipeline_contract='dev_cfg',
                                               transformer=str(root/'transformer-dev.safetensors'))
                    with self.assertRaisesRegex(ValueError, 'no DMD LoRA'):
                        rt.select_workflow_execution(dev, 'distilled')
                    for model in models:
                        result=rt.run_distilled_pipeline(model,text,latent,model,42,
                            sampling=sampling.sampling_plan('distilled',resolution_mode='Full' if full else 'Half → Full'))
                        outputs.append((result[2]['video_latent'],result[2]['audio_latent']))
            for a,b in ((outputs[0], outputs[1]), (outputs[2], outputs[3])):
                for x,y in zip(a,b):np.testing.assert_array_equal(np.asarray(x.view(mx.uint8)),np.asarray(y.view(mx.uint8)))
            self.assertEqual(loads,['transformer.safetensors'] * 4)


if __name__=='__main__':unittest.main()
