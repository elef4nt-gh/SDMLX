"""Actual bounded conversion with tiny learned weights and fixture companions."""
import ast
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

from .. import ltx25_lab as lab, ltx25_community as community
from .. import ltx25_convert_worker as worker, ltx25_source as source_module, ltx25_quant as quant
from .. import ltx25_lora as lora
from .. import package_files


class LTX25WorkflowLoadingTests(unittest.TestCase):
    def fixture(self,root):
        donor=root/'native.sdmlx';donor.mkdir()
        config={'model_version':'2.5.0','transformer':{
            'num_layers':48,'ff_bias':False,'text_encoder_norm_type':'rms_norm'}}
        payload={
            'embedded_config.json':config,
            'split_model.json':{'recipe':'ltx-2.5','source':'Lightricks/LTX-2.5'},
            'text_encoder_config.json':{'gemma_version':'gemma4-12b-ltx-v1','text_config':{'num_hidden_layers':48}},
            'quantize_config.json':{'quantization':{'bits':8,'group_size':64}},
            community.NATIVE_UPSCALER.replace('.safetensors','_config.json'):{'config':{'in_channels':128,'mid_channels':1024}},
        }
        for name in lab.SOURCE_FILES:(donor/name).write_bytes(b'fixture companion')
        for name,value in payload.items():(donor/name).write_text(json.dumps(value))
        learned={'transformer.transformer_blocks.0.attn1.to_q.weight':torch.arange(256).reshape(4,64).float()/256,
                 'connector.video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight':torch.ones(4,64)}
        for component,filename in (('transformer','transformer-distilled.safetensors'),('connector','connector.safetensors')):
            save_file({k:v for k,v in learned.items() if k.startswith(component+'.')},str(donor/filename))
        sizes={name:(donor/name).stat().st_size for name in lab.SOURCE_FILES}
        (donor/'manifest.json').write_text(json.dumps(dict(package_format=lab.PACKAGE_FORMAT,
            source={'repo_id':lab.SOURCE_REPO,'revision':lab.SOURCE_REVISION},runtime_commit=lab.RUNTIME_COMMIT,
            variant='distilled',video_decoder='conv')))
        source=root/'arbitrary.safetensors'
        raw={'model.diffusion_model.'+key.split('.',1)[1]:value for key,value in learned.items()}
        save_file(raw,str(source),metadata={'model_version':'2.5.0','config':json.dumps(config)})
        upscaler=root/community.UPSCALER;upscaler.write_bytes(b'fixture reference1.1')
        return donor,source,sizes,upscaler

    def test_neutral_actual_import_and_recipe_binding_preserve_redgraft_weights_and_request(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);donor,source,sizes,upscaler=self.fixture(root)
            support={'ltx25_lab':lab,'ltx25_community':community,'ltx25_source':source_module,
                     'ltx25_quant':quant,'ltx25_worker':SimpleNamespace(verify_runtime=lambda commit:None),
                     'package_files':package_files,'package_reuse':SimpleNamespace(reuse_identical_file=lambda path:None)}
            with patch.object(lab,'SOURCE_FILES',sizes),patch.object(worker,'support',side_effect=support.__getitem__), \
                 patch.object(community,'UPSCALER_SHA256',community.digest(upscaler)):
                self.assertEqual(community.resolve_source_profile(source,'auto'),community.WORKFLOW_PROFILE)
                outputs={}
                for profile in (community.PROFILE,community.WORKFLOW_PROFILE):
                    output=root/(profile+'.sdmlx')
                    request=dict(source=str(source),donor=str(donor),upscaler=str(upscaler),output=str(output),
                                 source_identity={'source_content_digest':'fixture','source_size':source.stat().st_size})
                    if profile==community.WORKFLOW_PROFILE:request['profile']=profile
                    worker.convert(request)
                    self.assertEqual(community.inspect_package(output),output.resolve())
                    model,clip,vae=lab.package_handles(output)
                    positive={'model_family':'ltx2','text':'neutral fixture','clip':lab.clip_handle(output)}
                    negative={'model_family':'ltx2','text':''}
                    latent={'model_family':'ltx2','pipeline_contract':'native_distilled','width':128,'height':64,
                            'frames':9,'frame_rate':24.,'image_strength':1.}
                    built=lab.build_request(model,positive,negative,latent,vae,42,'model standard')
                    weights=mx.load(str(output/'transformer-distilled.safetensors'))
                    outputs[profile]=weights
                    if profile==community.WORKFLOW_PROFILE:
                        self.assertEqual(model['variant'],'unclassified')
                        self.assertEqual(model['pipeline_contract'],profile)
                        self.assertEqual(built['pipeline_contract'],'ltx25_lab_native_distilled')
                        self.assertEqual(built['source_pipeline_contract'],profile)
                        self.assertNotIn('redgraft_reference',built)
                        self.assertTrue((output/community.NATIVE_UPSCALER).exists())
                        self.assertFalse((output/community.UPSCALER).exists())
                        adapter=root/'style.safetensors'
                        save_file({'diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight':torch.ones(2,64),
                                   'diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight':torch.ones(4,2)},str(adapter))
                        patched=lora.append_lora(model,adapter,.7)
                        self.assertEqual(patched['loras'][0]['strength'],.7)
                        with self.assertRaisesRegex(ValueError,'only model standard'):
                            lab.build_request(model,positive,negative,latent,vae,42,'dev custom')
                        # A second auto request reuses the neutral conversion;
                        # no new decoder, companion lookup or child is entered.
                        with patch.object(community,'resolve_source_profile',side_effect=AssertionError('no reconversion')):
                            self.assertEqual(community.prepare(source,root,'auto',request['source_identity']),
                                (root/(community.PROFILE+'.sdmlx')).resolve())  # Prior explicit recipe remains preferred.
                            prior=root/(community.PROFILE+'.sdmlx');hidden=root/'.previous-redgraft.sdmlx'
                            prior.rename(hidden)
                            self.assertEqual(community.prepare(source,root,'auto',request['source_identity']),output.resolve())
                            hidden.rename(prior)
                    else:
                        self.assertEqual(built['pipeline_contract'],community.PROFILE)
                        self.assertEqual(built['stage_samplers'],['euler','euler'])
                        self.assertNotIn('source_pipeline_contract',built)
                        old_worker=Path(__file__).resolve().parents[2]/'lab_snapshots/2026-10-17-loader-workflow/before/ltx25_convert_worker.py'
                        old_tree=ast.parse(old_worker.read_text())
                        old_convert=next(n for n in old_tree.body if isinstance(n,ast.FunctionDef) and n.name=='convert')
                        worker_scope=dict(worker.__dict__)
                        exec(compile(ast.Module(body=[old_convert],type_ignores=[]),str(old_worker),'exec'),worker_scope)
                        original_output=root/'original-redgraft.sdmlx'
                        worker_scope['convert'](request|dict(output=str(original_output)))
                        self.assertEqual({p.name for p in output.iterdir()},{p.name for p in original_output.iterdir()})
                        for current in output.iterdir():
                            self.assertEqual(current.read_bytes(),(original_output/current.name).read_bytes(),current.name)
                        # Keep this comparison copy out of the auto-reuse scan.
                        original_output.rename(root/'.original-redgraft.sdmlx')
                        predecessor=Path(__file__).resolve().parents[2]/'lab_snapshots/2026-10-17-loader-workflow/before/ltx25_lab.py'
                        old=ast.parse(predecessor.read_text())
                        func=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name=='build_request')
                        scope=dict(lab.__dict__)
                        exec(compile(ast.Module(body=[func],type_ignores=[]),str(predecessor),'exec'),scope)
                        self.assertEqual(built,scope['build_request'](model,positive,negative,latent,vae,42,'model standard'))
                self.assertEqual(set(outputs[community.PROFILE]),set(outputs[community.WORKFLOW_PROFILE]))
                for key,value in outputs[community.PROFILE].items():
                    other=outputs[community.WORKFLOW_PROFILE][key]
                    self.assertEqual(value.dtype,other.dtype)
                    np.testing.assert_array_equal(np.asarray(value.view(mx.uint8)),np.asarray(other.view(mx.uint8)))


if __name__=='__main__':unittest.main()
