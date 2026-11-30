"""Admission/dispatch only: no trained models, generation or user workflow."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from .release_scope import RELEASE_030

if RELEASE_030:
    raise unittest.SkipTest("Development-only module: ltx_msr_merged")

from .. import ltx2_contract as contract
from .. import ltx2_identity as face
from .. import ltx2_msr as msr
from .. import ltx2_nodes as nodes
from .. import ltx2_runtime as runtime


class MergedMSRTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.entries = []
        for name, tag in [('msr', msr.CONTRACT), ('face', face.CONTRACT)]:
            path = Path(self.temp.name) / name
            path.write_bytes(b'already-inspected-fixture')
            stat = path.stat()
            self.entries.append(dict(path=str(path), required_conditioning=tag,
                pair_count=480, strength=1., kind='standard_video',
                file_identity=dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)))
        self.base = dict(model_family='ltx2', model_version='2.3', model_dir=self.temp.name,
                         pipeline_contract='merged_distilled', loras=self.entries[:1])
        self.text = dict(model_family='ltx2', text='A person walks through a garden.')
        self.latent = dict(model_family='ltx2', width=64, height=128, frames=17, frame_rate=24.)
        self.reference = torch.zeros(17,32,32,3)
        self.portrait = torch.ones(1,32,32,3)
        for target, kwargs in [
            (msr.__name__+'.weight_requirement', dict(return_value=msr.CONTRACT)),
            (face.__name__+'.verify_asset', dict(return_value=dict(path=self.entries[1]['path'],
                identity=face.identity(self.entries[1]['path'])))),
        ]:
            ctx = patch(target, **kwargs); ctx.start(); self.addCleanup(ctx.stop)

    def configure(self, model, profile):
        return msr.SDMLXLTX2MSRReferenceLab().configure(
            model, self.text, self.text, self.latent, self.base, self.reference,
            'A person walks.', profile,
            self.portrait if profile == msr.SINGLE_FACEID else None)

    def test_both_bases_all_profiles_keep_source_contract_and_routes(self):
        for pipeline in ('native_distilled', 'merged_distilled'):
            for profile in (msr.AUTHOR, msr.CONDITIONING_ONLY, msr.SINGLE_FACEID):
                model = self.base | dict(pipeline_contract=pipeline,
                    loras=self.entries if profile == msr.SINGLE_FACEID else self.entries[:1])
                out = self.configure(model, profile)
                self.assertEqual(out[0]['pipeline_contract'], pipeline)
                self.assertNotIn('runtime_dmd', out[0])
                self.assertEqual(out[0]['loras'], model['loras'])
                self.assertEqual(len(contract.runtime_lora_paths(out[0])),len(model['loras']))
                route=runtime.resolve_ltx2_sampler_request(out[0], 'model standard', 30, 3., 1.)
                self.assertEqual(route['source_contract'], pipeline)
                self.assertEqual(route['route'], 'distilled')
                if profile != msr.AUTHOR:
                    with patch.object(nodes,'run_distilled_pipeline',return_value=(1,2,3)) as run:
                        result=nodes.SDMLXLTX2Sampler().sample(*out,self.base,42,'distilled custom',30,3.,1.,8,3)
                        self.assertEqual(result,(1,2,3))
                        self.assertEqual(run.call_args.args[0]['pipeline_contract'],pipeline)
                        self.assertEqual(len(run.call_args.kwargs['sampling']['stage1_sigmas']),9)
                else:
                    with patch(msr.__package__+'.ltx2_msr_runtime.run_msr_pipeline',return_value=(1,2,3)) as run:
                        nodes.SDMLXLTX2Sampler().sample(*out,self.base,42,'model standard',30,3.,1.)
                        self.assertEqual(run.call_args.args[0]['pipeline_contract'],pipeline)

    def test_rejections_and_specialized_markers_preserved(self):
        for override in (dict(pipeline_contract='dev_cfg'),dict(runtime_dmd={}),
                         dict(runtime_dmd={'path':'dynamic'}),dict(model_version='2.5'),
                         dict(model_family='qwen'),dict(pipeline_contract='custom'),
                         dict(execution_pipeline_contract='transient_merged_distilled')):
            model=self.base|override
            with self.assertRaisesRegex(ValueError,'Licon MSR requires'):
                self.configure(model,msr.CONDITIONING_ONLY)
            with self.assertRaises(ValueError):
                contract.runtime_lora_paths(model|dict(msr_contract=msr.CONTRACT))
        with self.assertRaises(ValueError): contract.runtime_lora_paths(self.base)
        face_only=self.base|dict(loras=self.entries[1:],best_faceid_contract=face.CONTRACT)
        with self.assertRaisesRegex(ValueError,'Best-FaceID Reference'):
            contract.runtime_lora_paths(face_only)

    def test_compact_faceid_binds_to_merged_msr_and_keeps_msr_requirement(self):
        entry=self.entries[1]
        with patch('folder_paths.get_full_path',return_value=entry['path']), \
             patch.object(contract,'append_ltx2_lora',side_effect=lambda model,*args:
                          model|dict(loras=[*model['loras'],entry])):
            compact=face.SDMLXLTX2FaceID().apply(self.base,self.portrait,'fixture')[0]
        out=self.configure(compact,msr.CONDITIONING_ONLY)
        self.assertEqual(out[3]['msr']['profile'],msr.SINGLE_FACEID)
        self.assertEqual(out[0]['pipeline_contract'],'merged_distilled')
        self.assertNotIn(face.MODEL_REFERENCE,out[0])
        self.assertEqual(len(contract.runtime_lora_paths(out[0])),2)
        standalone=face.bind_model_reference(compact,self.text,self.text,self.latent,self.base)
        # FaceID alone is now admitted, but an attached MSR adapter still needs
        # its own reference contract; it must never become an ordinary LoRA.
        with self.assertRaisesRegex(ValueError,'Licon MSR'):
            contract.runtime_lora_paths(standalone[0])

    def test_merged_arcface_preserves_descriptor_and_same_portrait(self):
        from .. import ltx2_identity_projector as projector
        model=self.base|dict(loras=self.entries)
        descriptor=dict(path='fixture-projector',strength=1.)
        with patch.object(projector,'describe',return_value=descriptor), \
             patch.object(projector,'verify_descriptor'):
            out=msr.SDMLXLTX2MSRReferenceLab().configure(model,self.text,self.text,
                self.latent,self.base,self.reference,'A person walks.',msr.SINGLE_FACEID,
                self.portrait,'fixture-projector',1.,'as_is')
        self.assertEqual(out[3]['msr']['projector'],descriptor)
        self.assertTrue(torch.equal(out[3]['msr']['faceid_reference'],out[3]['msr']['arcface_reference']))
        self.assertEqual(out[0]['pipeline_contract'],'merged_distilled')


if __name__ == '__main__': unittest.main()
