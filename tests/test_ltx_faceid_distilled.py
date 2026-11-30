"""Explicit shared Portrait admission; no base weights or rendered media."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import torch

from .. import ltx2_identity as face
from .. import ltx2_contract as contract
from .. import ltx2_nodes as nodes
from .. import ltx2_runtime as runtime


class DistilledFaceIDTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        path = Path(self.temp.name).resolve() / 'inspected-faceid-fixture'
        path.write_bytes(b'fixture')
        stat = path.stat()
        self.entry = dict(path=str(path), strength=.5, kind='standard_video',
            required_conditioning=face.CONTRACT,
            file_identity=dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns))
        self.base = dict(model_family='ltx2', model_version='2.3', model_dir=self.temp.name,
                         pipeline_contract='merged_distilled', loras=[self.entry])
        self.text = dict(model_family='ltx2', text='ref_t2v: A person walks.')
        self.latent = dict(model_family='ltx2', width=64, height=128, frames=17, frame_rate=24.)
        self.image = torch.ones(1,32,32,3)

    def configure(self, model, **kwargs):
        return face.SDMLXLTX2BestFaceIDReferenceLab().configure(
            model,self.text,self.text,self.latent,self.base,self.image,
            face.CONDITIONING_ONLY,'unused',42,**kwargs)

    def test_native_and_merged_configure_runtime_lora_and_sampler_dispatch(self):
        for pipeline in ('native_distilled','merged_distilled'):
            model = self.base | dict(pipeline_contract=pipeline)
            out = self.configure(model)
            self.assertEqual(out[0]['pipeline_contract'],pipeline)
            self.assertEqual(out[0]['loras'],model['loras'])
            self.assertNotIn('runtime_dmd',out[0])
            self.assertNotIn('dynamic',out[3]['best_faceid'])
            self.assertNotIn('best_faceid_profile',model)
            self.assertEqual(contract.runtime_lora_paths(out[0]),[(self.entry['path'],.5)])
            for mode in ('model standard','distilled custom'):
                self.assertEqual(runtime.resolve_ltx2_sampler_request(out[0],mode,30,3.,1.)['route'],'distilled')
                face.validate_request(out[0],out[3],self.base,mode)
                with patch.object(nodes,'run_distilled_pipeline',return_value=(1,2,3)) as run:
                    result=nodes.SDMLXLTX2Sampler().sample(*out[:4],self.base,42,mode,30,3.,1.,8,3)
                self.assertEqual(result,(1,2,3))
                self.assertEqual(run.call_args.args[0]['pipeline_contract'],pipeline)
                self.assertEqual(run.call_args.args[2]['best_faceid']['profile'],face.CONDITIONING_ONLY)

    def test_rejects_contradictory_packages_unknown_families_and_missing_marker(self):
        for change in (dict(model_version='2.5'),dict(model_family='qwen'),
                       dict(pipeline_contract='unknown'),dict(runtime_dmd={}),
                       dict(runtime_dmd={'kind':'distillation'}),
                       dict(execution_pipeline_contract='dev_cfg'),
                       dict(execution_pipeline_contract='transient_merged_distilled')):
            model=self.base|change
            with self.assertRaises(ValueError): self.configure(model)
            with self.assertRaises(ValueError):
                contract.runtime_lora_paths(model|dict(best_faceid_contract=face.CONTRACT,
                                                       best_faceid_profile=face.CONDITIONING_ONLY))
        with self.assertRaises(ValueError):
            contract.runtime_lora_paths(self.base|dict(best_faceid_contract=face.CONTRACT))
        out=self.configure(self.base)
        with self.assertRaises(ValueError): face.validate_request(out[0],out[3],dict(model_family='ltx2',model_dir='other'))
        with self.assertRaises(ValueError): face.validate_request(out[0],out[3],self.base,'dev custom')

    def test_legacy_portraits_are_retired_on_every_base(self):
        for pipeline in ('dev_cfg','native_distilled','merged_distilled'):
            for profile in face.RETIRED_PROFILES:
                self.assertIn('has been removed',face.SDMLXLTX2BestFaceIDReferenceLab.VALIDATE_INPUTS(profile))
                with self.assertRaisesRegex(ValueError,'has been removed'):
                    face.SDMLXLTX2BestFaceIDReferenceLab().configure(
                        self.base|dict(pipeline_contract=pipeline),self.text,self.text,self.latent,
                        self.base,self.image,profile,'unused',42)

    def test_two_stage_distilled_profiles_keep_recipes_without_dynamic(self):
        from .. import ltx2_identity_runtime as identity_runtime
        for pipeline in ('native_distilled','merged_distilled'):
            for profile in ('character sheet',):
                model=self.base|dict(pipeline_contract=pipeline)
                image=torch.ones(1,1024,1536,3) if profile=='character sheet' else self.image
                asset=dict(path=self.entry['path'],identity=face.identity(self.entry['path']))
                def asset_path(kind,name):
                    self.assertEqual(kind,'latent_upscale_models')
                    return self.entry['path']
                with patch('folder_paths.get_full_path',side_effect=asset_path), \
                     patch.object(face,'verify_asset',return_value=asset) as verify:
                    out=face.SDMLXLTX2BestFaceIDReferenceLab().configure(
                        model,self.text,self.text,self.latent,self.base,image,profile,'unused',43,'upscaler')
                    verify.assert_called_once_with(self.entry['path'],face.UPSCALER_SHA256)
                recipe=out[3]['best_faceid']
                self.assertNotIn('dynamic',recipe)
                self.assertEqual(recipe['refine_seed'],43)
                self.assertEqual(out[0]['pipeline_contract'],pipeline)
                expected=identity_runtime.FACE_SHA256['character sheet' if profile=='character sheet' else 'portrait']
                with patch.object(face,'_digest',return_value=expected), \
                     patch.object(identity_runtime,'verify_asset',return_value=asset) as verify, \
                     patch.object(contract,'inspect_ltx2_lora',side_effect=AssertionError('no dynamic inspection')):
                    self.assertEqual(identity_runtime.check_assets(out[0],recipe),[(self.entry['path'],.5)])
                    verify.assert_called_once_with(self.entry['path'],face.UPSCALER_SHA256)
                    with self.assertRaisesRegex(ValueError,'additional Dynamic'):
                        identity_runtime.check_assets(out[0],recipe|dict(dynamic=asset))
                with patch.object(identity_runtime,'run_identity_pipeline',return_value=(1,2,3)) as run:
                    self.assertEqual(nodes.SDMLXLTX2Sampler().sample(*out[:4],self.base,42,'model standard',30,3.,1.),(1,2,3))
                    self.assertEqual(run.call_args.args[3]['best_faceid']['profile'],profile)
                with self.assertRaises(ValueError):
                    face.validate_request(out[0],out[3],self.base,'distilled custom')
                for bad in (dict(runtime_dmd={}),dict(execution_pipeline_contract='dev_cfg'),dict(model_version='2.5')):
                    with self.assertRaises(ValueError):face.validate_request(out[0]|bad,out[3],self.base)
                # Strict asset identity and specialized model profile remain required.
                with self.assertRaises(ValueError):
                    face.validate_request(out[0]|dict(best_faceid_profile='portrait'),out[3],self.base)

    def test_arcface_descriptor_and_i2v_preserved_without_dynamic_adapter(self):
        from .. import ltx2_identity_projector as projector
        descriptor=dict(path='projector',strength=1.5)
        start=torch.zeros(1,128,64,3)
        self.latent |= dict(image=start,image_strength=.6)
        with patch.object(projector,'describe',return_value=descriptor):
            out=self.configure(self.base,identity_projector='projector',id_strength=1.5)
        recipe=out[3]['best_faceid']
        self.assertEqual(recipe['projector'],descriptor)
        self.assertTrue(torch.equal(recipe['arcface_reference'],self.image))
        self.assertIs(out[3]['image'],start)
        self.assertEqual(out[3]['image_strength'],.6)
        self.assertNotIn('dynamic',recipe)


if __name__ == '__main__': unittest.main()
