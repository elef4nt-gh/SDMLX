"""Public FaceID facade / physically MSR-free package, no trained weights."""
import contextlib
import ast
from fnmatch import fnmatch
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from .release_scope import RELEASE_030, LTX_FACEID
from .. import ltx2_identity as face,ltx2_nodes as nodes,ltx2_contract as contract
from .. import ltx2_identity_session as sessions

ROOT=Path(__file__).resolve().parents[1]
LAB_ONLY=('flux2_lab_nodes.py','ltx2_lab_nodes.py','ltx2_msr*.py','web/js/sdmlx_msr_prompt.js',
          'resources/workflows/ltx23/*msr*.json','resources/workflows/ltx23/*best_faceid*.json')


def assert_equal(test,a,b):
    if isinstance(a,torch.Tensor):
        test.assertTrue(torch.equal(a,b));return
    if isinstance(a,dict):
        test.assertEqual(a.keys(),b.keys())
        for k in a:assert_equal(test,a[k],b[k])
    elif isinstance(a,(tuple,list)):
        test.assertEqual(len(a),len(b))
        for x,y in zip(a,b):assert_equal(test,x,y)
    else:test.assertEqual(a,b)


class FaceIDReleaseTests(unittest.TestCase):
    def test_preexisting_portrait_bind_validation_and_reference_code_are_unchanged(self):
        before=ROOT.parent/'lab_snapshots/2026-10-17-faceid-release-boundary/before/ltx2_identity.py'
        if not before.exists():self.skipTest('workspace-only predecessor snapshot')
        old=ast.parse(before.read_text());current=ast.parse((ROOT/'ltx2_identity.py').read_text())
        for name in ('validate_request','bind_model_reference','SDMLXLTX2BestFaceIDReferenceLab'):
            a=next(n for n in old.body if getattr(n,'name',None)==name)
            b=next(n for n in current.body if getattr(n,'name',None)==name)
            if name=='validate_request':
                # Approved neutral-source admission only. Strip those exact
                # additions, then still demand the complete prior validation AST.
                extra_import=next(n for n in b.body if isinstance(n,ast.ImportFrom)
                                  and n.module=='ltx2_contract')
                self.assertEqual([n.name for n in extra_import.names],['is_workflow_source'])
                b.body.remove(extra_import)
                extra=next(n for n in b.body if isinstance(n,ast.Assign)
                           and any(isinstance(t,ast.Name) and t.id=='workflow_recipe' for t in n.targets))
                self.assertEqual(ast.dump(extra.value),ast.dump(ast.parse(
                    'conditioning_only and is_workflow_source(model)',mode='eval').body))
                b.body.remove(extra)
                removed=0
                for expr in ast.walk(b):
                    if isinstance(expr,ast.BoolOp) and any(isinstance(v,ast.UnaryOp)
                            and isinstance(v.op,ast.Not) and isinstance(v.operand,ast.Name)
                            and v.operand.id=='workflow_recipe' for v in expr.values):
                        self.assertIsInstance(expr.op,ast.And)
                        self.assertEqual(len(expr.values),3)
                        expr.values=expr.values[:2];removed+=1
                self.assertEqual(removed,1)
            if name=='SDMLXLTX2BestFaceIDReferenceLab':
                # User-approved menu-only regrouping; every other class AST
                # node, including all signatures/defaults/math, stays exact.
                old_category=next(n for n in a.body if isinstance(n,ast.Assign)
                                  and any(isinstance(t,ast.Name) and t.id=='CATEGORY' for t in n.targets))
                new_category=next(n for n in b.body if isinstance(n,ast.Assign)
                                  and any(isinstance(t,ast.Name) and t.id=='CATEGORY' for t in n.targets))
                self.assertEqual(new_category.value.value,'SDMLX Lab/LTX 2.3')
                new_category.value=old_category.value
            self.assertEqual(ast.dump(a),ast.dump(b),name)
        old=ast.parse((before.parent/'ltx2_msr.py').read_text())
        current=ast.parse((ROOT/'ltx2_contract.py').read_text())
        a=next(n for n in old.body if getattr(n,'name',None)=='supports_distilled_base')
        b=next(n for n in current.body if getattr(n,'name',None)=='supports_distilled_base')
        self.assertEqual([ast.dump(n) for n in a.body if not isinstance(n,(ast.Expr,ast.ImportFrom))],
                         [ast.dump(n) for n in b.body if not isinstance(n,(ast.Expr,ast.ImportFrom))])

    def test_public_schema_has_no_msr_sheet_or_fixed_author_controls(self):
        with patch('folder_paths.get_filename_list',return_value=[]):
            fields=face.SDMLXLTX2FaceIDConditioning.INPUT_TYPES()
        self.assertEqual(list(fields['required']),
            ['sdmlx_model','positive','negative','latent','mlx_vae','reference_image'])
        self.assertEqual(list(fields['optional']),
            ['reference_image_2','identity_projector','id_strength','arcface_mode'])
        self.assertEqual(face.SDMLXLTX2FaceIDConditioning.RETURN_TYPES,
                         face.SDMLXLTX2BestFaceIDReferenceLab.RETURN_TYPES)
        self.assertEqual(face.SDMLXLTX2FaceIDConditioning.CATEGORY,'SDMLX/Conditioning')

    def test_same_recipe_bytes_with_optional_i2v_second_reference_and_arcface(self):
        from .. import ltx2_identity_projector as projector
        text=dict(model_family='ltx2',text='ref_t2v: neutral portrait')
        portrait=torch.linspace(0,1,40*48*3).reshape(1,40,48,3)
        start=torch.ones(1,64,64,3)*.7
        original=portrait.clone()
        for base in ('dev_cfg','native_distilled','merged_distilled'):
            model=dict(model_family='ltx2',model_dir='fixture',pipeline_contract=base)
            for i2v in (False,True):
                for two in (False,True):
                    for arc in (False,True):
                        latent=dict(model_family='ltx2',width=64,height=128,frames=17,frame_rate=24.)
                        if i2v:latent.update(image=start,image_strength=.4)
                        options=dict(reference_image_2=portrait.flip(2) if two else None,
                                     identity_projector='projector' if arc else 'None')
                        descriptor=dict(path='projector',strength=1.,mode='auto_adjust') if arc else None
                        with patch.object(projector,'describe',return_value=descriptor):
                            old=face.SDMLXLTX2BestFaceIDReferenceLab().configure(
                                model,text,text,latent,model,portrait,face.CONDITIONING_ONLY,'unused',42,**options)
                            new=face.SDMLXLTX2FaceIDConditioning().configure(
                                model,text,text,latent,model,portrait,**options)
                        assert_equal(self,old,new)
                        self.assertTrue(torch.equal(portrait,original))
                        self.assertNotIn('best_faceid',latent)
                        self.assertNotIn('msr',new[3])
                        self.assertNotIn('dynamic',new[3]['best_faceid'])
                        if i2v:self.assertIs(new[3]['image'],start)
                        self.assertNotEqual(new[3]['best_faceid']['reference'].data_ptr(),portrait.data_ptr())

    def test_public_facade_rejects_every_msr_attachment_and_compact_duplication(self):
        model=dict(model_family='ltx2');text=dict(model_family='ltx2')
        for extra,latent in (({'msr_contract':contract.MSR_CONTRACT},{}),
                             ({'msr_faceid_contract':contract.MSR_HYBRID_CONTRACT},{}),
                             ({'loras':[{'required_conditioning':contract.MSR_CONTRACT}]},{}),
                             ({},{'msr':{'profile':'author recipe'}})):
            with self.assertRaisesRegex(ValueError,'separate Lab'):
                face.SDMLXLTX2FaceIDConditioning().configure(model|extra,text,text,latent,model,None)
        with self.assertRaisesRegex(ValueError,'not both'):
            face.SDMLXLTX2FaceIDConditioning().configure(model|{face.MODEL_REFERENCE:{}},text,text,{},model,None)

    def test_projector_invalidation_and_single_resident_graph(self):
        from .. import ltx2_identity_projector as projector
        with patch.object(projector,'describe',return_value={'identity':(1,2)}) as describe:
            changed=face.SDMLXLTX2FaceIDConditioning.IS_CHANGED(identity_projector='fixture')
        self.assertEqual(changed,(face.CONDITIONING_ONLY,{'identity':(1,2)}))
        describe.assert_called_once_with('fixture',1.,'auto_adjust',face.CONDITIONING_ONLY)
        graph={'1':{'class_type':'SDMLXLTX2FaceIDConditioning'},'2':{'class_type':'SDMLXLTX2Sampler'}}
        self.assertTrue(sessions.reusable_graph(graph))
        for other in ('SDMLXLTX2MSRReferenceLab','SDMLXLTX2FaceID','SDMLXLTX2BestFaceIDReferenceLab','KSampler'):
            self.assertFalse(sessions.reusable_graph(graph|{'3':{'class_type':other}}))

    def test_public_and_lab_registry_are_independent(self):
        package=importlib.import_module(__package__.rsplit('.',1)[0])
        if RELEASE_030:
            self.assertTrue(LTX_FACEID.isdisjoint(nodes.NODE_CLASS_MAPPINGS))
            self.assertTrue(LTX_FACEID.isdisjoint(package.NODE_CLASS_MAPPINGS))
            self.assertIsNone(importlib.util.find_spec(package.__name__ + '.ltx2_lab_nodes'))
            return
        labs=importlib.import_module('..ltx2_lab_nodes',__package__)
        self.assertTrue(all(k not in nodes.NODE_CLASS_MAPPINGS for k in labs.NODE_CLASS_MAPPINGS))
        self.assertIn('SDMLXLTX2FaceIDConditioning',nodes.NODE_CLASS_MAPPINGS)
        self.assertTrue(all(cls.CATEGORY == 'SDMLX Lab/LTX 2.3' for cls in labs.NODE_CLASS_MAPPINGS.values()))
        real_import=importlib.import_module
        def fail(name,package_name=None):
            if name=='.ltx2_lab_nodes':raise ImportError('isolated Lab fixture')
            return real_import(name,package_name)
        classes={};names={}
        with patch.object(importlib,'import_module',side_effect=fail), \
             patch.dict(package._FAMILY_IMPORT_ERRORS,{},clear=True),contextlib.redirect_stdout(io.StringIO()):
            package._register_families(classes,names)
            self.assertEqual(set(package._FAMILY_IMPORT_ERRORS),{'LTX-2.3 Lab'})
        self.assertIn('SDMLXLTX2FaceIDConditioning',classes)
        self.assertNotIn('SDMLXLTX2MSRReferenceLab',classes)

    def test_promotion_and_registry_exclude_the_same_lab_files(self):
        patterns=(ROOT/'.comfyignore').read_text().splitlines()
        tool=ROOT.parent/'tools/promote_dev_to_release.sh'
        if not tool.exists():self.skipTest('workspace-only promotion tool')
        source=tool.read_text()
        for pattern in LAB_ONLY:
            self.assertIn(pattern,patterns)
            self.assertIn("--exclude='"+pattern+"'",source)

    @unittest.skipIf(RELEASE_030, "LTX FaceID workflows belong to the development profile")
    def test_public_workflows_use_only_portrait_facade_and_valid_links(self):
        for i2v,name in ((False,'faceid'),(True,'faceid_i2v')):
            workflow=json.loads((ROOT/f'resources/workflows/ltx23/sdmlx_ltx23_{name}.json').read_text())
            by_id={n['id']:n for n in workflow['nodes']}
            types=[n['type'] for n in workflow['nodes']]
            self.assertIn('SDMLXLTX2FaceIDConditioning',types)
            self.assertFalse(any('MSR' in t or 'ReferenceLab' in t for t in types))
            face_node=next(n for n in workflow['nodes'] if n['type']=='SDMLXLTX2FaceIDConditioning')
            self.assertEqual(face_node['widgets_values'],['None',1.,'auto_adjust'])
            sampler=next(n for n in workflow['nodes'] if n['type']=='SDMLXLTX2Sampler')
            self.assertEqual(sampler['widgets_values'][2],'distilled')
            self.assertEqual(sampler['widgets_values'][6:8],[8,3])
            self.assertEqual(sampler['widgets_values'][-1],'Half → Full')
            conditioning=next(n for n in workflow['nodes'] if n['type']=='SDMLX_LTX2Conditioning')
            self.assertEqual(any(s.get('name')=='image' and s.get('link') is not None for s in conditioning['inputs']),i2v)
            for link_id,src,src_slot,dst,dst_slot,kind in workflow['links']:
                self.assertIn(link_id,by_id[src]['outputs'][src_slot]['links'])
                self.assertEqual(by_id[dst]['inputs'][dst_slot]['link'],link_id)
                self.assertEqual(by_id[src]['outputs'][src_slot]['type'],kind)
                self.assertEqual(by_id[dst]['inputs'][dst_slot]['type'],kind)
            self.assertNotIn('/Users/',json.dumps(workflow))

    @unittest.skipIf(RELEASE_030, "LTX FaceID workflows belong to the development profile")
    def test_actual_package_boot_and_faceid_dispatch_without_any_msr_files(self):
        # Fresh process/real copy: no already imported modules, symlink escape,
        # directory-name magic or dependency stubs can hide a hard Lab import.
        with tempfile.TemporaryDirectory(prefix='sdmlx-faceid-release-') as temp:
            stage=Path(temp)/'sdmlx_release_candidate'
            def ignored(directory,names):
                relative=Path(directory).relative_to(ROOT)
                return [n for n in names if n in ('.git','__pycache__','.pytest_cache')
                    or n.endswith(('.pyc','.log'))
                    or any(fnmatch((relative/n).as_posix(),p) for p in LAB_ONLY)]
            shutil.copytree(ROOT,stage,ignore=ignored)
            code=r'''
import importlib,json,pathlib,sys,tempfile
from unittest.mock import patch
sys.path.insert(0,sys.argv[2])
import nodes
import torch
sys.path.insert(0,sys.argv[1])
p=importlib.import_module("sdmlx_release_candidate")
f=importlib.import_module(p.__name__+".ltx2_identity")
c=importlib.import_module(p.__name__+".ltx2_contract")
n=importlib.import_module(p.__name__+".ltx2_nodes")
assert not p._FAMILY_IMPORT_ERRORS,p._FAMILY_IMPORT_ERRORS
assert "SDMLXLTX2FaceIDConditioning" in p.NODE_CLASS_MAPPINGS
assert not any("MSR" in k or "BestFaceIDReferenceLab" in k for k in p.NODE_CLASS_MAPPINGS)
root=pathlib.Path(p.__file__).parent
assert not list(root.glob("ltx2_msr*.py"))
for path in (root/"resources/workflows/ltx23").glob("*.json"):
    graph=json.loads(path.read_text())
    assert not any("MSR" in node["type"] or "ReferenceLab" in node["type"] for node in graph["nodes"]),path
model=dict(model_family="ltx2",model_dir="fixture",pipeline_contract="native_distilled")
text=dict(model_family="ltx2",text="ref_t2v: neutral portrait")
portrait=torch.zeros(1,32,32,3)
for i2v in (False,True):
    latent=dict(model_family="ltx2",width=64,height=64,frames=9,frame_rate=24.)
    if i2v:latent.update(image=torch.ones(1,64,64,3),image_strength=.5)
    out=f.SDMLXLTX2FaceIDConditioning().configure(model,text,text,latent,model,portrait)
    with patch.object(n,"run_distilled_pipeline",return_value=(1,2,3)) as run:
        n.SDMLXLTX2Sampler().sample(*out[:4],model,42,"distilled",30,3.,1.,resolution_mode="Half → Full")
    assert run.call_args.args[2]["best_faceid"]["profile"]==f.CONDITIONING_ONLY
    assert ("image" in run.call_args.args[2])==i2v
    plan=run.call_args.kwargs["sampling"]
    assert (len(plan["stage1_sigmas"]),len(plan["stage2_sigmas"]))==(9,4)
    assert plan["stage2_sigmas"]==[.85,.725,.4219,0.]
with tempfile.TemporaryDirectory() as assets:
    weight=pathlib.Path(assets)/"fixture.safetensors";weight.write_bytes(b"tiny admission only")
    st=weight.stat()
    entry=dict(path=str(weight),kind="standard_audio_video",strength=1.,required_conditioning=f.CONTRACT,
               file_identity=dict(size=st.st_size,mtime_ns=st.st_mtime_ns))
    assert c.runtime_lora_paths(out[0]|dict(loras=[entry]))==[(str(weight.resolve()),1.)]
# Exercise the real existing native two-stage FaceID/I2V hooks too, using
# supplied tiny model/context/latent fixtures rather than trained assets.
fixture=importlib.import_module(p.__name__+".tests.test_ltx_unified_portrait").NativeUnifiedTests()
fixture.setUp()
for with_start in (False,True):
    fixture.test_full_pipeline_combines_start_frame_and_faceid_with_both_samplers(
        reference_frames=2,use_start=with_start)
try:
    n.SDMLXLTX2Sampler().sample(model,text,text,dict(msr={"profile":"author recipe"}),model,42,"distilled",30,3.,1.)
except ValueError as e:assert "Lab-only" in str(e),e
else:raise AssertionError("MSR silently admitted in release")
assert not any(k.startswith(p.__name__+".ltx2_msr") or k==p.__name__+".ltx2_lab_nodes" for k in sys.modules)
print(json.dumps(dict(public_faceid=True,i2v=True,msr_imports=False,msr_nodes=False,curves="unchanged8/3")))
'''
            env=dict(os.environ,PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
            import folder_paths
            comfy_root=str(Path(folder_paths.__file__).parent)
            result=subprocess.run([sys.executable,'-c',code,temp,comfy_root],text=True,capture_output=True,env=env)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertIn('"msr_imports": false',result.stdout)


if __name__=='__main__':unittest.main()
