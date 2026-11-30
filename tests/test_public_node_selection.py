"""Public Suite vs local diagnostics; real isolated package, no model weights."""
import ast
import contextlib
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

from .release_scope import RELEASE_030
from .. import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from .. import flux2_nodes as flux, krea2_reference_nodes as krea

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=__package__.rsplit('.',1)[0]
EXCLUDED=('flux2_lab_nodes.py','ltx2_lab_nodes.py','ltx2_msr*.py',
          'web/js/sdmlx_msr_prompt.js','resources/workflows/ltx23/*msr*.json',
          'resources/workflows/ltx23/*best_faceid*.json')
LAB_IDS={'SDMLXFlux2LabRuntimePlan','SDMLXFlux2LabKSampler','SDMLXMSRPrompt',
         'SDMLXLiconMSRPrepare','SDMLXLTX2MSRReferenceLab','SDMLXLTX2BestFaceIDReferenceLab'}
KREA_IDS={'SDMLXTextEncodeKrea2OstrisEdit','SDMLXKrea2OstrisEditModelPatch',
          'SDMLXKrea2EditGroundedEncode','SDMLXKrea2EditModelPatch'}


class PublicNodeSelectionTests(unittest.TestCase):
    def test_local_lab_ids_still_work_but_not_in_public_family_or_fallback(self):
        package=importlib.import_module(PACKAGE)
        if RELEASE_030:
            self.assertIsNone(importlib.util.find_spec(PACKAGE + '.flux2_lab_nodes'))
            self.assertTrue(LAB_IDS.isdisjoint(NODE_CLASS_MAPPINGS))
            self.assertTrue(LAB_IDS.isdisjoint(package._NODE_DISPLAY_NAMES))
            return
        labs=importlib.import_module(PACKAGE+'.flux2_lab_nodes')
        self.assertEqual(set(labs.NODE_CLASS_MAPPINGS),{'SDMLXFlux2LabRuntimePlan','SDMLXFlux2LabKSampler'})
        for name,cls in labs.NODE_CLASS_MAPPINGS.items():
            self.assertIs(cls,getattr(flux,name))
            self.assertIs(cls,NODE_CLASS_MAPPINGS[name])
            self.assertEqual(cls.CATEGORY,'SDMLX Lab/FLUX.2')
            self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS[name],labs.NODE_DISPLAY_NAME_MAPPINGS[name])
            self.assertNotIn(name,flux.NODE_CLASS_MAPPINGS)
        self.assertFalse(LAB_IDS & package._NODE_DISPLAY_NAMES.keys())
        self.assertFalse(LAB_IDS & package._NODE_CATEGORIES.keys())

    def test_failed_flux_lab_import_does_not_hide_public_flux_or_other_families(self):
        package=importlib.import_module(PACKAGE)
        original=importlib.import_module
        def fail(name,package_name=None):
            if name=='.flux2_lab_nodes':raise RuntimeError('isolated diagnostic fixture')
            return original(name,package_name)
        classes={};names={}
        with patch.object(importlib,'import_module',side_effect=fail), \
             patch.dict(package._FAMILY_IMPORT_ERRORS,{},clear=True),contextlib.redirect_stdout(io.StringIO()):
            package._register_families(classes,names)
            self.assertEqual(set(package._FAMILY_IMPORT_ERRORS), set() if RELEASE_030 else {'FLUX.2 Lab'})
        self.assertNotIn('SDMLXFlux2LabKSampler',classes)
        for name in ('SDMLXFlux2KleinKSampler','SDMLXFlux2KleinEnhancedEditSampler',
                     'SDMLXQwen21Conditioning','SDMLXLTX2Sampler',*KREA_IDS):
            self.assertIn(name,classes)

    def test_krea_reference_nodes_are_public_with_unchanged_ids_and_categories(self):
        package=importlib.import_module(PACKAGE)
        self.assertEqual(set(krea.NODE_CLASS_MAPPINGS),KREA_IDS)
        for name in KREA_IDS:
            self.assertIs(NODE_CLASS_MAPPINGS[name],krea.NODE_CLASS_MAPPINGS[name])
            self.assertEqual(NODE_CLASS_MAPPINGS[name].CATEGORY,'SDMLX/Conditioning')
            self.assertEqual(package._make_unavailable_node(name).CATEGORY,'SDMLX/Conditioning')

    def test_entire_execution_source_is_preserved_except_registration_and_categories(self):
        before=ROOT.parent/'lab_snapshots/2026-10-17-public-node-selection/before/sdmlx_dev'
        if not before.is_dir():self.skipTest('workspace predecessor gate')
        for filename in ('flux2_nodes.py','krea2_reference_nodes.py'):
            old=ast.parse((before/filename).read_text());new=ast.parse((ROOT/filename).read_text())
            class StripRegistrationMetadata(ast.NodeTransformer):
                def visit_Assign(self,node):
                    if any(isinstance(t,ast.Name) and t.id in ('NODE_CLASS_MAPPINGS','NODE_DISPLAY_NAME_MAPPINGS')
                           for t in node.targets):return None
                    if any(isinstance(t,ast.Name) and t.id=='CATEGORY' for t in node.targets):
                        node.value=ast.Constant('menu metadata')
                    return self.generic_visit(node)
                def visit_Module(self,node):
                    if node.body and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant):
                        node.body=node.body[1:]  # module-level status prose, not execution
                    return self.generic_visit(node)
            self.assertEqual(ast.dump(StripRegistrationMetadata().visit(old)),
                             ast.dump(StripRegistrationMetadata().visit(new)),filename)

    def test_registry_and_workspace_packaging_exclude_same_optional_labs(self):
        ignores=(ROOT/'.comfyignore').read_text().splitlines()
        for item in EXCLUDED:self.assertIn(item,ignores)
        tool=ROOT.parent/'tools/promote_dev_to_release.sh'
        if tool.exists():
            script=tool.read_text()
            for item in EXCLUDED:self.assertIn("--exclude='"+item+"'",script)
            self.assertIn('flux2_lab_nodes.py|ltx2_lab_nodes.py',script)
        # Shared production dependencies with historical Lab names MUST remain.
        for name in ('ltx25_lab.py','ltx25_worker.py','qwen21_nodes.py','qwen21_native/contract.py',
                     'krea2_nodes.py','krea2_native/transformer.py','flux2_nodes.py'):
            self.assertTrue((ROOT/name).is_file(),name)
            self.assertFalse(any(fnmatch(name,p) for p in EXCLUDED),name)

    @unittest.skipIf(RELEASE_030, "Development export includes Prompt Enhance and LTX FaceID")
    def test_real_public_package_registers_and_exercises_all_four_families_without_labs(self):
        with tempfile.TemporaryDirectory(prefix='sdmlx-public-selection-') as temporary:
            stage=Path(temporary)/'sdmlx_public_candidate'
            def ignored(directory,names):
                relative=Path(directory).relative_to(ROOT)
                return [name for name in names if name in ('.git','__pycache__','.pytest_cache')
                        or name.endswith(('.pyc','.log'))
                        or any(fnmatch((relative/name).as_posix(),p) for p in EXCLUDED)]
            shutil.copytree(ROOT,stage,ignore=ignored)
            script=r'''
import importlib,importlib.abc,json,os,pathlib,sys,unittest
from unittest.mock import patch
sys.path.insert(0,sys.argv[2])
import nodes
sys.path.insert(0,sys.argv[1])
p=importlib.import_module('sdmlx_public_candidate')
root=pathlib.Path(p.__file__).resolve().parent
assert not p._FAMILY_IMPORT_ERRORS,p._FAMILY_IMPORT_ERRORS
assert set(p.NODE_CLASS_MAPPINGS)==set(p._NODE_DISPLAY_NAMES),(
    set(p.NODE_CLASS_MAPPINGS)-set(p._NODE_DISPLAY_NAMES),set(p._NODE_DISPLAY_NAMES)-set(p.NODE_CLASS_MAPPINGS))
assert set(p.NODE_CLASS_MAPPINGS)==set(p.NODE_DISPLAY_NAME_MAPPINGS)
catalog={}
for name,cls in p.NODE_CLASS_MAPPINGS.items():
    category=cls.define_schema().category if hasattr(cls,'define_schema') else cls.CATEGORY
    if name in ('SDMLX_MOSSAnyPaintPrepare','SDMLX_MOSSAnyPaintEncode','SDMLX_MOSSAnyPaintModelPatch'):
        assert category == 'MOSS/AnyPaint',(name,category)
    else:
        assert category.startswith('SDMLX/'),(name,category)
    assert 'Lab' not in name and 'MSR' not in name,name
    catalog[name]=dict(name=p.NODE_DISPLAY_NAME_MAPPINGS[name],category=category)
assert not (root/'flux2_lab_nodes.py').exists()
assert not (root/'ltx2_lab_nodes.py').exists()
assert not list(root.glob('ltx2_msr*.py'))
for name in ('SDMLX_CheckpointLoader','SDMLX_CLIPLoader','SDMLX_KSampler','SDMLX_VAEDecode',
             'SDMLXQwen21Conditioning','SDMLXTextGenerateQwen21','SDMLXLTX2Sampler',
             'SDMLXLTX2FaceID','SDMLXLTX2FaceIDConditioning','SDMLXKrea2EditModelPatch',
             'SDMLXKrea2EditGroundedEncode','SDMLXTextEncodeKrea2OstrisEdit','SDMLXKrea2OstrisEditModelPatch'):
    assert name in p.NODE_CLASS_MAPPINGS,name
# Ensure the family implementations resolve INSIDE the copy, not to the old
# standalone plugins or the source development package.
for suffix in ('qwen21_native.contract','krea2_native.transformer','ltx25_lab','ltx2_nodes'):
    module=importlib.import_module(p.__name__+'.'+suffix)
    pathlib.Path(module.__file__).resolve().relative_to(root)
for path in (root/'resources/workflows').rglob('*.json'):
    graph=json.loads(path.read_text())
    for node in graph.get('nodes',[]):
        name=node['type']
        if name.startswith('SDMLX'):
            assert name in p.NODE_CLASS_MAPPINGS,(path,name)
            assert 'Lab' not in name and 'MSR' not in name,(path,name)
# Existing focused fixtures execute shared runtime/dispatch/preparation math,
# plus the actual four-family shipped graph schemas. No trained assets.
names=['test_ltx25_workflows','test_ltx_distilled_comfy','test_qwen21_suite','test_krea2_suite','test_krea2_reference']
suite=unittest.defaultTestLoader.loadTestsFromNames([p.__name__+'.tests.'+n for n in names])
result=unittest.TextTestRunner(verbosity=1).run(suite)
assert result.wasSuccessful()
assert not result.skipped,result.skipped
assert not any(k.startswith(p.__name__+'.ltx2_msr') or k.endswith('.flux2_lab_nodes')
               or k==p.__name__+'.ltx2_lab_nodes' for k in sys.modules)
assert not any(k=='sdmlx_dev' or k.startswith('sdmlx_dev.') for k in sys.modules)
# Registry/non-Apple bootstrap must expose exactly the same public IDs. Block
# only the fresh package's dependency edge, without faking any model runtime.
class MissingMLX(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname=='sdmlx_public_fallback.nodes':
            raise ModuleNotFoundError('No module named mlx',name='mlx')
finder=MissingMLX();sys.meta_path.insert(0,finder)
try:
    spec=importlib.util.spec_from_file_location('sdmlx_public_fallback',root/'__init__.py',
                                               submodule_search_locations=[str(root)])
    fallback=importlib.util.module_from_spec(spec);sys.modules[spec.name]=fallback
    spec.loader.exec_module(fallback)
finally:sys.meta_path.remove(finder)
assert set(fallback.NODE_CLASS_MAPPINGS)==set(p.NODE_CLASS_MAPPINGS)
for name,cls in fallback.NODE_CLASS_MAPPINGS.items():assert cls.CATEGORY.startswith('SDMLX/'),name
report=dict(public_nodes=len(p.NODE_CLASS_MAPPINGS),families=['LTX2.3','LTX2.5','Qwen2.1','Krea2'],
            labs=False,fallback_equal=True,fixture_tests=result.testsRun)
if os.environ.get('SDMLX_PUBLIC_SELECTION_REPORT'):
    pathlib.Path(os.environ['SDMLX_PUBLIC_SELECTION_REPORT']).write_text(json.dumps(report|dict(catalog=catalog),indent=2)+'\n')
print(json.dumps(report))
'''
            import folder_paths
            env=dict(os.environ,PYTHONPATH=os.pathsep.join(str(p) for p in sys.path if p),
                     SDMLX_KREA_OFFICIAL_REFERENCE=str(ROOT.parent/'krea2_lab/external_refs/krea-2-official/mmdit.py'),
                     SDMLX_KREA_REFERENCE_ROOT=str(ROOT.parent/'krea2_lab/external_refs'))
            run=subprocess.run([sys.executable,'-c',script,temporary,str(Path(folder_paths.__file__).parent)],
                               env=env,text=True,capture_output=True)
            self.assertEqual(run.returncode,0,run.stdout+run.stderr)
            self.assertIn('"labs": false',run.stdout)
            self.assertIn('"fallback_equal": true',run.stdout)
            report=next(json.loads(line) for line in reversed(run.stdout.splitlines()) if line.startswith('{"public_nodes":'))
            print('Public-package gate: '+json.dumps(report),flush=True)


if __name__=='__main__':unittest.main()
