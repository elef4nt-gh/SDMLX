"""Automatic loader surface and preserved legacy serialization; no downloads."""
import ast
from pathlib import Path
import unittest
from unittest.mock import patch

from .. import nodes


class LoaderAutoTests(unittest.TestCase):
    def test_widget_order_options_and_default_unchanged_except_visibility(self):
        with patch.object(nodes,'sdmlx_checkpoint_display_options',return_value=(['fixture'],{})):
            schema=nodes.SDMLX_LoaderUniversal.INPUT_TYPES()
        self.assertEqual(list(schema['required']),['ckpt_name','memory_assist'])
        self.assertEqual(list(schema['required'])+list(schema['optional']),['ckpt_name','memory_assist','source_contract'])
        spec,options=schema['optional']['source_contract']
        self.assertEqual(options['default'],'auto')
        self.assertIs(options['hidden'],True)
        self.assertNotIn('advanced',options)
        self.assertEqual(options['surfaces'],dict(canvas='never',vueNode='never',panel='never'))
        self.assertIn('auto',spec)
        self.assertIn('LTX-2 Base/Dev',spec)
        self.assertIn('LTX-2 Distilled',spec)
        self.assertIn('Krea 2 Raw',spec)
        self.assertIn('Krea 2 Turbo',spec)
        self.assertTrue(any('Redgraft' in item for item in spec))
        self.assertNotIn('advanced',schema['required']['ckpt_name'][-1] if isinstance(schema['required']['ckpt_name'][-1],dict) else {})
        self.assertNotIn('advanced',schema['required']['memory_assist'][1])
        self.assertIs(nodes.NODE_CLASS_MAPPINGS['SDMLX_CheckpointLoader'],nodes.SDMLX_LoaderUniversal)

    def test_entire_loader_execution_and_all_other_source_unchanged(self):
        source=Path(nodes.__file__)
        before=source.parent.parent/'lab_snapshots/2026-10-17-loader-advanced/before/nodes.py'
        if not before.exists():self.skipTest('workspace predecessor comparison')
        old=ast.parse(before.read_text());new=ast.parse(source.read_text())
        cls=next(n for n in new.body if isinstance(n,ast.ClassDef) and n.name=='SDMLX_LoaderUniversal')
        schema=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='INPUT_TYPES')
        result=next(n for n in ast.walk(schema) if isinstance(n,ast.Return)).value
        self.assertEqual([k.value for k in result.keys],['required','optional'])
        required,optional=result.values
        self.assertEqual([k.value for k in optional.keys],['source_contract'])
        required.keys.extend(optional.keys);required.values.extend(optional.values)
        result.keys=result.keys[:1];result.values=result.values[:1]
        changed=0
        for item in ast.walk(schema):
            if isinstance(item,ast.Dict):
                keys=[key.value if isinstance(key,ast.Constant) else None for key in item.keys]
                if 'hidden' in keys and 'surfaces' in keys and 'default' in keys:
                    self.assertEqual(keys,['default','hidden','surfaces'])
                    item.keys=item.keys[:1];item.values=item.values[:1];changed+=1
        self.assertEqual(changed,1)
        self.assertEqual(ast.dump(old),ast.dump(new),'Only optional legacy input and hidden/surfaces metadata may change')

    def test_auto_loads_ambiguous_ltx_neutrally_instead_of_guessing(self):
        from types import SimpleNamespace
        from ..ltx2_conversion.loader import resolve_variant
        unknown=SimpleNamespace(variant_evidence='filename:looks-distilled',variant_hint='distilled')
        self.assertEqual(resolve_variant(unknown,'auto'),('unclassified','workflow_selected'))
        self.assertEqual(resolve_variant(unknown,'LTX-2 Base/Dev'),('dev','dev_cfg'))
        self.assertEqual(resolve_variant(unknown,'LTX-2 Distilled'),('distilled','native_distilled'))

    def test_auto_does_not_need_a_removed_widget(self):
        from types import SimpleNamespace
        from ..ltx2_conversion.loader import resolve_variant
        self.assertEqual(resolve_variant(SimpleNamespace(variant_evidence=None,variant_hint=None),'auto'),
                         ('unclassified','workflow_selected'))

    def test_complete_package_load_does_not_need_an_explicit_source_selection(self):
        from .. import krea2_assets
        with patch.object(nodes,'set_memory_assist',return_value='auto'), \
             patch.object(nodes,'sdmlx_package_from_model_selection',return_value='known.sdmlx'), \
             patch.object(nodes,'cache_dir',return_value='/test'), \
             patch.object(nodes.os.path,'isdir',return_value=True), \
             patch.object(nodes,'load_sdmlx_package',return_value=('model','clip','vae')) as load, \
             patch.object(krea2_assets,'looks_like_checkpoint',side_effect=AssertionError('no raw import')):
            self.assertEqual(nodes.SDMLX_LoaderUniversal().load_ckpt('known.sdmlx'),('model','clip','vae'))
        load.assert_called_once_with('/test/known.sdmlx',preload=False,memory_assist='auto')


if __name__=='__main__':unittest.main()
