"""Small CPU/path tests; no Suite import, no model weights or Comfy process."""
import ast
import asyncio
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import folder_paths
import numpy as np
import torch
from PIL import Image
from aiohttp import web
from aiohttp.test_utils import make_mocked_request

SUITE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('image_browser_candidate', SUITE / 'image_browser.py')
browser = importlib.util.module_from_spec(spec)
spec.loader.exec_module(browser)


def extracted_nodes():
    names = {'resolve_comfy_mask_editor_sources', 'load_comfy_image_rgb_and_mask',
             'comfy_image_source_digest', 'SDMLX_LoadImageAdvanced', 'SDMLX_LoadImageScale'}
    tree = ast.parse((SUITE / 'nodes.py').read_text())
    tree.body = [n for n in tree.body if getattr(n, 'name', None) in names]
    package = types.ModuleType('image_browser_fixture')
    package.__path__ = [str(SUITE)]
    sys.modules[package.__name__] = package
    sys.modules[package.__name__ + '.image_browser'] = browser
    ns = dict(__name__='image_browser_fixture.nodes', __package__='image_browser_fixture',
              Path=Path, Image=Image, torch=torch, np=np, hashlib=hashlib, json=json, math=math)
    exec(compile(tree, str(SUITE / 'nodes.py'), 'exec'), ns)
    return types.SimpleNamespace(**ns)


nodes = extracted_nodes()


class ImageBrowserTests(unittest.TestCase):
    def setUp(self):
        browser.clear_image_browser_caches()
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.input = self.root / 'input'; self.input.mkdir()
        self.output = self.root / 'output'; self.output.mkdir()
        self.old_input = folder_paths.get_input_directory()
        self.old_output = folder_paths.get_output_directory()
        folder_paths.set_input_directory(str(self.input))
        folder_paths.set_output_directory(str(self.output))

    def tearDown(self):
        browser.clear_image_browser_caches()
        folder_paths.set_input_directory(self.old_input)
        folder_paths.set_output_directory(self.old_output)
        self.temp.cleanup()

    def image(self, relative, kind='input', color=(10, 20, 30, 128)):
        p = (self.input if kind == 'input' else self.output) / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGBA', (8, 4), color).save(p)
        return p

    def test_recursive_discovery_duplicates_unicode_and_filter(self):
        self.image('same.png'); self.image('porträts/子 & #/same.png')
        self.image('same.png', 'output'); self.image('run/day/same.png', 'output')
        (self.input / 'notes.txt').write_text('text')
        self.assertEqual(browser.image_choices(), ['same.png', 'porträts/子 & #/same.png',
                         'same.png [output]', 'run/day/same.png [output]'])
        for value in browser.image_choices():
            self.assertTrue(folder_paths.exists_annotated_filepath(value))
            self.assertTrue(nodes.SDMLX_LoadImageAdvanced.VALIDATE_INPUTS(value))

    def test_root_and_folder_listing(self):
        self.image('a.png'); self.image('nested/b.png'); self.image('nested/deep/c.png')
        root = browser.browse_images()
        self.assertEqual(root['directories'], ['nested'])
        self.assertEqual([r['value'] for r in root['images']], ['a.png'])
        folder = browser.browse_images(subfolder='nested')
        self.assertEqual(folder['directories'], ['nested/deep'])
        self.assertEqual([r['value'] for r in folder['images']], ['nested/b.png'])

    def test_search_recursive_scoped_and_casefold(self):
        self.image('nested/Äpfel.png'); self.image('outside/Äpfel.png')
        result = browser.browse_images(subfolder='nested', query='äPFEL')
        self.assertEqual([r['value'] for r in result['images']], ['nested/Äpfel.png'])

    def test_pagination_no_duplicates(self):
        for i in range(7): self.image(f'{i}.png')
        pages = [browser.browse_images(offset=i, limit=3) for i in (0, 3, 6)]
        self.assertTrue(all(p['total'] == 7 for p in pages))
        self.assertEqual([r['filename'] for p in pages for r in p['images']], [f'{i}.png' for i in range(7)])

    def test_numbered_names_sort_naturally_across_pages_and_sources(self):
        for i in reversed(range(1, 106)):
            self.image(f'run/image_{i}_.png')
        self.image('run/image_002_.png')
        for i in (100, 2, 10, 1):
            self.image(f'image_{i}_.png', 'output')
        pages = [browser.browse_images(subfolder='run', offset=offset, limit=17)
                 for offset in range(0, 106, 17)]
        names = [row['filename'] for page in pages for row in page['images']]
        expected = ['image_1_.png','image_2_.png','image_002_.png'] + [f'image_{i}_.png' for i in range(3,106)]
        self.assertEqual(names, expected)
        self.assertEqual(len(set(names)), 106)
        output = browser.browse_images(kind='output')
        self.assertEqual([row['filename'] for row in output['images']],
                         ['image_1_.png','image_2_.png','image_10_.png','image_100_.png'])
        choices = browser.image_choices()
        self.assertEqual([name for name in choices if name.endswith(' [output]')],
                         [f'image_{i}_.png [output]' for i in (1,2,10,100)])
        self.assertEqual([name.removeprefix('run/') for name in choices if name.startswith('run/')], expected)

    def test_numbered_folders_and_search_keep_natural_order(self):
        for folder in ('folder10','folder2','folder100','folder1'):
            self.image(f'{folder}/result10.png')
            self.image(f'{folder}/result2.png')
        self.assertEqual(browser.browse_images()['directories'],
                         ['folder1','folder2','folder10','folder100'])
        found = browser.browse_images(query='result')
        self.assertEqual([row['value'] for row in found['images']],
                         [f'{folder}/result{number}.png' for folder in ('folder1','folder2','folder10','folder100')
                          for number in (2,10)])

    def test_refresh_observes_add_delete_and_missing_folder(self):
        p = self.image('nested/a.png')
        self.assertEqual(browser.browse_images(subfolder='nested')['total'], 1)
        p.unlink()
        self.assertEqual(browser.browse_images(subfolder='nested')['total'], 0)
        self.image('nested/new.png')
        self.assertEqual(browser.browse_images(subfolder='nested')['images'][0]['filename'], 'new.png')
        with self.assertRaises(FileNotFoundError): browser.browse_images(subfolder='missing')

    def test_path_confinement_and_invalid_parameters(self):
        for path in ['../output', '/tmp', 'a/../../b', 'a\\b', 'C:/x', '\x00']:
            with self.subTest(path=path), self.assertRaises(ValueError): browser.browse_images(subfolder=path)
        for kwargs in [{'kind': 'temp'}, {'kind':'wrong'}, {'offset':-1}, {'limit':0}, {'limit':101}, {'query':'x'*257}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError): browser.browse_images(**kwargs)

    def test_symlinks_do_not_escape_or_cycle(self):
        self.image('inside/a.png'); self.image('outside.png','output')
        (self.input/'alias').symlink_to(self.input/'inside', target_is_directory=True)
        (self.input/'loop').symlink_to(self.input, target_is_directory=True)
        (self.input/'escape.png').symlink_to(self.output/'outside.png')
        (self.input/'same.png').symlink_to(self.input/'inside/a.png')
        self.assertEqual(browser.image_choices(), ['same.png','inside/a.png','outside.png [output]'])
        self.assertEqual(browser.browse_images()['directories'], ['inside'])
        for subfolder in ('alias', 'loop', 'loop/loop'):
            with self.assertRaises(ValueError): browser.browse_images(subfolder=subfolder)

    def test_configured_root_can_be_symlink(self):
        self.image('a.png')
        link=self.root/'input-alias'; link.symlink_to(self.input,target_is_directory=True)
        folder_paths.set_input_directory(str(link))
        self.assertEqual(browser.image_choices(), ['a.png'])

    def test_schema_order_and_output_defaults_unchanged(self):
        self.image('original.png'); self.image('generated.png','output')
        simple=nodes.SDMLX_LoadImageScale.INPUT_TYPES()['required']
        advanced=nodes.SDMLX_LoadImageAdvanced.INPUT_TYPES()['required']
        self.assertEqual(list(simple), ['image','scale_to_mp','original_size'])
        self.assertEqual(list(advanced), ['image','scale_mode','upscale_method','mask_method','megapixels',
                         'max_side','allow_upscale','width','height','scale_by','multiple'])
        self.assertEqual(simple['image'], advanced['image'])
        self.assertEqual(simple['image'][0], ['original.png','generated.png [output]'])
        self.assertEqual(simple['scale_to_mp'][1]['default'], 1.0)
        self.assertFalse(simple['original_size'][1]['default'])
        self.assertEqual(advanced['scale_mode'][1]['default'], 'original')
        self.assertEqual(nodes.SDMLX_LoadImageScale.RETURN_TYPES, ('IMAGE','MASK'))
        self.assertEqual(nodes.SDMLX_LoadImageAdvanced.RETURN_TYPES, ('IMAGE','MASK','INT','INT'))

    def test_actual_output_decode_and_legacy_validation(self):
        self.image('same.png', color=(255,0,0,255))
        self.image('same.png','output',color=(0,255,0,128))
        # Device routing is pinned to CPU only in this fixture; decoder is actual code.
        mm=types.ModuleType('comfy.model_management')
        mm.intermediate_dtype=lambda:torch.float32
        mm.intermediate_device=lambda:torch.device('cpu')
        import comfy
        with patch.dict(sys.modules, {'comfy.model_management':mm}), patch.object(comfy,'model_management',mm,create=True):
            image,mask=nodes.SDMLX_LoadImageAdvanced._load_like_comfy('same.png [output]')
        self.assertEqual(tuple(image.shape),(1,4,8,3))
        self.assertTrue(torch.equal(image[...,1],torch.ones(1,4,8)))
        self.assertTrue(torch.equal(image[...,0],torch.zeros(1,4,8)))
        self.assertTrue(torch.allclose(mask,torch.full((1,4,8),127/255)))
        for value in ['same.png','same.png [input]','same.png [output]']:
            self.assertIs(nodes.SDMLX_LoadImageScale.VALIDATE_INPUTS(value), True)
            self.assertEqual(len(nodes.SDMLX_LoadImageScale.IS_CHANGED(value)),64)
        self.assertIsInstance(nodes.SDMLX_LoadImageAdvanced.VALIDATE_INPUTS('missing.png'),str)

    def test_companion_rgb_mask_and_both_file_digest(self):
        mask=self.image('clipspace/clipspace-painted-masked-123.png',color=(255,0,0,0))
        rgb=self.image('clipspace/clipspace-painted-123.png',color=(0,0,255,255))
        image,alpha=nodes.load_comfy_image_rgb_and_mask(mask)
        self.assertTrue(torch.equal(image[...,2],torch.ones(1,4,8)))
        self.assertTrue(torch.equal(alpha,torch.ones(1,4,8)))
        before=nodes.SDMLX_LoadImageAdvanced.IS_CHANGED('clipspace/'+mask.name)
        Image.new('RGB',(8,4),(0,255,0)).save(rgb)
        after=nodes.SDMLX_LoadImageAdvanced.IS_CHANGED('clipspace/'+mask.name)
        self.assertNotEqual(before,after)
        Image.new('RGBA',(8,4),(0,0,0,255)).save(mask)
        self.assertNotEqual(after,nodes.SDMLX_LoadImageAdvanced.IS_CHANGED('clipspace/'+mask.name))

    def test_scale_loader_original_size_switch_preserves_mask_and_legacy_mode(self):
        mask_path=self.input/'clipspace'/'clipspace-painted-masked-123.png'
        mask_path.parent.mkdir()
        rgb_path=mask_path.with_name('clipspace-painted-123.png')
        pixels=np.zeros((25,37,4),dtype=np.uint8)
        pixels[...,0]=173; pixels[...,3]=255; pixels[3:12,5:17,3]=0
        Image.fromarray(pixels).save(mask_path)
        Image.new('RGB',(37,25),(7,91,221)).save(rgb_path)
        mm=types.ModuleType('comfy.model_management')
        mm.intermediate_dtype=lambda:torch.float32
        mm.intermediate_device=lambda:torch.device('cpu')
        import comfy
        with patch.dict(sys.modules, {'comfy.model_management':mm}), patch.object(comfy,'model_management',mm,create=True):
            image,mask=nodes.SDMLX_LoadImageScale().load_image('clipspace/'+mask_path.name,original_size=True)
            old_image,old_mask=nodes.SDMLX_LoadImageScale().load_image('clipspace/'+mask_path.name,scale_to_mp=.01)
            expected=nodes.SDMLX_LoadImageAdvanced().load_image('clipspace/'+mask_path.name,scale_mode='megapixels',
                megapixels=.01,allow_upscale=True,multiple=16)
        self.assertEqual(tuple(image.shape),(1,25,37,3))
        self.assertEqual(tuple(mask.shape),(1,25,37))
        self.assertTrue(torch.allclose(image[0,0,0],torch.tensor([7,91,221])/255.))
        self.assertEqual(float(mask[0,4,6]),1.)
        self.assertEqual(float(mask[0,0,0]),0.)
        self.assertTrue(torch.equal(old_image,expected[0]))
        self.assertTrue(torch.equal(old_mask,expected[1]))
        self.assertNotEqual(nodes.SDMLX_LoadImageScale.IS_CHANGED('clipspace/'+mask_path.name),
                            nodes.SDMLX_LoadImageScale.IS_CHANGED('clipspace/'+mask_path.name,original_size=True))

    def test_http_handler_status_and_payload(self):
        self.image('run/result.png','output')
        async def run():
            response=await browser.handle_browse(make_mocked_request('GET','/?type=output&subfolder=run'))
            self.assertEqual(response.status,200)
            self.assertEqual(response.headers['Cache-Control'],'no-store')
            self.assertEqual(json.loads(response.body)['images'][0]['value'],'run/result.png [output]')
            for query,exc in [('type=temp',web.HTTPBadRequest),('offset=no',web.HTTPBadRequest),
                              ('subfolder=missing',web.HTTPNotFound),('subfolder=../output',web.HTTPBadRequest)]:
                with self.assertRaises(exc): await browser.handle_browse(make_mocked_request('GET','/?'+query))
        asyncio.run(run())

    def test_trash_moves_only_the_listed_entry_and_refreshes_listing(self):
        p = self.image('nested/a.png'); target = self.image('real.png')
        (self.input/'nested'/'link.png').symlink_to(target)
        self.assertEqual(browser.browse_images(subfolder='nested')['total'], 2)
        moved = []
        def fake_trash(path):
            moved.append(Path(path)); Path(path).unlink()
        with patch.object(browser, '_move_to_trash', fake_trash):
            browser.trash_image('input', 'nested', 'a.png')
            browser.trash_image('input', 'nested', 'link.png')
        self.assertEqual(moved, [self.input.resolve()/'nested'/'a.png', self.input.resolve()/'nested'/'link.png'])
        self.assertFalse(p.exists()); self.assertTrue(target.exists())
        self.assertEqual(browser.browse_images(subfolder='nested')['total'], 0)

    def test_trash_rejects_escapes_non_images_and_missing_files(self):
        self.image('outside.png', 'output'); (self.input/'notes.txt').write_text('x')
        (self.input/'escape.png').symlink_to(self.output/'outside.png')
        with patch.object(browser, '_move_to_trash', side_effect=AssertionError('must not trash')):
            for args, exc in [(('temp', '', 'a.png'), ValueError), (('input', '../output', 'outside.png'), ValueError),
                              (('input', '', '../x.png'), ValueError), (('input', '', 'notes.txt'), ValueError),
                              (('input', '', 'escape.png'), ValueError), (('input', '', 'missing.png'), FileNotFoundError)]:
                with self.subTest(args=args), self.assertRaises(exc): browser.trash_image(*args)
        self.assertTrue((self.output/'outside.png').exists())

    def test_trash_without_system_trash_never_deletes(self):
        p = self.image('a.png')
        with patch.object(browser.sys, 'platform', 'linux'), patch.dict(sys.modules, {'send2trash': None}):
            with self.assertRaises(PermissionError): browser.trash_image('input', '', 'a.png')
        self.assertTrue(p.exists())

    def test_trash_http_handler_status(self):
        self.image('run/result.png', 'output')
        async def post(body):
            request = make_mocked_request('POST', '/')
            async def payload(): return body
            request.json = payload
            return await browser.handle_trash(request)
        async def run():
            with patch.object(browser, '_move_to_trash', lambda path: Path(path).unlink()):
                response = await post({'type': 'output', 'subfolder': 'run', 'filename': 'result.png'})
                self.assertEqual(response.status, 200)
                for body, exc in [({'type': 'output', 'subfolder': 'run', 'filename': 'result.png'}, web.HTTPNotFound),
                                  ({'type': 'temp', 'filename': 'a.png'}, web.HTTPBadRequest), ([], web.HTTPBadRequest)]:
                    with self.assertRaises(exc): await post(body)
            with patch.object(browser, '_move_to_trash', side_effect=OSError('busy')):
                self.image('b.png')
                with self.assertRaises(web.HTTPInternalServerError): await post({'type': 'input', 'filename': 'b.png'})
        asyncio.run(run())

    def test_route_registration_is_idempotent(self):
        instance=types.SimpleNamespace(routes=web.RouteTableDef())
        fake=types.ModuleType('server'); fake.PromptServer=types.SimpleNamespace(instance=instance)
        with patch.dict(sys.modules,{'server':fake}):
            browser.register_routes();browser.register_routes()
        self.assertEqual([(r.method,r.path) for r in instance.routes],
                         [('GET',browser.ROUTE),('GET',browser.THUMBNAIL_ROUTE),('POST',browser.TRASH_ROUTE)])

    def test_registration_never_bootstraps_server(self):
        with patch.dict(sys.modules, {'server': None}), patch('builtins.__import__', side_effect=AssertionError('unexpected import')):
            browser.register_routes()


if __name__ == '__main__': unittest.main(verbosity=2)
