"""Synthetic CPU/file/HTTP cache gates; no real libraries, models or Comfy server."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import os
import threading
import unittest
from unittest.mock import patch

from PIL import Image
from aiohttp import web
from aiohttp.test_utils import make_mocked_request, TestClient, TestServer

from . import test_image_browser as fixtures

browser, nodes = fixtures.browser, fixtures.nodes


class ImageBrowserCacheTests(unittest.TestCase):
    setUp = fixtures.ImageBrowserTests.setUp
    tearDown = fixtures.ImageBrowserTests.tearDown
    image = fixtures.ImageBrowserTests.image

    def test_missing_library_does_not_break_original_loader_schema(self):
        import folder_paths
        self.image('a.png')
        folder_paths.set_output_directory(str(self.root/'missing'))
        self.assertEqual(browser.image_choices(), ['a.png'])

    def test_pages_and_queries_reuse_snapshots_without_opening_images(self):
        for i in range(7):
            self.image(f'{i}.png')
        self.image('nested/7.png')
        with patch.object(browser, '_entries', wraps=browser._entries) as scan, \
             patch.object(Image, 'open', side_effect=AssertionError('listing must not decode')):
            self.assertEqual(browser.browse_images(limit=3)['total'], 7)
            browser.browse_images(offset=3, limit=3)
            self.assertEqual(scan.call_count, 1)
            browser.browse_images(query='png')
            browser.browse_images(query='7')
            nodes.SDMLX_LoadImageScale.INPUT_TYPES()
            nodes.SDMLX_LoadImageAdvanced.INPUT_TYPES()
            # Direct input, recursive input, recursive output; queries and both
            # loader schemas share the already scanned recursive snapshots.
            self.assertEqual(scan.call_count, 3)

    def test_nested_changes_rename_remove_and_refresh_invalidate(self):
        path = self.image('one/two/a.png')
        self.assertEqual(browser.browse_images(query='png')['total'], 1)
        self.image('one/two/b.png')
        self.assertEqual(browser.browse_images(query='png')['total'], 2)
        path.rename(path.with_name('renamed.png'))
        self.assertEqual(browser.browse_images(query='renamed')['total'], 1)
        path.with_name('renamed.png').unlink()
        self.assertEqual(browser.browse_images(query='png')['total'], 1)
        with patch.object(browser, '_entries', wraps=browser._entries) as scan:
            browser.browse_images(query='png')
            self.assertEqual(scan.call_count, 0)
            browser.browse_images(query='png', refresh=True)
            self.assertEqual(scan.call_count, 1)
            browser.browse_images(query='png')
            self.assertEqual(scan.call_count, 1)

    def test_ttl_bounds_staleness_and_results_cannot_poison_cache(self):
        self.image('a.png')
        with patch.object(browser.time, 'monotonic', return_value=0.), \
             patch.object(browser, '_entries', wraps=browser._entries) as scan:
            result = browser.browse_images()
            result['images'][0]['filename'] = 'poison'
            result['directories'].append('poison')
            result['warnings'].append('poison')
            self.assertEqual(browser.browse_images()['images'][0]['filename'], 'a.png')
            self.assertEqual(browser.browse_images()['directories'], [])
            self.assertEqual(browser.browse_images()['warnings'], [])
            self.assertEqual(scan.call_count, 1)
            with patch.object(browser.time, 'monotonic', return_value=browser.LIST_TTL + .1):
                browser.browse_images()
                self.assertEqual(scan.call_count, 2)

    def test_list_budget_and_root_identity_are_bounded(self):
        for i in range(4):
            self.image(f'd{i}/a.png')
        with patch.object(browser, 'LIST_MAX_ENTRIES', 2):
            for i in range(4):
                browser.browse_images(subfolder=f'd{i}')
            self.assertEqual(len(browser._list_cache), 2)
        with patch.object(browser, 'LIST_MAX_ITEMS', 1):
            browser.clear_image_browser_caches()
            browser.browse_images(query='png')
            self.assertFalse(browser._list_cache)
        old = browser.browse_images(query='png')
        import folder_paths
        folder_paths.set_input_directory(str(self.output))
        self.assertEqual(browser.browse_images(query='png')['total'], 0)
        self.assertEqual(old['total'], 4)

    def test_cached_symlink_target_changes_do_not_escape(self):
        inside = self.image('inside.png')
        outside = self.image('outside.png', 'output')
        link = self.input/'link.png'; link.symlink_to(inside)
        self.assertEqual(browser.browse_images(query='link')['total'], 1)
        browser.thumbnail('input', '', 'link.png')
        link.unlink(); link.symlink_to(outside)
        self.assertEqual(browser.browse_images(query='link')['total'], 0)
        with self.assertRaises(ValueError):
            browser.thumbnail('input', '', 'link.png')
        loop = self.input/'loop.png'; loop.symlink_to(loop)
        with self.assertRaises(ValueError):
            browser.thumbnail('input', '', 'loop.png')

    def test_small_real_thumbnail_alpha_exif_and_original_bytes(self):
        path = self.input/'large.png'
        Image.new('RGBA', (1600, 800), (20, 40, 60, 128)).save(path)
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        stamp = path.stat()
        data, _ = browser.thumbnail('input', '', path.name)
        with Image.open(BytesIO(data)) as preview:
            self.assertEqual(preview.size, (320, 160))
            self.assertEqual(preview.getchannel('A').getextrema(), (128, 128))
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)
        self.assertEqual(path.stat().st_mtime_ns, stamp.st_mtime_ns)
        small = self.image('small.png')
        with Image.open(BytesIO(browser.thumbnail('input', '', small.name)[0])) as preview:
            self.assertEqual(preview.size, (8, 4))
        exif = Image.Exif(); exif[274] = 6
        oriented = self.input/'orientation.png'
        Image.new('RGB', (80, 40)).save(oriented, exif=exif)
        with Image.open(BytesIO(browser.thumbnail('input', '', oriented.name)[0])) as preview:
            self.assertEqual(preview.size, (40, 80))
            self.assertNotIn('exif', preview.info)

    def test_thumbnail_reuse_replacement_and_bounds(self):
        path = self.image('a.png')
        with patch.object(Image, 'open', wraps=Image.open) as opened:
            first, etag = browser.thumbnail('input', '', path.name)
            self.assertEqual(browser.thumbnail('input', '', path.name), (first, etag))
            self.assertEqual(opened.call_count, 1)
        old = path.stat()
        Image.new('RGBA', (8, 4), (200, 0, 0, 255)).save(path)
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
        second, new_etag = browser.thumbnail('input', '', path.name)
        self.assertNotEqual(new_etag, etag)
        self.assertNotEqual(first, second)
        with patch.object(browser, 'THUMBNAIL_MAX_ENTRIES', 2):
            for i in range(4):
                self.image(f'{i}.png')
                browser.thumbnail('input', '', f'{i}.png')
            self.assertEqual(len(browser._thumbnail_cache), 2)
        with patch.object(browser, 'THUMBNAIL_MAX_BYTES', 1):
            browser.clear_image_browser_caches()
            browser.thumbnail('input', '', path.name)
            self.assertEqual(browser._thumbnail_bytes, 0)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            browser.thumbnail('input', '', path.name)

    def test_concurrent_same_thumbnail_is_encoded_once(self):
        self.image('a.png')
        with patch.object(Image, 'open', wraps=Image.open) as opened, ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: browser.thumbnail('input', '', 'a.png'), range(4)))
            self.assertTrue(all(result == results[0] for result in results))
            self.assertEqual(opened.call_count, 1)

    def test_changed_original_during_encode_is_not_published_or_cached(self):
        path = self.image('a.png')
        save = Image.Image.save
        def replace_source(image, target, *args, **kwargs):
            result = save(image, target, *args, **kwargs)
            if kwargs.get('format') == 'WEBP':
                save(Image.new('RGBA', (16, 8), (200, 0, 0, 255)), path)
            return result
        with patch.object(Image.Image, 'save', replace_source):
            with self.assertRaises(FileNotFoundError):
                browser.thumbnail('input', '', path.name)
        self.assertFalse(browser._thumbnail_cache)
        self.assertEqual(browser._thumbnail_bytes, 0)
        with Image.open(BytesIO(browser.thumbnail('input', '', path.name)[0])) as preview:
            self.assertEqual(preview.size, (16, 8))

    def test_loopback_http_workers_bounded_and_listing_not_blocked(self):
        for i in range(4):
            self.image(f'{i}.png')
        async def run():
            app = web.Application()
            app.router.add_get(browser.ROUTE, browser.handle_browse)
            app.router.add_get(browser.THUMBNAIL_ROUTE, browser.handle_thumbnail)
            loop = asyncio.get_running_loop()
            ready = asyncio.Event()
            release = threading.Event()
            lock = threading.Lock()
            active = 0
            maximum = 0
            original = browser.thumbnail
            def blocked(*args):
                nonlocal active, maximum
                with lock:
                    active += 1
                    maximum = max(maximum, active)
                    if active == 2:
                        loop.call_soon_threadsafe(ready.set)
                try:
                    if not release.wait(5):
                        raise AssertionError('fixture worker release timed out')
                    return original(*args)
                finally:
                    with lock:
                        active -= 1
            async with TestClient(TestServer(app)) as client:
                with patch.object(browser, 'thumbnail', side_effect=blocked):
                    tasks = [asyncio.create_task(client.get(browser.THUMBNAIL_ROUTE,
                        params={'filename': f'{i}.png'})) for i in range(4)]
                    try:
                        await asyncio.wait_for(ready.wait(), 3)
                        # Both preview workers are blocked: a listing still
                        # completes through the independent default executor.
                        response = await asyncio.wait_for(client.get(browser.ROUTE), 3)
                        self.assertEqual(response.status, 200)
                        self.assertEqual((await response.json())['total'], 4)
                        self.assertEqual(maximum, 2)
                    finally:
                        release.set()
                        responses = await asyncio.wait_for(asyncio.gather(*tasks), 5)
                    for response in responses:
                        self.assertEqual(response.status, 200)
                        self.assertEqual(response.content_type, 'image/webp')
                        self.assertTrue(await response.read())
                    self.assertEqual(maximum, 2)
        asyncio.run(run())

    def test_thumbnail_http_etag_errors_and_background_worker(self):
        self.image('a.png')
        (self.input/'bad.png').write_bytes(b'not an image')
        async def run():
            loop_thread = threading.get_ident()
            original = browser.thumbnail
            def observed(*args):
                self.assertNotEqual(threading.get_ident(), loop_thread)
                return original(*args)
            with patch.object(browser, 'thumbnail', side_effect=observed):
                response = await browser.handle_thumbnail(make_mocked_request('GET', '/?filename=a.png'))
            self.assertEqual(response.status, 200)
            self.assertEqual(response.content_type, 'image/webp')
            self.assertEqual(response.headers['Cache-Control'], 'no-cache')
            cached = await browser.handle_thumbnail(make_mocked_request('GET', '/?filename=a.png',
                headers={'If-None-Match': response.headers['ETag']}))
            self.assertEqual(cached.status, 304)
            Image.new('RGB', (16, 8), (220, 0, 0)).save(self.input/'a.png')
            changed = await browser.handle_thumbnail(make_mocked_request('GET', '/?filename=a.png',
                headers={'If-None-Match': response.headers['ETag']}))
            self.assertEqual(changed.status, 200)
            self.assertNotEqual(changed.headers['ETag'], response.headers['ETag'])
            for query, error in [('filename=../a.png', web.HTTPBadRequest),
                                 ('filename=missing.png', web.HTTPNotFound),
                                 ('filename=bad.png', web.HTTPUnsupportedMediaType),
                                 ('type=temp&filename=a.png', web.HTTPBadRequest)]:
                with self.assertRaises(error):
                    await browser.handle_thumbnail(make_mocked_request('GET', '/?'+query))
            for failure, error in [(PermissionError('denied'), web.HTTPForbidden),
                                   (Image.DecompressionBombError('too big'), web.HTTPRequestEntityTooLarge)]:
                with patch.object(browser, 'thumbnail', side_effect=failure), self.assertRaises(error):
                    await browser.handle_thumbnail(make_mocked_request('GET', '/?filename=a.png'))
            with patch.object(browser, '_entries', wraps=browser._entries) as scan:
                for query in ('', '', 'refresh=1'):
                    await browser.handle_browse(make_mocked_request('GET', '/?'+query))
                self.assertEqual(scan.call_count, 2)
        asyncio.run(run())


if __name__ == '__main__':
    unittest.main()
