"""Read-only image discovery for the existing SDMLX image loaders."""
import asyncio
import errno
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import logging
import os
import re
import sys
import threading
import time
from pathlib import Path, PurePosixPath


ROOT_TYPES = ("input", "output")
ROUTE = "/sdmlx/image-browser"
THUMBNAIL_ROUTE = ROUTE + "/thumbnail"
TRASH_ROUTE = ROUTE + "/trash"
THUMBNAIL_SIZE = 320
LIST_TTL = 2.0
LIST_MAX_ENTRIES = 16
LIST_MAX_ITEMS = 50000
THUMBNAIL_MAX_ENTRIES = 256
THUMBNAIL_MAX_BYTES = 32 * 1024 * 1024
_list_cache = OrderedDict()
_list_lock = threading.RLock()
_thumbnail_cache = OrderedDict()
_thumbnail_bytes = 0
_thumbnail_lock = threading.Lock()
_thumbnail_stripes = [threading.Lock() for _ in range(16)]
# Lazy threads, bounded separately so thumbnail requests cannot exhaust the
# event loop's default executor used by directory listings and other routes.
_thumbnail_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sdmlx-preview")


def _natural_sort_key(value):
    """Sort digit sequences by numeric value, with deterministic filename ties."""
    parts = re.split(r'([0-9]+)', value.casefold())
    natural = tuple((1, int(part), len(part)) if part.isascii() and part.isdigit()
                    else (0, part) for part in parts)
    return natural, value.casefold(), value


def _stat_stamp(stat):
    return (stat.st_dev, stat.st_ino, stat.st_mode, stat.st_size,
            stat.st_mtime_ns, stat.st_ctime_ns)


def _stamp(path):
    return _stat_stamp(path.lstat())


def clear_image_browser_caches():
    """Derived RAM state only; never remove files or touch model caches."""
    global _thumbnail_bytes
    with _list_lock:
        _list_cache.clear()
    with _thumbnail_lock:
        _thumbnail_cache.clear()
        _thumbnail_bytes = 0


def _root(kind):
    import folder_paths
    if kind not in ROOT_TYPES:
        raise ValueError("Choose input or output.")
    return Path(folder_paths.get_directory_by_type(kind)).resolve()


def _directory(root, subfolder):
    # Paths on the wire are relative POSIX paths, on every host.
    if not isinstance(subfolder, str) or "\\" in subfolder or "\x00" in subfolder:
        raise ValueError("Invalid folder.")
    parts = PurePosixPath(subfolder)
    if parts.is_absolute() or ".." in parts.parts or (parts.parts and ":" in parts.parts[0]):
        raise ValueError("Folder must be relative to the selected library.")
    path = root.joinpath(*parts.parts)
    # Do not introduce aliases or directory symlink loops into the index.
    cursor = root
    for part in parts.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError("Directory symlinks are not browsed.")
    if not path.resolve().is_relative_to(root):
        raise ValueError("Folder is outside the selected library.")
    if not path.is_dir():
        raise FileNotFoundError("Folder no longer exists.")
    return path


def _record(root, path, kind):
    relative = path.relative_to(root).as_posix()
    return {"filename": path.name,
            "subfolder": "" if path.parent == root else path.parent.relative_to(root).as_posix(),
            "type": kind,
            "value": relative + (" [output]" if kind == "output" else "")}


def _entries(root, directory, kind, recursive, warnings, stamps=None):
    import folder_paths
    pending = [directory]
    while pending:
        current = pending.pop()
        try:
            if stamps is not None:
                stamps[current] = _stamp(current)
            children = sorted(current.iterdir(), key=lambda p: _natural_sort_key(p.name))
        except OSError:
            warnings.append(f"Cannot read folder: {current.relative_to(root).as_posix()}")
            continue
        for path in children:
            try:
                if path.is_dir() and not path.is_symlink():
                    if recursive:
                        pending.append(path)
                    continue
                if not path.is_file() or not path.resolve().is_relative_to(root):
                    continue
                if stamps is not None and path.is_symlink():
                    # A file link/target can change without changing the root
                    # directory's stamp. Never infer its safety from old rows.
                    stamps[path] = _stamp(path)
                    stamps[path.resolve()] = _stamp(path.resolve())
                if folder_paths.filter_files_content_types([path.name], ["image"]):
                    yield _record(root, path, kind)
            except (OSError, RuntimeError):
                warnings.append(f"Cannot read entry: {path.relative_to(root).as_posix()}")


def _snapshot(root, directory, kind, recursive, refresh=False):
    key = (root, directory, kind, recursive)
    with _list_lock:
        if refresh:
            for old in list(_list_cache):
                if old[0] == root:
                    del _list_cache[old]
        cached = _list_cache.get(key)
        if cached and time.monotonic() - cached['created'] < LIST_TTL:
            try:
                fresh = all(_stamp(path) == stamp for path, stamp in cached['stamps'].items())
            except OSError:
                fresh = False
            if fresh:
                _list_cache.move_to_end(key)
                return cached
        _list_cache.pop(key, None)
        stamps = {directory: _stamp(directory)}
        try:
            directories = sorted((child.relative_to(root).as_posix() for child in directory.iterdir()
                                  if child.is_dir() and not child.is_symlink()), key=_natural_sort_key)
        except OSError:
            raise PermissionError("This folder cannot be read.") from None
        warnings = []
        rows = list(_entries(root, directory, kind, recursive, warnings, stamps))
        rows.sort(key=lambda row: _natural_sort_key(row['value']))
        result = dict(created=time.monotonic(), rows=rows, directories=directories,
                      warnings=warnings, stamps=stamps)
        items = lambda entry: len(entry['rows']) + len(entry['directories']) + len(entry['stamps'])
        if items(result) <= LIST_MAX_ITEMS:
            _list_cache[key] = result
            while (len(_list_cache) > LIST_MAX_ENTRIES or
                   sum(items(entry) for entry in _list_cache.values()) > LIST_MAX_ITEMS):
                _list_cache.popitem(last=False)
        return result


def image_choices():
    """Keep root input priority; order names naturally and append output values."""
    values = []
    for kind in ROOT_TYPES:
        root = _root(kind)
        try:
            snapshot = _snapshot(root, root, kind, True)
        except OSError as exc:
            # INPUT_TYPES historically tolerates an absent/unreadable library;
            # browsing an explicitly missing folder still returns HTTP404.
            logging.warning('SDMLX image library (%s): %s', kind, exc)
            continue
        values.extend(sorted(
            (row["value"] for row in snapshot['rows']),
            key=lambda value: ("/" in value, _natural_sort_key(value))))
        for warning in snapshot['warnings']:
            logging.warning("SDMLX image library (%s): %s", kind, warning)
    return values


def browse_images(kind="input", subfolder="", query="", offset=0, limit=48, refresh=False):
    if offset < 0 or not 1 <= limit <= 100:
        raise ValueError("Invalid page size or offset.")
    if len(query) > 256:
        raise ValueError("Search is too long.")
    root = _root(kind)
    directory = _directory(root, subfolder)
    needle = query.strip().casefold()
    snapshot = _snapshot(root, directory, kind, bool(needle), refresh)
    rows = [row for row in snapshot['rows']
            if not needle or needle in row["value"].casefold()]
    return {"type": kind, "subfolder": directory.relative_to(root).as_posix()
            if directory != root else "", "directories": list(snapshot['directories']),
            "images": [dict(row) for row in rows[offset:offset + limit]], "total": len(rows),
            "offset": offset, "limit": limit, "warnings": list(snapshot['warnings'])}


def _image_file(kind, subfolder, filename):
    if (not isinstance(filename, str) or filename in ('', '.', '..') or
            any(c in filename for c in ('/', '\\', '\x00')) or Path(filename).name != filename):
        raise ValueError("Invalid image name.")
    root = _root(kind)
    candidate = _directory(root, subfolder) / filename
    try:
        path = candidate.resolve(strict=True)
    except RuntimeError as exc:
        raise ValueError('Image symlink loop.') from exc
    except OSError as exc:
        # Python 3.13 reports symlink loops as ELOOP, whereas 3.12 used
        # RuntimeError. Preserve the same rejected-path contract on both.
        if exc.errno == errno.ELOOP:
            raise ValueError('Image symlink loop.') from exc
        raise
    if not path.is_relative_to(root):
        raise ValueError("Image is outside the selected library.")
    if not path.is_file():
        raise FileNotFoundError("Image no longer exists.")
    import folder_paths
    if not folder_paths.filter_files_content_types([filename], ['image']):
        raise ValueError("Not an image file.")
    return candidate, path, (str(root), str(path), _stamp(path), THUMBNAIL_SIZE, 'webp60-exif-v1')


def thumbnail(kind, subfolder, filename):
    """Read the original; cache only encoded, bounded-size derivative bytes."""
    global _thumbnail_bytes
    from PIL import Image, ImageOps
    candidate, path, key = _image_file(kind, subfolder, filename)
    etag = '"' + hashlib.sha256(repr(key).encode()).hexdigest() + '"'
    with _thumbnail_stripes[int(etag[1:5], 16) % len(_thumbnail_stripes)]:
        with _thumbnail_lock:
            if key in _thumbnail_cache:
                _thumbnail_cache.move_to_end(key)
                return _thumbnail_cache[key], etag
        with path.open('rb') as file:
            # Detect replacements between validation and open, including a
            # parent path swapped to a symlink. Do not publish raced pixels.
            if _stat_stamp(os.fstat(file.fileno())) != key[2]:
                raise FileNotFoundError("Image changed; refresh the folder.")
            with Image.open(file) as original:
                original.draft('RGB', (THUMBNAIL_SIZE, THUMBNAIL_SIZE))
                image = ImageOps.exif_transpose(original)
                image.thumbnail((THUMBNAIL_SIZE, THUMBNAIL_SIZE), Image.Resampling.LANCZOS)
                alpha = 'A' in image.getbands() or 'transparency' in image.info
                image = image.convert('RGBA' if alpha else 'RGB')
                image.info.clear()  # Preview does not need embedded prompts/EXIF.
                buffer = BytesIO()
                image.save(buffer, format='WEBP', quality=60, method=2)
                data = buffer.getvalue()
            if _stat_stamp(os.fstat(file.fileno())) != key[2]:
                raise FileNotFoundError("Image changed; refresh the folder.")
        if _image_file(kind, subfolder, filename)[2] != key:
            raise FileNotFoundError("Image changed; refresh the folder.")
        with _thumbnail_lock:
            if len(data) <= THUMBNAIL_MAX_BYTES:
                _thumbnail_cache[key] = data
                _thumbnail_bytes += len(data)
                while (len(_thumbnail_cache) > THUMBNAIL_MAX_ENTRIES or
                       _thumbnail_bytes > THUMBNAIL_MAX_BYTES):
                    _, evicted = _thumbnail_cache.popitem(last=False)
                    _thumbnail_bytes -= len(evicted)
        return data, etag


def _mac_trash(path):
    """NSFileManager trashItemAtURL: Finder's Trash, so "Put Back" works."""
    import ctypes
    import ctypes.util
    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    ctypes.cdll.LoadLibrary(ctypes.util.find_library("Foundation"))
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.objc_autoreleasePoolPush.restype = ctypes.c_void_p
    objc.objc_autoreleasePoolPop.argtypes = [ctypes.c_void_p]
    # arm64 objc_msgSend must be called through an exact prototype per call.
    send = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value

    def message(restype, receiver, selector, *args):
        types = [ctypes.c_void_p] * len(args)
        function = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *types)(send)
        return function(receiver, objc.sel_registerName(selector), *args)

    pool = objc.objc_autoreleasePoolPush()
    try:
        encoded = ctypes.create_string_buffer(os.fsencode(str(path)))
        string = message(ctypes.c_void_p, objc.objc_getClass(b"NSString"),
                         b"stringWithUTF8String:", ctypes.addressof(encoded))
        url = message(ctypes.c_void_p, objc.objc_getClass(b"NSURL"), b"fileURLWithPath:", string)
        manager = message(ctypes.c_void_p, objc.objc_getClass(b"NSFileManager"), b"defaultManager")
        if not (string and url and manager):
            raise OSError("macOS Trash is unavailable.")
        if not message(ctypes.c_bool, manager, b"trashItemAtURL:resultingItemURL:error:", url, None, None):
            raise OSError("macOS could not move the image to the Trash.")
    finally:
        objc.objc_autoreleasePoolPop(pool)


def _move_to_trash(path):
    """Never unlinks: the image goes to the system Trash or stays untouched."""
    if sys.platform == "darwin":
        return _mac_trash(path)
    try:
        from send2trash import send2trash
    except ImportError:
        raise PermissionError("Moving images to the Trash is only available on macOS.") from None
    send2trash(str(path))


def trash_image(kind, subfolder, filename):
    candidate, _path, key = _image_file(kind, subfolder, filename)
    # The listed entry itself goes to the Trash; for a file symlink that is
    # the link, never the file it points to.
    _move_to_trash(candidate)
    root = Path(key[0])
    with _list_lock:
        for old in list(_list_cache):
            if old[0] == root:
                del _list_cache[old]


async def handle_browse(request):
    from aiohttp import web
    try:
        data = await asyncio.to_thread(
            browse_images, request.query.get("type", "input"),
            request.query.get("subfolder", ""), request.query.get("q", ""),
            int(request.query.get("offset", "0")), int(request.query.get("limit", "48")),
            request.query.get('refresh') == '1')
        return web.json_response(data, headers={"Cache-Control": "no-store"})
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc)) from exc
    except FileNotFoundError as exc:
        raise web.HTTPNotFound(text=str(exc)) from exc
    except PermissionError as exc:
        raise web.HTTPForbidden(text=str(exc)) from exc


async def handle_thumbnail(request):
    from aiohttp import web
    from PIL import Image, UnidentifiedImageError
    try:
        data, etag = await asyncio.get_running_loop().run_in_executor(
            _thumbnail_executor, thumbnail, request.query.get('type', 'input'),
            request.query.get('subfolder', ''), request.query.get('filename', ''))
        headers = {'ETag': etag, 'Cache-Control': 'no-cache', 'X-Content-Type-Options': 'nosniff'}
        if request.headers.get('If-None-Match') == etag:
            return web.Response(status=304, headers=headers)
        return web.Response(body=data, content_type='image/webp', headers=headers)
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc)) from exc
    except FileNotFoundError as exc:
        raise web.HTTPNotFound(text=str(exc)) from exc
    except PermissionError as exc:
        raise web.HTTPForbidden(text=str(exc)) from exc
    except Image.DecompressionBombError as exc:
        raise web.HTTPRequestEntityTooLarge(max_size=Image.MAX_IMAGE_PIXELS, actual_size=0) from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise web.HTTPUnsupportedMediaType(text='Preview unavailable for this image.') from exc


async def handle_trash(request):
    from aiohttp import web
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("Invalid request.")
        await asyncio.to_thread(trash_image, body.get("type", "input"),
                                body.get("subfolder", ""), body.get("filename", ""))
        return web.json_response({"trashed": True}, headers={"Cache-Control": "no-store"})
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc)) from exc
    except FileNotFoundError as exc:
        raise web.HTTPNotFound(text=str(exc)) from exc
    except PermissionError as exc:
        raise web.HTTPForbidden(text=str(exc)) from exc
    except OSError as exc:
        raise web.HTTPInternalServerError(text=str(exc) or "Could not move the image to the Trash.") from exc


def register_routes():
    # Registry/static imports may have no Comfy server. Runtime uses its
    # existing server instance and middleware, never another listening socket.
    # main.py creates PromptServer before loading custom nodes. Do not import
    # server here: standalone Suite imports must not bootstrap Comfy (whose
    # absolute `nodes` import can otherwise resolve to this package's nodes.py).
    prompt_server = getattr(sys.modules.get("server"), "PromptServer", None)
    server = getattr(prompt_server, "instance", None)
    if server is None or getattr(server, "_sdmlx_image_browser_registered", False):
        return
    server.routes.get(ROUTE)(handle_browse)
    server.routes.get(THUMBNAIL_ROUTE)(handle_thumbnail)
    server.routes.post(TRASH_ROUTE)(handle_trash)
    server._sdmlx_image_browser_registered = True
