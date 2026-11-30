"""Load Prompt text and image libraries in the configured Comfy directories."""
import asyncio
import codecs
from contextlib import contextmanager
import os
from pathlib import Path
import stat
import sys
import tempfile

from PIL import Image

from .image_browser import _move_to_trash, _natural_sort_key
from .prompt_image import image_prompts, matches_embedded_output

IMAGE_EXTENSIONS = (".png", ".webp", ".jpg", ".jpeg")
PROMPT_EXTENSIONS = (*IMAGE_EXTENSIONS, ".txt")
PAGE_SIZE = 48
PREVIEW_BYTES = 1536


def _parts(path):
    parts = path.split("/") if path else []
    if any(not p or p.startswith(".") or "\\" in p or "\0" in p for p in parts):
        raise ValueError("Invalid prompt path.")
    return parts


@contextmanager
def _directory(root, parts):
    # Resolve each component relative to the open parent, including the library root.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for part in parts:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _regular_file(directory, name):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Choose a regular text file.")
        yield stream


def _read(directory, name, preview=False):
    with _regular_file(directory, name) as stream:
        if preview:
            data = stream.read(PREVIEW_BYTES + 1)
            text = codecs.getincrementaldecoder("utf-8-sig")().decode(
                data[:PREVIEW_BYTES], final=len(data) <= PREVIEW_BYTES)
            return "\n".join(text.splitlines()[:4])
        return stream.read().decode("utf-8-sig")


def _library(directory, library):
    # Comfy's configured root may itself be a symlink to a shared volume.
    # Keep the no-follow checks on every path chosen inside that trusted root.
    root = os.path.realpath(directory)
    if library == "prompts":
        return os.path.join(root, "prompts"), PROMPT_EXTENSIONS
    if library in ("input", "output"):
        return root, PROMPT_EXTENSIONS
    raise ValueError("Unknown prompt library.")


def _entries(fd, extensions):
    entries = []
    with os.scandir(fd) as children:
        for entry in children:
            name = entry.name
            if name.startswith(".") or "\\" in name:
                continue
            if entry.is_dir(follow_symlinks=False):
                entries.append((True, name))
            elif name.lower().endswith(extensions) and entry.is_file(follow_symlinks=False):
                entries.append((False, name))
    entries.sort(key=lambda item: (not item[0], _natural_sort_key(item[1])))
    return entries


def browse(directory, folder="", offset=0, *, library="prompts"):
    root, extensions = _library(directory, library)
    parts = _parts(folder)
    if offset < 0:
        raise ValueError("Invalid page.")
    # The library is optional. An empty listing can still open a local file.
    if not parts and not os.path.lexists(root):
        return {"items": [], "next": None}
    with _directory(root, parts) as fd:
        entries = _entries(fd, extensions)
        items = []
        for is_dir, name in entries[offset:offset + PAGE_SIZE]:
            item = {"name": name, "directory": is_dir}
            if not is_dir and name.lower().endswith(IMAGE_EXTENSIONS):
                item["image"] = True
            elif not is_dir:
                try:
                    item["preview"] = _read(fd, name, preview=True)
                except (OSError, ValueError):
                    item["error"] = "Cannot read this UTF-8 text file."
            items.append(item)
        end = offset + len(items)
        return {"items": items, "next": end if end < len(entries) else None}


def gallery(directory, library, folder, query, offset, limit):
    """List directory chips separately from the paginated, searchable file grid."""
    root, extensions = _library(directory, library)
    parts = _parts(folder)
    if offset < 0 or not 1 <= limit <= 100 or len(query) > 256:
        raise ValueError("Invalid gallery query.")
    needle = query.strip().casefold()
    directories, matches, warnings = [], [], []
    pending = [parts] if parts or os.path.lexists(root) else []
    while pending:
        current = pending.pop()
        try:
            with _directory(root, current) as fd:
                entries = _entries(fd, extensions)
        except OSError:
            if current == parts:
                raise
            warnings.append("/".join(current))
            continue
        for is_dir, name in entries:
            relative = "/".join([*current, name])
            if is_dir:
                if current == parts:
                    directories.append(relative)
                if needle:
                    pending.append([*current, name])
            elif needle in relative.casefold():
                matches.append(relative)
    matches.sort(key=_natural_sort_key)
    files = []
    for relative in matches[offset:offset + limit]:
        parent, _, name = relative.rpartition("/")
        subfolder = "/".join(filter(None, ["prompts", parent])) if library == "prompts" else parent
        item = {"filename": name, "path": relative, "subfolder": subfolder,
                "type": "output" if library == "output" else "input"}
        if name.lower().endswith(".txt"):
            try:
                with _directory(root, _parts(parent)) as fd:
                    item["preview"] = _read(fd, name, preview=True)
            except (OSError, ValueError):
                item["error"] = "Cannot read this UTF-8 text file."
        files.append(item)
    return {"directories": directories, "images": files, "total": len(matches), "warnings": warnings}


def trash_text(directory, relative, *, library="prompts"):
    root, _ = _library(directory, library)
    parts = _parts(relative)
    if not parts or not parts[-1].lower().endswith(".txt"):
        raise ValueError("Choose a text file in the prompt library.")
    path = Path(root).joinpath(*parts)
    with _directory(root, parts[:-1]) as fd, _regular_file(fd, parts[-1]) as stream:
        if not os.path.samestat(os.fstat(stream.fileno()), path.lstat()):
            raise ValueError("File changed. Refresh the folder.")
        _move_to_trash(path)


def _job_text_files(paths, stamp, original_matches):
    """Find text outputs from the exact Comfy job that registered this image."""
    try:
        from app.database import db
        from app.assets.database import models
        from sqlalchemy import select
        from sqlalchemy.exc import SQLAlchemyError
    except ImportError:
        return []
    if not db.can_create_session():
        return []
    if hasattr(models, "AssetContent"):
        content, asset = models.AssetContent, models.Asset
        records = select().select_from(asset).join(content, asset.content_id == content.id)
        path, modified, missing = content.path, content.mtime_ns, content.is_missing
        size, job = content.size_bytes, asset.job_id
    else:
        content, asset = models.Asset, models.AssetReference
        records = select().select_from(asset).join(content, asset.asset_id == content.id).where(
            asset.deleted_at.is_(None))
        path, modified, missing = asset.file_path, asset.mtime_ns, asset.is_missing
        size, job = content.size_bytes, asset.job_id
    live = records.where(missing.is_(False))
    same_version = records.where(modified == stamp.st_mtime_ns, size == stamp.st_size, job.is_not(None))
    try:
        with db.create_session() as session:
            jobs = session.scalars(same_version.add_columns(job).where(
                missing.is_(False), path.in_(paths)).distinct().limit(2)).all()
            if not jobs:
                previous = session.execute(same_version.add_columns(path, job).where(
                    missing.is_(True)).distinct().limit(2)).all()
                if len(previous) == 1 and original_matches(previous[0][0]):
                    jobs = [previous[0][1]]
            if len(jobs) != 1:
                return []
            return session.execute(live.add_columns(path, modified, size).where(
                job == jobs[0], path.ilike("%.txt")).distinct().order_by(path)).all()
    except SQLAlchemyError:
        # The optional asset index may be unavailable while embedded PNG metadata still works.
        return []


def _saved_text_choices(directory, root, image_parts, image):
    roots = (Path(directory).absolute(), Path(root))
    paths = [str(base.joinpath(*image_parts)) for base in roots]
    image_path = "/".join(image_parts)
    def original_matches(filename):
        nonlocal image_path
        previous = Path(filename)
        for base in roots:
            if previous.parent != base.joinpath(*image_parts[:-1]):
                continue
            relative = previous.relative_to(base).as_posix()
            if not os.path.lexists(previous) and matches_embedded_output(image, relative):
                image_path = relative
                return True
        return False

    choices = []
    for filename, modified, size in _job_text_files(paths, os.fstat(image.fileno()), original_matches):
        path = Path(filename)
        base = next((base for base in roots if path.is_relative_to(base)), None)
        if base is None:
            continue
        relative = path.relative_to(base).as_posix()
        try:
            parts = _parts(relative)
            with _directory(root, parts[:-1]) as fd, _regular_file(fd, parts[-1]) as stream:
                before = os.fstat(stream.fileno())
                if (before.st_mtime_ns, before.st_size) != (modified, size):
                    continue
                text = stream.read().decode("utf-8-sig")
                after = os.fstat(stream.fileno())
                if (after.st_mtime_ns, after.st_size) != (modified, size):
                    continue
        except (OSError, ValueError):
            continue
        if text.strip():
            choices.append({"label": f"Saved with this image · {relative}", "path": relative, "text": text})
    return choices, image_path


def load(directory, path, *, library="prompts"):
    root, extensions = _library(directory, library)
    parts = _parts(path)
    if not parts or not parts[-1].lower().endswith(extensions):
        raise ValueError("Choose a supported file.")
    with _directory(root, parts[:-1]) as fd:
        if parts[-1].lower().endswith(IMAGE_EXTENSIONS):
            with _regular_file(fd, parts[-1]) as stream:
                if library == "output":
                    saved, image_path = _saved_text_choices(directory, root, parts, stream)
                    return image_prompts(stream, saved, image_path)
                return image_prompts(stream)
        return {"text": _read(fd, parts[-1])}


async def handle_prompts(request):
    from aiohttp import web
    import folder_paths

    query = request.rel_url.query
    try:
        library = query.get("library", "prompts")
        if library not in ("input", "output", "prompts"):
            raise ValueError("Invalid library.")
        root = folder_paths.get_output_directory() if library == "output" else folder_paths.get_input_directory()
        if "file" in query:
            data = await asyncio.to_thread(load, root, query["file"], library=library)
        elif query.get("view") == "gallery":
            data = await asyncio.to_thread(gallery, root, library, query.get("folder", ""),
                                           query.get("q", ""), int(query.get("offset", 0)),
                                           int(query.get("limit", PAGE_SIZE)))
        else:
            data = await asyncio.to_thread(browse, root, query.get("folder", ""), int(query.get("offset", "0")), library=library)
        return web.json_response(data, headers={"Cache-Control": "no-store"})
    except FileNotFoundError:
        return web.json_response({"error": "Prompt file or folder no longer exists."}, status=404)
    except (OSError, ValueError, Image.DecompressionBombError):
        return web.json_response({"error": "Cannot read this file or folder."}, status=400)


async def handle_local_image(request):
    from aiohttp import web
    try:
        with tempfile.SpooledTemporaryFile(max_size=1024*1024) as stream:
            async for chunk in request.content.iter_chunked(256*1024):
                if stream.tell() + len(chunk) > request.client_max_size:
                    raise web.HTTPRequestEntityTooLarge(max_size=request.client_max_size,
                                                       actual_size=stream.tell() + len(chunk))
                stream.write(chunk)
            stream.seek(0)
            return web.json_response(await asyncio.to_thread(image_prompts, stream))
    except (OSError, ValueError, Image.DecompressionBombError):
        return web.json_response({"error":"Cannot read this workflow image."}, status=400)


async def handle_trash_text(request):
    from aiohttp import web
    import folder_paths

    try:
        body = await request.json()
        if not isinstance(body, dict) or not isinstance(body.get("path"), str):
            raise ValueError("Invalid prompt path.")
        library = body.get("library")
        if library not in ("prompts", "input", "output"):
            raise ValueError("Refresh the browser and choose the text file again.")
        root = folder_paths.get_output_directory() if library == "output" else folder_paths.get_input_directory()
        await asyncio.to_thread(trash_text, root, body["path"], library=library)
        return web.json_response({"trashed": True})
    except FileNotFoundError as exc:
        raise web.HTTPNotFound(text="File no longer exists.") from exc
    except (OSError, ValueError) as exc:
        raise web.HTTPBadRequest(text=str(exc)) from exc


def register_routes():
    server = getattr(getattr(sys.modules.get("server"), "PromptServer", None), "instance", None)
    if server is not None and not getattr(server, "_sdmlx_prompt_browser_registered", False):
        server.routes.get("/sdmlx/prompt-browser")(handle_prompts)
        server.routes.post("/sdmlx/prompt-browser/image")(handle_local_image)
        server.routes.post("/sdmlx/prompt-browser/trash")(handle_trash_text)
        server._sdmlx_prompt_browser_registered = True
