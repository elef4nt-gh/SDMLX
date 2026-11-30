"""Pinned, resumable Qwen21 companion installation; never download a DiT."""
from pathlib import Path
from contextlib import contextmanager
import json
import os
import shutil
import tempfile
import threading

from .qwen21_native.contract import REPO, REVISION, validate_source, validate_encoder_source, read_header
from .qwen21_native.checkpoints import inspect_checkpoint
from .package_files import clone_or_copy, require_space

FAMILY = "qwen21"
LEGACY_FORMAT = "sdmlx-qwen21-package-v1"
FORMAT = "sdmlx-qwen21-package-v2"
SHARED_FORMAT = "sdmlx-qwen21-package-v3"
FORMATS = (LEGACY_FORMAT, FORMAT, SHARED_FORMAT)
CLIP_NAME = "Qwen Image 2.1 / Qwen3-VL 8B (local)"
DOWNLOAD_CLIP_NAME = "Qwen Image 2.1 / Qwen3-VL 8B (download)"
LEGACY_CLIP_NAME = "Qwen Image 2.1 / Qwen3-VL 8B (auto-download)"
ENCODER_DIR = f"Qwen-Image-2.1-Qwen3-VL-8B-{REVISION[:12]}"
_LOCK = threading.RLock()


def roots(category):
    import folder_paths
    if category == "SDMLX":
        from .sdmlx_asset_registry import sdmlx_model_roots
        return sdmlx_model_roots()
    return [Path(p) for p in folder_paths.get_folder_paths(category)]


def looks_like_checkpoint(path):
    """Narrow structural dispatch, including quantized files to report correctly."""
    if not path or not str(path).lower().endswith(".safetensors"):
        return False
    header = read_header(path)
    for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer.", ""):
        item = header.get(prefix + "img_in.weight", {})
        if item.get("shape") == [4096, 64] and any(
                k.startswith(prefix + "transformer_blocks.31.") for k in header):
            return True
    return False


def _valid_source(path):
    try:
        return validate_source(path, external_transformer=True)[0]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def single_file_components():
    """Resolve only the canonical Comfy pair; ambiguity or damage is an error."""
    from .qwen21_native.single_file import OFFICIAL_NAME, OFFICIAL_VAE, inspect
    encoder_paths = list(dict.fromkeys(path.resolve() for root in roots('text_encoders')
        if Path(root).is_dir() for path in Path(root).rglob(OFFICIAL_NAME) if path.is_file()))
    if len(encoder_paths) > 1:
        raise ValueError(f'Qwen21: multiple {OFFICIAL_NAME} files found; keep one registered copy or select explicitly')
    if not encoder_paths:
        return None
    encoder, _ = inspect(encoder_paths[0])
    vae_paths = list(dict.fromkeys(path.resolve() for root in roots('vae')
        if Path(root).is_dir() for path in Path(root).rglob(OFFICIAL_VAE) if path.is_file()))
    if len(vae_paths) != 1:
        raise FileNotFoundError(f'Qwen21: place exactly one {OFFICIAL_VAE} in a registered Comfy vae folder')
    from .qwen21_native.vae_comfy import inspect as inspect_vae
    return encoder, inspect_vae(vae_paths[0])


def shared_encoder_path(sdmlx_root):
    return Path(sdmlx_root) / "text_encoders" / ENCODER_DIR


def local_encoder(sdmlx_root):
    path = shared_encoder_path(sdmlx_root)
    try:
        return validate_encoder_source(path)[0]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def adopt_encoder(source, sdmlx_root):
    """Copy/clone a validated HF encoder and processor without touching its source."""
    source = validate_encoder_source(source)[0]
    destination = shared_encoder_path(sdmlx_root)
    with _LOCK:
        if destination.exists():
            raise FileExistsError(f"Qwen21 encoder destination already exists: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".qwen21-encoder-", dir=destination.parent) as temp:
            staged = Path(temp) / "encoder"
            staged.mkdir()
            for part in ("text_encoder", "processor"):
                for path in sorted((source / part).rglob("*")):
                    if path.is_file() and not any(p.startswith(".") for p in path.relative_to(source).parts):
                        _clone_copy(path, staged / path.relative_to(source))
            if (source / "LICENSE").is_file():
                _clone_copy(source / "LICENSE", staged / "LICENSE")
            validate_encoder_source(staged)
            if os.path.lexists(destination):
                raise FileExistsError(f"Qwen21 encoder destination already exists: {destination}")
            staged.rename(destination)
    return destination.resolve()


def download_encoder(sdmlx_root):
    """Explicit, resumable encoder-only download; incomplete files are never listed as local."""
    with _LOCK:
        existing = local_encoder(sdmlx_root)
        if existing:
            return existing
        destination = shared_encoder_path(sdmlx_root)
        if os.path.lexists(destination):
            raise FileExistsError(f"Qwen21 encoder destination is incomplete; it will not be overwritten: {destination}")
        staging = destination.parent / ("." + destination.name + ".download")
        _download(["text_encoder/*", "processor/*", "LICENSE"], staging)
        validate_encoder_source(staging)
        if os.path.lexists(destination):
            raise FileExistsError(f"Qwen21 encoder destination already exists: {destination}")
        staging.rename(destination)
        return destination.resolve()


def download_single_encoder():
    """Explicit resumable download to a hidden staging directory, then publish once."""
    from huggingface_hub import hf_hub_download
    from .qwen21_native.single_file import OFFICIAL_NAME, inspect
    libraries = roots('text_encoders')
    if not libraries:
        raise FileNotFoundError('Qwen21 requires a registered Comfy text_encoders folder')
    with _LOCK:
        library = Path(libraries[0])
        library.mkdir(parents=True, exist_ok=True)
        destination = library / OFFICIAL_NAME
        if os.path.lexists(destination):
            return inspect(destination)[0]
        staging = library / '.sdmlx-qwen21-single-download'
        if staging.is_symlink():
            raise ValueError(f'Qwen21 download staging must not be a symlink: {staging}')
        staging.mkdir(exist_ok=True)
        if shutil.disk_usage(library).free < 17534334616 + 2 * 1024**3:
            raise RuntimeError('Qwen21: insufficient free space for the BF16 text encoder plus 2 GiB reserve')
        import comfy.model_management
        comfy.model_management.throw_exception_if_processing_interrupted()
        downloaded = Path(hf_hub_download(repo_id='Comfy-Org/Qwen-Image-2.1',
            revision='aacf31a6d48e707f352ecba714cee0680da3479b',
            filename='text_encoders/' + OFFICIAL_NAME, local_dir=str(staging)))
        inspect(downloaded)
        comfy.model_management.throw_exception_if_processing_interrupted()
        # A same-filesystem exclusive link never overwrites an occupied destination.
        os.link(downloaded, destination)
        downloaded.unlink()
        return inspect(destination)[0]


def _download(patterns, destination, repo=REPO, revision=REVISION):
    from huggingface_hub import HfApi, snapshot_download
    from fnmatch import fnmatchcase
    import comfy.model_management
    comfy.model_management.throw_exception_if_processing_interrupted()
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    wanted = [f for f in info.siblings if any(fnmatchcase(f.rfilename, p) for p in patterns)]
    if not wanted:
        raise RuntimeError("Qwen21: pinned companion file listing is empty")
    missing_bytes = sum(f.size or 0 for f in wanted if not
                        ((destination / f.rfilename).is_file() and
                         (destination / f.rfilename).stat().st_size == f.size))
    if shutil.disk_usage(destination).free < missing_bytes + 2 * 1024**3:
        raise RuntimeError(f"Qwen21: insufficient free space at {destination}; "
                           f"need {missing_bytes / 1024**3:.1f} GiB plus 2 GiB reserve")
    print(f"SDMLX Qwen21: provisioning companions in {destination} "
          f"({missing_bytes / 1024**3:.1f} GiB missing; resumable).", flush=True)
    snapshot_download(repo, revision=revision, allow_patterns=patterns,
                      local_dir=str(destination), max_workers=2)
    comfy.model_management.throw_exception_if_processing_interrupted()


def find_companions(sdmlx_root):
    """Find an existing complete source without downloading or modifying it."""
    for package, manifest in _packages(sdmlx_root):
        if manifest.get("package_format") == FORMAT:
            try:
                return Path(package_handles(package, manifest)[0]["source"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
    candidates = [Path(sdmlx_root) / "sources/Qwen-Image-2.1"]
    candidates += [p / "sources/Qwen-Image-2.1" for p in roots("SDMLX")]
    candidates += [p / f"companions/Qwen-Image-2.1-{REVISION[:12]}" for p in
                   dict.fromkeys([Path(sdmlx_root), *roots("SDMLX")])]
    for path in dict.fromkeys(candidates):
        validated = _valid_source(path)
        if validated:
            return validated
    return None


def ensure_companions(sdmlx_root):
    """Prefer existing Lab/shared assets; install once in registered libraries."""
    with _LOCK:
        existing = find_companions(sdmlx_root)
        if existing:
            return existing
        destination = Path(sdmlx_root) / "sources/Qwen-Image-2.1"
        raise FileNotFoundError(
            f"Qwen Image 2.1: download the companions from https://huggingface.co/{REPO}/tree/{REVISION} "
            f"manually. Keep text_encoder/, processor/, vae/, scheduler/ and model_index.json at {destination}. "
            "See docs/MODEL_SETUP.md for the single-file alternative. No model weights were downloaded."
        )


def _require_independent_tree(root):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f'Qwen21 shared component must be an independent directory: {root}')
    for path in root.rglob('*'):
        if path.is_symlink() or (path.is_file() and path.stat().st_nlink != 1):
            raise ValueError(f'Qwen21 shared component must not link to external files: {path}')


def ensure_shared_companions(sdmlx_root):
    """Materialize shared encoder and VAE once, independent of donor packages."""
    with _LOCK:
        candidates = list(dict.fromkeys([Path(sdmlx_root), *roots('SDMLX')]))
        for candidate in candidates:
            shared = candidate / 'companions' / f'Qwen-Image-2.1-shared-{REVISION[:12]}'
            if not os.path.lexists(shared):
                continue
            encoder = local_encoder(candidate)
            if encoder is None:
                raise ValueError(f'Qwen21 shared companions or encoder are incomplete: {shared}')
            _require_independent_tree(encoder)
            if ((shared / 'text_encoder').resolve() != (encoder / 'text_encoder').resolve()
                    or (shared / 'processor').resolve() != (encoder / 'processor').resolve()):
                raise ValueError(f'Qwen21 shared companion encoder changed: {shared}')
            allowed_vae = {(Path(root) / f'Qwen-Image-2.1-HF-{REVISION[:12]}' / 'vae').resolve()
                           for root in roots('vae')}
            if (shared / 'vae').resolve() not in allowed_vae:
                raise ValueError(f'Qwen21 shared companion VAE changed: {shared}')
            _require_independent_tree((shared / 'vae').resolve().parent)
            validated = _valid_source(shared)
            if validated:
                return validated, encoder
            raise ValueError(f'Qwen21 shared companions are incomplete or invalid: {shared}')
        found = next(((candidate, encoder) for candidate in candidates
                      if (encoder := local_encoder(candidate)) is not None), None)
        sdmlx_root, encoder = found if found else (Path(sdmlx_root), None)
        shared = sdmlx_root / 'companions' / f'Qwen-Image-2.1-shared-{REVISION[:12]}'
        donor = find_companions(sdmlx_root)
        if encoder is None:
            if donor is None:
                raise FileNotFoundError('Qwen21 encoder missing: place qwen3vl_8b_bf16.safetensors in models/text_encoders')
            encoder = adopt_encoder(donor, sdmlx_root)
        _require_independent_tree(encoder)
        vae_roots = roots('vae')
        if not vae_roots:
            raise RuntimeError('Qwen21 requires a registered Comfy VAE folder')
        vae_parent = Path(vae_roots[0]) / f'Qwen-Image-2.1-HF-{REVISION[:12]}'
        vae_pending = None
        if not os.path.lexists(vae_parent):
            vae_parent.parent.mkdir(parents=True, exist_ok=True)
            vae_pending = vae_parent.parent / ('.' + vae_parent.name + '.download')
            if donor:
                if os.path.lexists(vae_pending):
                    raise FileExistsError(f'Qwen21 VAE staging already exists: {vae_pending}')
                staged = vae_pending
                for source in sorted((Path(donor) / 'vae').rglob('*')):
                    if source.is_file() and not any(p.startswith('.') for p in source.relative_to(donor).parts):
                        _clone_copy(source, staged / source.relative_to(donor))
            else:
                raise FileNotFoundError('Qwen21 VAE missing: place qwen_image_2.1_vae_bf16.safetensors in models/vae')
        current_vae = vae_pending or vae_parent
        if not (current_vae / 'vae').is_dir():
            raise ValueError(f'Qwen21 shared VAE is incomplete: {current_vae}')
        _require_independent_tree(current_vae)
        shared.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.qwen21-shared-', dir=shared.parent) as temp:
            staged = Path(temp) / 'payload'
            staged.mkdir()
            if donor:
                for name in ('model_index.json', 'scheduler/scheduler_config.json', 'LICENSE'):
                    _clone_copy(Path(donor) / name, staged / name)
            else:
                raise FileNotFoundError('Qwen21 shared companion metadata is missing; use the official single-file encoder and VAE')
            for name, target in (('text_encoder', encoder / 'text_encoder'),
                                 ('processor', encoder / 'processor'), ('vae', current_vae / 'vae')):
                (staged / name).symlink_to(target.resolve(), target_is_directory=True)
            validate_source(staged, external_transformer=True)
            if vae_pending:
                if os.path.lexists(vae_parent):
                    raise FileExistsError(f'Qwen21 VAE destination already exists: {vae_parent}')
                vae_pending.rename(vae_parent)
                (staged / 'vae').unlink()
                (staged / 'vae').symlink_to((vae_parent / 'vae').resolve(), target_is_directory=True)
                validate_source(staged, external_transformer=True)
            if os.path.lexists(shared):
                raise FileExistsError(f'Qwen21 shared companion destination already exists: {shared}')
            staged.rename(shared)
        return shared.resolve(), encoder.resolve()


def _atomic_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(temporary, path)


def component_handles(source):
    source = str(Path(source).resolve())
    if Path(source).is_file():
        from .qwen21_native.single_file import identity
        cache_key = (FAMILY, "single-file", *identity(source))
    else:
        cache_key = (FAMILY, source, REVISION)
    common = {"type": FAMILY, "model_family": FAMILY, "source": source,
              "cache_key": cache_key}
    return dict(common, component="clip"), dict(common, component="vae")


def package_handles(package, manifest=None):
    package = Path(package)
    manifest = manifest or json.loads((package / "manifest.json").read_text())
    if manifest.get("package_format") not in FORMATS or manifest.get("base_model_family") != FAMILY:
        raise ValueError("Invalid Qwen21 package identity")
    if manifest['package_format'] == SHARED_FORMAT:
        if manifest.get('companion_repo') != REPO or manifest.get('companion_revision') != REVISION:
            raise ValueError('Unsupported Qwen21 shared companion identity')
        inventory = manifest.get('files')
        if not isinstance(inventory, dict) or set(inventory) != {'transformer/model.safetensors'}:
            raise ValueError('Invalid Qwen21 shared package inventory')
        checkpoint = _package_file(package, 'transformer/model.safetensors')
        if checkpoint.stat().st_size != inventory['transformer/model.safetensors']:
            raise ValueError('Qwen21 package transformer changed')
        current = inspect_checkpoint(checkpoint)
        if _portable_checkpoint(current) != manifest.get('transformer_checkpoint'):
            raise ValueError('Qwen21 packaged checkpoint changed')
        from .nodes import cache_dir
        single = single_file_components()
        if single:
            source, vae = single
            encoder = source
        else:
            source, encoder = ensure_shared_companions(cache_dir())
            _, vae = component_handles(source)
        clip, _ = component_handles(encoder)
        model = {'model_family': FAMILY, 'source': str(source), 'model_path': str(package),
                 'transformer_checkpoint': current, 'loras': [], 'prefix_cache': True}
        return model, clip, vae
    if manifest["package_format"] == FORMAT:
        inventory = manifest["files"]
        if not isinstance(inventory, dict) or not inventory:
            raise ValueError("Missing Qwen21 package inventory")
        for name, size in inventory.items():
            if _package_file(package, name).stat().st_size != size:
                raise ValueError(f"Qwen21 package file changed: {name}")
        # Every runtime-consumed companion must belong to the inventory.
        actual = {name for name, _ in _companion_files(package)}
        actual.add("transformer/model.safetensors")
        if actual != set(inventory):
            raise ValueError("Incomplete Qwen21 package inventory")
        saved = manifest["transformer_checkpoint"]
        if saved["path"] != "transformer/model.safetensors":
            raise ValueError("Invalid Qwen21 package checkpoint path")
        current = inspect_checkpoint(_package_file(package, saved["path"]))
        if _portable_checkpoint(current) != saved:
            raise ValueError("Qwen21 packaged checkpoint changed")
        source = _valid_source(package)
        if source is None:
            raise ValueError("Qwen21 packaged companions missing/invalid")
        clip, vae = component_handles(source)
        model = {"model_family": FAMILY, "source": str(source), "model_path": str(package),
                 "transformer_checkpoint": current, "loras": [], "prefix_cache": True}
        return model, clip, vae
    saved = manifest["transformer_checkpoint"]
    current = inspect_checkpoint(saved["path"])
    # A replaced payload requires selecting the checkpoint again, never a silent rebind.
    if current != saved:
        raise ValueError("Qwen21 checkpoint changed since package creation; select the checkpoint again")
    source = _valid_source(manifest["source"])
    if source is None:
        raise ValueError("Qwen21 companion source missing/invalid; select the checkpoint again to repair")
    clip, vae = component_handles(source)
    model = {"model_family": FAMILY, "source": str(source), "model_path": str(package),
             "transformer_checkpoint": current, "loras": [], "prefix_cache": True}
    return model, clip, vae


def _package_file(package, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("Non-local Qwen21 package file")
    path = Path(package)
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f"Qwen21 package must not reference external files: {name}")
    if not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"Qwen21 package requires an independent file: {name}")
    return path


def _portable_checkpoint(descriptor):
    return {**{k: v for k, v in descriptor.items() if k not in ("path", "file_identity")},
            "path": "transformer/model.safetensors", "size": descriptor["file_identity"][1]}


def _packages(sdmlx_root):
    for root in dict.fromkeys([Path(sdmlx_root), *roots("SDMLX")]):
        for path in root.rglob("*.sdmlx/manifest.json"):
            if any(p.startswith(".") for p in path.relative_to(root).parts):
                continue
            try:
                manifest = json.loads(path.read_text())
                if manifest.get("package_format") in FORMATS:
                    yield path.parent, manifest
            except (OSError, ValueError):
                continue


def _companion_files(source):
    """Only runtime components, not donor DiT payloads or download caches."""
    source = Path(source)
    def walk(path, relative, ancestors):
        resolved = path.resolve(strict=True)
        if resolved.is_dir():
            if resolved in ancestors:
                raise ValueError("Cyclic Qwen21 companion directory")
            for child in sorted(path.iterdir()):
                if not child.name.startswith("."):
                    yield from walk(child, relative / child.name, ancestors | {resolved})
        elif resolved.is_file():
            yield relative.as_posix(), path
        else:
            raise ValueError(f"Unsupported companion file: {path}")
    for name in ("text_encoder", "processor", "vae", "scheduler"):
        if not (source / name).is_dir():
            raise ValueError(f"Missing Qwen21 component: {name}")
        yield from walk(source / name, Path(name), set())
    for name in ("model_index.json", "LICENSE", "README.md", "transformer/config.json"):
        if (source / name).is_file():
            yield name, source / name
    if not (source / "model_index.json").is_file() or not (source / "LICENSE").is_file():
        raise ValueError("Missing Qwen21 model metadata/license")


def _clone_copy(source, target):
    """APFS CoW clone is independent on deletion AND modification; never link."""
    return clone_or_copy(source, target, reserve_bytes=2 * 1024**3)


def readable_destination(parent, stem):
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in stem).strip(" .") or "qwen21"
    candidate = Path(parent) / f"{safe}.sdmlx"
    number = 2
    while os.path.lexists(candidate):
        candidate = Path(parent) / f"{safe}-{number}.sdmlx"
        number += 1
    return candidate


@contextmanager
def _publication_lock(parent):
    import fcntl
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / ".qwen21-packages.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _build_package(descriptor, source, destination):
    files = list(_companion_files(source)) + [("transformer/model.safetensors", Path(descriptor["path"]))]
    destination.parent.mkdir(parents=True, exist_ok=True)
    require_space(destination.parent, reserve_bytes=2 * 1024**3)
    # Hidden staging never appears in the Loader. Failure leaves old packages intact.
    with tempfile.TemporaryDirectory(prefix=".qwen21-package-", dir=destination.parent) as temp:
        staged = Path(temp) / "payload"
        staged.mkdir()
        inventory = {}
        for name, original in files:
            _clone_copy(original, staged / name)
            inventory[name] = (staged / name).stat().st_size
        if inspect_checkpoint(descriptor["path"]) != descriptor:
            raise ValueError("Qwen21 source checkpoint changed during packaging")
        _atomic_json(staged / "manifest.json", {
            "package_format": FORMAT, "base_model_family": FAMILY,
            "transformer_checkpoint": _portable_checkpoint(descriptor), "files": inventory,
            "source": ".", "companion_repo": REPO, "companion_revision": REVISION,
            "provenance": {"transformer_checkpoint": descriptor, "source": str(source)},
        })
        package_handles(staged)
        if os.path.lexists(destination):
            raise FileExistsError(f"Qwen21 destination already exists: {destination}")
        staged.rename(destination)
    return package_handles(destination)


def _build_shared_package(descriptor, source, destination):
    """Publish an independent DiT-only package; companions are shared."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    require_space(destination.parent, reserve_bytes=2 * 1024**3)
    with tempfile.TemporaryDirectory(prefix='.qwen21-package-', dir=destination.parent) as temp:
        staged = Path(temp) / 'payload'
        staged.mkdir()
        target = staged / 'transformer/model.safetensors'
        _clone_copy(Path(descriptor['path']), target)
        if inspect_checkpoint(descriptor['path']) != descriptor:
            raise ValueError('Qwen21 source checkpoint changed during packaging')
        _atomic_json(staged / 'manifest.json', {
            'package_format': SHARED_FORMAT, 'base_model_family': FAMILY,
            'transformer_checkpoint': _portable_checkpoint(descriptor),
            'files': {'transformer/model.safetensors': target.stat().st_size},
            'companion_repo': REPO, 'companion_revision': REVISION,
            'provenance': {'transformer_checkpoint': descriptor},
        })
        package_handles(staged)
        if os.path.lexists(destination):
            raise FileExistsError(f'Qwen21 destination already exists: {destination}')
        staged.rename(destination)
    return package_handles(destination)


def migrate_package(package):
    """Publish a portable sibling; retain legacy until explicit handoff/archival."""
    package = Path(package)
    with _LOCK:
        manifest = json.loads((package / "manifest.json").read_text())
        if manifest.get("package_format") in (FORMAT, SHARED_FORMAT):
            return package_handles(package, manifest)
        with _publication_lock(package.parent):
            for existing, saved in _packages(package.parent):
                if (manifest.get("package_format") == LEGACY_FORMAT and manifest.get("base_model_family") == FAMILY
                        and saved.get("package_format") == FORMAT
                        and saved.get("provenance", {}).get("transformer_checkpoint") == manifest.get("transformer_checkpoint")):
                    return package_handles(existing, saved)
            model, _, _ = package_handles(package, manifest)
            return _build_package(model["transformer_checkpoint"], Path(model["source"]),
                                  readable_destination(package.parent, Path(model["transformer_checkpoint"]["path"]).stem))


def load_package(package, manifest=None):
    manifest = manifest or json.loads((Path(package) / "manifest.json").read_text())
    if manifest.get("package_format") == LEGACY_FORMAT:
        return migrate_package(package)
    return package_handles(package, manifest)


def prepare_checkpoint(path, sdmlx_root):
    with _LOCK:
        descriptor = inspect_checkpoint(path)  # Validate BEFORE any download.
        legacy = None
        for package, saved in _packages(sdmlx_root):
            identity = (saved.get("provenance", {}).get("transformer_checkpoint")
                        if saved.get("package_format") in (FORMAT, SHARED_FORMAT) else saved.get("transformer_checkpoint"))
            if identity == descriptor:
                if saved["package_format"] in (FORMAT, SHARED_FORMAT):
                    return package_handles(package, saved)
                legacy = package
        if legacy is not None:
            return migrate_package(legacy)
        single = single_file_components()
        source = single[0] if single else ensure_shared_companions(sdmlx_root)[0]
        with _publication_lock(sdmlx_root):
            for package, saved in _packages(sdmlx_root):
                if saved.get("package_format") in (FORMAT, SHARED_FORMAT) and saved.get("provenance", {}).get("transformer_checkpoint") == descriptor:
                    return package_handles(package, saved)
            return _build_shared_package(descriptor, source, readable_destination(sdmlx_root, Path(path).stem))
