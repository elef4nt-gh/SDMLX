"""MOSS component descriptors and independent Suite packages; no model allocation."""
from pathlib import Path
import hashlib
import json
import os
import tempfile

from .moss_native.contract import (FAMILY, ASSETS, header, component_headers,
                                   TRANSFORMER_PREFIXES, admit_transformer, admit_text, identity)
from .moss_native.vae_layout import inspect_layout
from .package_files import clone_or_copy, clone_or_copy_tree

FORMAT = 'sdmlx-moss-image-v1'
SHARED_FORMAT = 'sdmlx-moss-image-v2'
FORMATS = (FORMAT, SHARED_FORMAT)
TOKENIZER = ASSETS / 'tokenizer'


def component_identity(path):
    path = Path(path).resolve(strict=True)
    return tuple(identity(p) for p in sorted(path.rglob('*')) if p.is_file()) if path.is_dir() else (identity(path),)


def looks_like_checkpoint(path):
    """Recognize architecture hints first, so damaged MOSS cannot fall into SDXL."""
    try:
        values = header(path)
        markers = ('video_embedder.weight', 'shared_block_modulation.weight',
                   'text_embedder.proj.weight')
        # Mixed namespaces still route to MOSS's strict admission error.
        return all(any(prefix + name in values for prefix in TRANSFORMER_PREFIXES)
                   for name in markers)
    except (OSError, ValueError, KeyError, TypeError):
        return False


class NeedsBF16Import(ValueError):
    """Quantized transformer weights must pass through the package-producing loader."""


def model_handle(path):
    path = Path(path).resolve(strict=True)
    tensors = header(path)
    if any(entry['dtype'] in {'F8_E4M3', 'I8'} for entry in tensors.values()):
        raise NeedsBF16Import('Use SDMLX Loader Universal to import the quantized MOSS source as BF16.')
    report = admit_transformer(tensors)
    return {'type': FAMILY, 'model_family': FAMILY, 'component': 'model',
            'path': str(path), 'identity': component_identity(path),
            'admission': report, 'precision': 'bf16', 'loras': []}


def clip_matches(path):
    try:
        values, descriptors = component_headers(path)
        admit_text(values, descriptors)
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def vae_matches(path, *, default_small=False):
    try:
        values, _ = component_headers(path, 'diffusion_pytorch_model')
        if not default_small:
            inspect_layout(values)
            return True
        expected = json.loads((ASSETS / 'vae_header.json').read_text())
        expected.pop('__metadata__', None)
        return (values.keys() == expected.keys() and all(
            values[k]['shape'] == v['shape'] and values[k]['dtype'] == v['dtype']
            for k, v in expected.items()))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _default_file(category, matches):
    import folder_paths
    for name in folder_paths.get_filename_list(category):
        path = folder_paths.get_full_path(category, name)
        if path and matches(path):
            return path
    raise FileNotFoundError(f'MOSS Image: no compatible {category} component in the model library. '
                            'Use the normal SDMLX component loader; select a compatible checkpoint for this component.')


def _default_clip():
    import folder_paths
    candidates = []
    for name in folder_paths.get_filename_list('text_encoders'):
        path = folder_paths.get_full_path('text_encoders', name)
        if path and clip_matches(path):
            _, descriptors = component_headers(path)
            # Keep dense/INT8 ahead of W4 when both source formats are present.
            # The selected source is recorded in the independent package.
            w4 = any(d.get('format') == 'asym_w4a8_int8' for d in descriptors.values())
            candidates.append((w4, name, path))
    if not candidates:
        return _default_file('text_encoders', clip_matches)
    return sorted(candidates)[0][2]


def clip_handle(path=None, tokenizer=TOKENIZER):
    path = path or _default_clip()
    if not clip_matches(path):
        raise ValueError('MOSS Image requires its Qwen3.5-9B encoder (dense or supported Comfy ConvRot)')
    from .moss_native.contract import sha256
    for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'):
        if sha256(Path(tokenizer)/name) != sha256(TOKENIZER/name):
            raise ValueError('MOSS Image tokenizer differs from the official template')
    return {'type': FAMILY, 'model_family': FAMILY, 'component': 'clip',
            'path': str(Path(path).resolve()), 'tokenizer': str(Path(tokenizer).resolve()),
            'identity': component_identity(path), 'tokenizer_identity': component_identity(tokenizer)}


def vae_handle(path=None):
    if path is None:
        try:
            path = _default_file('vae', lambda p: vae_matches(p, default_small=True))
        except FileNotFoundError:
            path = _default_file('vae', vae_matches)
    if not vae_matches(path):
        raise ValueError('MOSS Image requires a small or full FLUX.2 VAE')
    return {'type': FAMILY, 'model_family': FAMILY, 'component': 'vae',
            'path': str(Path(path).resolve()), 'identity': component_identity(path)}


def verify(handle, component):
    if not isinstance(handle, dict) or handle.get('type') != FAMILY or handle.get('component') != component:
        raise ValueError(f'MOSS Image requires a MOSS {component} handle')
    if handle.get('identity') != component_identity(handle['path']):
        raise ValueError('MOSS component changed; reload its loader')
    if component == 'clip' and handle.get('tokenizer_identity') != component_identity(handle['tokenizer']):
        raise ValueError('MOSS tokenizer changed; reload CLIP Loader')
    return handle['path']


def resolve_vae(handle):
    if isinstance(handle, dict) and handle.get('type') == FAMILY:
        return verify(handle, 'vae')
    # Preserve the existing physical FLUX.2 VAE Loader route. Never accept a
    # foreign topology based only on its latent channel count.
    if isinstance(handle, dict) and handle.get('type') == 'flux2-klein':
        path = handle.get('vae_path')
        if path and vae_matches(path):
            return path
    raise ValueError('MOSS Image needs a small or full FLUX.2 VAE with a compatible packed latent layout')


def handles_from_checkpoint(path):
    return model_handle(path), clip_handle(), vae_handle()


def prepare_checkpoint(path, sdmlx_root):
    import fcntl
    parent = Path(sdmlx_root)/'MOSS-Image'
    parent.mkdir(parents=True, exist_ok=True)
    with (parent/'.packages.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _prepare_checkpoint(path, parent)


def _prepare_checkpoint(path, parent):
    try:
        model_handle(path)
        needs_import = False
    except NeedsBF16Import:
        needs_import = True
    clip, vae = clip_handle(), vae_handle()
    inputs = (component_identity(path), component_identity(clip['path']),
              component_identity(vae['path']), component_identity(clip['tokenizer']))
    digest = hashlib.sha256(repr(inputs).encode()).hexdigest()
    for existing in sorted(parent.glob('*.sdmlx/manifest.json')):
        manifest = json.loads(existing.read_text())
        if manifest.get('source_digest') == digest:
            return load_package(existing.parent, manifest)
    stem = ''.join(c if c.isalnum() or c in '._-' else '_' for c in Path(path).stem).strip(' .') or 'moss'
    destination = parent/f'{stem}.sdmlx'
    number = 2
    while os.path.lexists(destination):
        destination = parent/f'{stem}-{number}.sdmlx'; number += 1
    with tempfile.TemporaryDirectory(prefix='.moss-', dir=parent) as temp:
        package = Path(temp)/'payload'; package.mkdir()
        from .shared_component_reference import make_reference
        target = package/'transformer'/Path(path).name
        conversion = None
        if needs_import:
            from .moss_native.fp8_import import convert
            target = target.with_name('transformer-bf16.safetensors')
            conversion = convert(path, target)
        else:
            clone_or_copy(path, target)
        components = {'transformer': str(target.relative_to(package))}
        shared = {'text_encoder': make_reference(clip['path'], 'text_encoders'),
                  'vae': make_reference(vae['path'], 'vae')}
        manifest = {'package_format': SHARED_FORMAT, 'base_model_family': FAMILY,
                    'precision_policy': 'comfy_dit_bf16_or_fp32_fp32_euler_vae',
                    'reference_contract': 'moss-hf-fc5de0d-current-qwen-bf16-v1',
                    'components': components, 'shared_components': shared, 'source_digest': digest,
                    'tokenizer_sha256': {name: hashlib.sha256((TOKENIZER/name).read_bytes()).hexdigest()
                        for name in ('tokenizer.json','tokenizer_config.json','chat_template.jinja')},
                    'files': {str(p.relative_to(package)): p.stat().st_size
                              for p in package.rglob('*') if p.is_file()}}
        if conversion:
            manifest['source_conversion'] = conversion
        (package/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        if inputs != (component_identity(path), component_identity(clip['path']),
                      component_identity(vae['path']), component_identity(clip['tokenizer'])):
            raise ValueError('MOSS package source changed during preparation')
        load_package(package, manifest)
        if os.path.lexists(destination):
            raise FileExistsError(destination)
        os.rename(package, destination)
    return load_package(destination)


def load_package(package, manifest=None):
    package = Path(package).resolve(strict=True)
    manifest = manifest or json.loads((package/'manifest.json').read_text())
    if manifest.get('package_format') == SHARED_FORMAT:
        return _load_shared_package(package, manifest)
    if manifest.get('package_format') != FORMAT or manifest.get('base_model_family') != FAMILY:
        raise ValueError('Invalid MOSS package identity')
    inventory = manifest.get('files', {})
    from .shared_component_reference import package_inventory
    actual = package_inventory(package, inventory, manifest.get('components', {}))
    if not inventory or actual != set(inventory):
        raise ValueError('MOSS package inventory mismatch')
    for name, size in inventory.items():
        rel = Path(name)
        file = package/rel
        if (rel.is_absolute() or '..' in rel.parts or
                any(p.is_symlink() for p in (file, *file.parents)) or
                not file.is_file() or file.stat().st_nlink != 1 or file.stat().st_size != size):
            raise ValueError(f'MOSS package payload is not independent/complete: {name}')
    parts = manifest['components']
    if set(parts) != {'transformer', 'text_encoder', 'vae', 'tokenizer'}:
        raise ValueError('Incomplete MOSS package components')
    for rel in parts.values():
        if Path(rel).is_absolute() or '..' in Path(rel).parts or not (package/rel).exists():
            raise ValueError('Nonlocal/missing MOSS component')
    model = model_handle(package/parts['transformer'])
    model['model_path'] = str(package)
    return model, clip_handle(package/parts['text_encoder'], package/parts['tokenizer']), vae_handle(package/parts['vae'])


def _load_shared_package(package, manifest):
    from .shared_component_reference import resolve_reference, package_inventory
    if manifest.get('base_model_family') != FAMILY:
        raise ValueError('Invalid MOSS package identity')
    tokenizer_hashes = {name: hashlib.sha256((TOKENIZER/name).read_bytes()).hexdigest()
                        for name in ('tokenizer.json','tokenizer_config.json','chat_template.jinja')}
    if tokenizer_hashes != manifest.get('tokenizer_sha256'):
        raise ValueError('MOSS bundled tokenizer changed; restore the matching tokenizer')
    inventory = manifest.get('files')
    parts = manifest.get('components')
    shared = manifest.get('shared_components')
    if not isinstance(inventory, dict) or not inventory or not isinstance(parts, dict) or set(parts) != {'transformer'} or not isinstance(shared, dict) or set(shared) != {'text_encoder', 'vae'}:
        raise ValueError('Invalid MOSS shared package manifest')
    actual = package_inventory(package, inventory, parts)
    if actual != set(inventory):
        raise ValueError('MOSS package inventory mismatch')
    for name, size in inventory.items():
        rel = Path(name)
        file = package/rel
        if (rel.is_absolute() or '..' in rel.parts or any(p.is_symlink() for p in (file,*file.parents)) or
                not file.is_file() or file.stat().st_nlink != 1 or file.stat().st_size != size):
            raise ValueError(f'MOSS package payload is not independent/complete: {name}')
    rel=Path(parts['transformer'])
    if rel.is_absolute() or '..' in rel.parts or not rel.parts or rel.as_posix() not in inventory:
        raise ValueError('Invalid MOSS transformer payload')
    text=resolve_reference(shared['text_encoder'], 'text_encoders')
    vae=resolve_reference(shared['vae'], 'vae')
    model=model_handle(package/rel)
    model['model_path']=str(package)
    return model,clip_handle(text),vae_handle(vae)
