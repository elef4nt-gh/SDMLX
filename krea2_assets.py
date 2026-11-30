"""Krea Suite handles and complete independent packages, without allowlists."""
from pathlib import Path
import json
import hashlib
import os
import tempfile

from .krea2_native.checkpoints import (FAMILY, SOURCE_CONTRACTS, CheckpointSource,
                                     looks_like_checkpoint, inspect_checkpoint, identity)
from .package_files import clone_or_copy, clone_or_copy_tree

FORMAT="sdmlx-krea2-package-v1"
SHARED_FORMAT="sdmlx-krea2-package-v2"
FORMATS=(FORMAT,SHARED_FORMAT)
TOKENIZER=Path(__file__).parent/'resources/krea2/tokenizer.json'


def clip_matches(path):
    try:
        source=CheckpointSource(path)
        from .krea2_native.text_encoder import _normalize_key
        weights={_normalize_key(k):source.shape(k) for k in source.tensors}
        return (weights.get('embed_tokens.weight')==(151936,2560) and
                weights.get('layers.34.self_attn.q_proj.weight')==(4096,2560) and
                weights.get('layers.0.self_attn.k_proj.weight')==(1024,2560))
    except (OSError,ValueError,RuntimeError,ImportError,KeyError):return False


def clip_handle(path=None, tokenizer=None):
    if path is not None and not clip_matches(path):
        raise ValueError('Krea 2 needs a compatible Qwen3-VL-4B text encoder')
    return {'type':FAMILY,'model_family':FAMILY,'component':'clip',
            'path':str(Path(path).resolve()) if path else None,
            'tokenizer_path':str(tokenizer or TOKENIZER)}


def vae_handle(path=None):
    if path is not None:
        if not vae_matches(path):raise ValueError('Krea 2 needs the Qwen Image VAE')
    return {'type':FAMILY,'model_family':FAMILY,'component':'vae',
            'path':str(Path(path).resolve()) if path else None}


def vae_matches(path):
    try:
        source=CheckpointSource(path)
        def normalized(k):
            for prefix in ('vae.','first_stage_model.'):
                if k.startswith(prefix):return k[len(prefix):]
            return k
        names={normalized(k) for k in source.tensors}
        return ({'decoder.conv_in.conv3d.weight','decoder.conv_out.conv3d.weight'}<=names or
                {'decoder.middle.1.to_qkv.weight','encoder.head.0.gamma'}<=names or
                {'decoder.conv_in.weight','decoder.conv_out.weight',
                 'decoder.mid_block.attentions.0.to_qkv.weight','encoder.norm_out.gamma'}<=names)
    except (OSError,ValueError,ImportError,RuntimeError,KeyError):return False


def _default_file(category, matches):
    import folder_paths
    for name in folder_paths.get_filename_list(category):
        path=folder_paths.get_full_path(category,name)
        if path and matches(path):return path
    raise FileNotFoundError(f'Krea 2: no compatible {category} file in the registered model libraries. '
                            'Connect the selected component with the existing SDMLX loader.')


def resolve_clip(handle):
    if not isinstance(handle,dict) or handle.get('type')!=FAMILY:
        raise ValueError('Krea conditioning needs type=krea2 on SDMLX CLIP Loader')
    return handle.get('path') or _default_file('text_encoders',clip_matches),handle['tokenizer_path']


def resolve_vae(handle):
    if not isinstance(handle,dict):raise ValueError('Krea needs a Qwen Image VAE handle')
    if handle.get('type')==FAMILY:
        path=handle.get('path') or _default_file('vae',vae_matches)
    elif handle.get('type') in ('qwen','qwen-image-edit'):
        path=handle.get('vae_path')
    else:raise ValueError('Krea needs the Qwen Image VAE, not another 16-channel VAE')
    if not path or not vae_matches(path):raise ValueError('Missing/incompatible Qwen Image VAE')
    return path


def model_handle(path, selection='auto'):
    descriptor=inspect_checkpoint(path,selection)
    return {'model_family':FAMILY,'type':FAMILY,'model_path':descriptor['path'],
            'checkpoint':descriptor,'variant':descriptor['variant'],'loras':[]}


def handles_from_checkpoint(path,selection='auto'):
    model=model_handle(path,selection)
    # Comfy AIO component prefixes are permitted; no separate copies on this path.
    source=CheckpointSource(path)
    root=Path(path)
    text=root/'text_encoder' if root.is_dir() and (root/'text_encoder').is_dir() else path
    clip=clip_handle(text) if clip_matches(text) else clip_handle()
    embedded=any(k.startswith(('vae.','first_stage_model.')) for k in source.tensors)
    vae_path=root/'vae' if root.is_dir() and (root/'vae').is_dir() else path
    vae=vae_handle(vae_path) if embedded or vae_matches(vae_path) else vae_handle()
    return model,clip,vae


def prepare_checkpoint(path,sdmlx_root,selection='auto'):
    """Universal conversion clones/copies all components; never hardlink weights."""
    import fcntl
    parent=Path(sdmlx_root)/'Krea-2';parent.mkdir(parents=True,exist_ok=True)
    with (parent/'.krea2-packages.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _prepare_checkpoint(path,parent,selection)


def _component_identity(path):
    path=Path(path)
    if path.is_file():return identity(path)
    # A directory stat alone does not notice a replaced/edited weight shard.
    return (identity(path),tuple(identity(p) for p in sorted(path.rglob('*')) if p.is_file()))


def _prepare_checkpoint(path,parent,selection):
    model,clip,vae=handles_from_checkpoint(path,selection)
    clip_path,tokenizer=resolve_clip(clip);vae_path=resolve_vae(vae)
    inputs=tuple(_component_identity(p) for p in (path,clip_path,vae_path,tokenizer))+(selection,)
    digest=hashlib.sha256(repr(inputs).encode()).hexdigest()[:16]
    for existing in sorted(parent.glob('*.sdmlx/manifest.json')):
        try:manifest=json.loads(existing.read_text())
        except (OSError,ValueError):continue
        if manifest.get('source_digest')==digest:
            return load_package(existing.parent,manifest)
    stem=''.join(c if c.isalnum() or c in '._-' else '_' for c in Path(path).stem).strip(' .') or 'krea2'
    destination=parent/f'{stem}.sdmlx'
    number=2
    while os.path.lexists(destination):
        destination=parent/f'{stem}-{number}.sdmlx';number+=1
    with tempfile.TemporaryDirectory(prefix='.krea2-',dir=parent) as temp:
        package=Path(temp)/'payload';package.mkdir()
        from .shared_component_reference import make_reference
        source = Path(path)
        if source.is_dir() and (source/'transformer').is_dir():
            source = source/'transformer'
        target = package/'transformer'
        if source.is_dir():
            clone_or_copy_tree(source,target)
        else:
            target = target/source.name
            clone_or_copy(source,target)
        transformer_part = str(target.relative_to(package))
        components = {'transformer': transformer_part}
        shared = {}
        for kind, external, category in (('text_encoder', clip_path, 'text_encoders'), ('vae', vae_path, 'vae')):
            if Path(external).resolve() == Path(path).resolve():
                components[kind] = transformer_part
            else:
                components[kind] = None
                shared[kind] = make_reference(external, category)
        inventory={str(p.relative_to(package)):p.stat().st_size for p in package.rglob('*') if p.is_file()}
        manifest={'package_format':SHARED_FORMAT,'base_model_family':FAMILY,'krea_variant':model['variant'],
                  'components':components,'shared_components':shared,'files':inventory,'source_identity':list(inputs[0]),
                  'tokenizer_sha256': hashlib.sha256(TOKENIZER.read_bytes()).hexdigest(),
                  'source_digest':digest,
                  'precision_policy':'source_preserved_bf16_compute',
                  'reference_contract':'krea2-v1-qwen3vl-valid-positions'}
        (package/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        if tuple(_component_identity(p) for p in (path,clip_path,vae_path,tokenizer))+(selection,)!=inputs:
            raise ValueError('Krea package source changed during conversion')
        load_package(package)
        if os.path.lexists(destination):raise FileExistsError(destination)
        os.rename(package,destination)
    return load_package(destination)


def load_package(package,manifest=None):
    package=Path(package).resolve()
    manifest=manifest or json.loads((package/'manifest.json').read_text())
    if manifest.get('package_format')==SHARED_FORMAT:
        return _load_shared_package(package, manifest)
    if manifest.get('package_format')!=FORMAT or manifest.get('base_model_family')!=FAMILY:
        raise ValueError('Invalid Krea package identity')
    inventory=manifest.get('files',{})
    if not inventory:raise ValueError('Krea package inventory missing')
    from .shared_component_reference import package_inventory
    actual = package_inventory(package, inventory, manifest.get('components', {}))
    if actual!=set(inventory):raise ValueError('Krea package inventory mismatch')
    for name,size in inventory.items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Nonlocal Krea package payload')
        file=package/relative
        if any(p.is_symlink() for p in (file,*file.parents)) or not file.is_file() or \
                file.stat().st_nlink!=1 or file.stat().st_size!=size:
            raise ValueError(f'Krea package payload changed/not independent: {name}')
    parts=manifest['components']
    for name in parts.values():
        rel=Path(name)
        if rel.is_absolute() or '..' in rel.parts:raise ValueError('Invalid Krea component path')
        file=package/rel
        if not file.exists():raise ValueError('Missing Krea component payload')
    selection='Krea 2 Raw' if manifest['krea_variant']=='raw' else \
              'Krea 2 Turbo' if manifest['krea_variant']=='turbo' else 'auto'
    model=model_handle(package/parts['transformer'],selection)
    model['model_path']=str(package)
    return model,clip_handle(package/parts['text_encoder'],package/'tokenizer.json'),vae_handle(package/parts['vae'])


def _load_shared_package(package, manifest):
    from .shared_component_reference import resolve_reference, package_inventory
    if manifest.get('base_model_family') != FAMILY:
        raise ValueError('Invalid Krea package identity')
    if hashlib.sha256(TOKENIZER.read_bytes()).hexdigest() != manifest.get('tokenizer_sha256'):
        raise ValueError('Krea bundled tokenizer changed; restore the matching tokenizer')
    inventory = manifest.get('files')
    parts = manifest.get('components')
    shared = manifest.get('shared_components')
    if not isinstance(inventory, dict) or not inventory or not isinstance(parts, dict) or not isinstance(shared, dict):
        raise ValueError('Invalid Krea shared package manifest')
    if set(parts) != {'transformer', 'text_encoder', 'vae'} or set(shared) != {k for k in ('text_encoder', 'vae') if parts[k] is None}:
        raise ValueError('Invalid Krea shared component inventory')
    actual = package_inventory(package, inventory, parts)
    if actual != set(inventory):
        raise ValueError('Krea package inventory mismatch')
    for name, size in inventory.items():
        rel = Path(name)
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Nonlocal Krea package payload')
        file = package/rel
        if any(p.is_symlink() for p in (file,*file.parents)) or not file.is_file() or file.stat().st_nlink != 1 or file.stat().st_size != size:
            raise ValueError(f'Krea package payload changed/not independent: {name}')
    relative=Path(parts['transformer'])
    if relative.is_absolute() or '..' in relative.parts or not relative.parts:
        raise ValueError('Invalid Krea transformer path')
    transformer=package/relative
    if not transformer.exists():
        raise ValueError('Missing Krea transformer payload')
    for kind in ('text_encoder', 'vae'):
        if parts[kind] not in (None, parts['transformer']):
            raise ValueError('Invalid embedded Krea component')
    clip = transformer if parts['text_encoder'] else resolve_reference(shared['text_encoder'], 'text_encoders')
    vae = transformer if parts['vae'] else resolve_reference(shared['vae'], 'vae')
    selection='Krea 2 Raw' if manifest['krea_variant']=='raw' else \
              'Krea 2 Turbo' if manifest['krea_variant']=='turbo' else 'auto'
    model = model_handle(transformer, selection)
    model['model_path'] = str(package)
    return model, clip_handle(clip), vae_handle(vae)
