"""Stable references to selected files within registered Comfy model roots."""
from pathlib import Path


def stamp(path):
    st = Path(path).stat()
    return [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_dev]


def roots(category):
    import folder_paths
    return [Path(p).expanduser().resolve() for p in folder_paths.get_folder_paths(category)]


def make_reference(path, category):
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f'{category}: shared component must be a single file: {path}')
    for root in roots(category):
        try:
            relative = path.relative_to(root)
        except ValueError:
            continue
        return {'category': category, 'name': relative.as_posix(), 'identity': stamp(path)}
    raise ValueError(f'{category}: shared component must be within a registered Comfy model folder: {path}')


def resolve_reference(reference, category):
    if not isinstance(reference, dict) or reference.get('category') != category:
        raise ValueError(f'Invalid shared {category} reference')
    relative = Path(reference.get('name', ''))
    if relative.is_absolute() or '..' in relative.parts or not relative.parts:
        raise ValueError(f'Invalid shared {category} path')
    candidates = []
    for root in roots(category):
        path = (root / relative).resolve()
        if path.is_relative_to(root) and path.is_file() and path not in candidates:
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError(f'Missing shared {category} component: {relative}')
    if len(candidates) != 1:
        raise ValueError(f'Ambiguous shared {category} component: {relative}')
    if stamp(candidates[0]) != reference.get('identity'):
        raise ValueError(f'Shared {category} component changed: {relative}')
    return candidates[0]


def package_inventory(package, declared, components):
    """Exclude only an independent, undeclared root Finder decoration."""
    package = Path(package)
    icon = package / 'Icon\r'
    cosmetic = (icon.is_file() and not icon.is_symlink() and icon.stat().st_nlink == 1
                and 'Icon\r' not in declared and 'Icon\r' not in components.values())
    return {str(path.relative_to(package)) for path in package.rglob('*')
            if (path.is_file() or path.is_symlink()) and path != package/'manifest.json'
            and not (cosmetic and path == icon)}
