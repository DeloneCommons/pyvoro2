"""Verified P2 source loader for the P1 API/consumer migration audit.

The unmodified baseline Python package is loaded privately. Both packages use
one freshly built pair of native extensions. No source transformation or donor
binary is involved. Historical P2 measurement files remain unchanged.
"""
import importlib
import importlib.util
from pathlib import Path
import sys

from contact_comparison import ROOT, digest, git, provenance

P2 = '27d4b7a01d092d2a8c47b534ff1a16c826a553cd'
CHANGES = {
    'api.py', 'planar/api.py', 'result.py', 'contacts.py', 'normalize.py',
    'planar/normalize.py', 'face_properties.py', 'edge_properties.py',
    'inverse/separator/realize.py', '_internal/boundary_attribution.py',
    '_internal/boundary_association.py', '_internal/boundary_properties.py',
    '_internal/contact_geometry.py', '_internal/native_evidence.py',
    '_internal/normalization.py', '_internal/tessellation_diagnostics.py',
    'diagnostics.py', 'planar/diagnostics.py',
    'validation.py', 'planar/validation.py',
}


def load_p2(path):
    path = Path(path).resolve()
    if git(path, 'rev-parse', 'HEAD') != P2:
        raise ValueError('baseline must be the accepted P2 integration revision')
    files = git(path, 'ls-files', 'src', 'cpp', 'vendor', 'CMakeLists.txt',
                'pyproject.toml').splitlines()
    if git(path, 'status', '--porcelain', '--', *files):
        raise ValueError('dirty baseline')
    for name in files:
        relative = name.removeprefix('src/pyvoro2/')
        if relative not in CHANGES and (
                ROOT/name).read_bytes() != (path/name).read_bytes():
            raise ValueError(f'unexpected changed shared source: {name}')
    for name in CHANGES:
        module = importlib.import_module('pyvoro2.' + name[:-3].replace('/', '.'))
        if Path(module.__file__).resolve() != (ROOT/'src/pyvoro2'/name).resolve():
            raise ValueError(f'candidate source imported from elsewhere: {name}')
    package_name = 'pyvoro2._g1p_p2'
    # Execute the real package initializer too: it establishes the public
    # planar import order needed by inverse consumers, even for spatial-only
    # benchmark selections. A synthetic empty package depended on case order.
    spec = importlib.util.spec_from_file_location(
        package_name, path/'src/pyvoro2/__init__.py',
        submodule_search_locations=[str(path/'src/pyvoro2')])
    package = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = package
    for name in ('_core', '_core2d'):
        sys.modules[package_name+'.'+name] = importlib.import_module('pyvoro2.'+name)
    spec.loader.exec_module(package)
    return importlib.import_module(package_name+'._internal.boundary_attribution')


def product_provenance(path):
    metadata = provenance(path)
    metadata['changed_python'] = {
        name: {'base': digest(Path(path)/'src/pyvoro2'/name),
               'candidate': digest(ROOT/'src/pyvoro2'/name)}
        for name in sorted(CHANGES)}
    return metadata
