"""Pinned, independent P1 package and complete P3 occurrence comparison.

Only the two contact kernels may differ. The whole unmodified P1 Python package
is imported under a private name, sharing only verified source-matched native
extensions with the candidate. No patched engine globals or source rewriting.
"""
from dataclasses import fields, is_dataclass
import hashlib
import importlib
import importlib.util
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from contact_comparison import (
    CHANGED_KERNELS, ROOT, candidate_kernel_paths, digest, git, provenance,
)

P1 = '5b34f8f0cb53c8caf22cffaee7492de3ef26a3dc'
BASE = 'ed744b4e41fdbe68e62020cf3f3f3896ac90a0ff'
PACKAGE = 'pyvoro2._g1p_p1'
PRODUCTS = {
    'measures': frozenset({'measures'}),
    'identity': frozenset({'identity'}),
    'identity_measures': frozenset({'identity', 'measures'}),
    'reciprocal': frozenset({'identity', 'reciprocal'}),
    'full': frozenset({'identity', 'reciprocal', 'measures'}),
}


def load_p1(path):
    candidate_kernel_paths()
    path = Path(path).resolve()
    if git(path, 'rev-parse', 'HEAD') != P1:
        raise ValueError('baseline must be the accepted P1 integration')
    files = git(ROOT, 'ls-files', 'src', 'cpp', 'vendor', 'CMakeLists.txt',
                'pyproject.toml').splitlines()
    if git(path, 'status', '--porcelain', '--', *files):
        raise ValueError('dirty baseline')
    if git(ROOT, 'diff', '--name-only', P1, BASE, '--', *files):
        raise ValueError('implementation base changed production/build inputs')
    for name in files:
        if name not in CHANGED_KERNELS and (
                ROOT/name).read_bytes() != (path/name).read_bytes():
            raise ValueError(f'unexpected changed shared source: {name}')
    spec = importlib.util.spec_from_file_location(
        PACKAGE, path/'src/pyvoro2/__init__.py',
        submodule_search_locations=[str(path/'src/pyvoro2')])
    package = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE] = package
    for name in ('_core', '_core2d'):
        sys.modules[PACKAGE+'.'+name] = importlib.import_module('pyvoro2.'+name)
    spec.loader.exec_module(package)
    base = importlib.import_module(PACKAGE+'._internal.boundary_attribution')
    geometry = importlib.import_module(PACKAGE+'._internal.contact_geometry')
    assert base.directed is geometry.directed
    assert base.directed.__globals__ is geometry.__dict__
    assert base.attribute.__globals__ is base.__dict__
    assert Path(base.__file__).resolve().is_relative_to(path)
    return base


def baseline_domain(domain):
    module = importlib.import_module(domain.__class__.__module__.replace(
        'pyvoro2', PACKAGE, 1))
    cls = getattr(module, type(domain).__name__)
    if hasattr(domain, 'bounds'):
        return cls(domain.bounds, **({'periodic': domain.periodic}
                   if hasattr(domain, 'periodic') else {}))
    return cls(domain.vectors, origin=domain.origin)


def canonical(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return canonical(value.tolist())
    if isinstance(value, bytes):
        return {'bytes': value.hex()}
    if isinstance(value, float):
        return {'binary64': value.hex()}
    if is_dataclass(value):
        return {f.name: canonical(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {str(k): canonical(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [canonical(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(canonical(v) for v in value)
    return value


def native_record(evidence):
    # Domains use independent package classes; the paired caller reconstructs
    # the identical definition. Every captured operand/observation is compared.
    return {f.name: canonical(getattr(evidence, f.name))
            for f in fields(evidence) if f.name != 'domain'}


def record(table):
    views = []
    for reference, (reciprocal, slots) in product(
            ('anchor', 'effective'), ((False, False), (True, False), (True, True))):
        kwargs = dict(reference=reference, reciprocal=reciprocal, slots=slots)
        view = dict(**kwargs, complete=table.is_complete(**kwargs))
        for name in ('keys', 'incomplete', 'require_complete'):
            try:
                value = getattr(table, name)(**(
                    dict(reference=reference, reciprocal=reciprocal)
                    if name == 'keys' else kwargs))
                view[name] = (True if name == 'require_complete' else
                              [r.occurrence for r in value] if name == 'incomplete'
                              else value)
            except ValueError as error:
                view[name] = {'error': str(error)}
        views.append(view)
    for row in table:
        assert table[row.occurrence] is row
    return canonical(dict(
        rows=table.rows, products=table.products, dimension=table.dimension,
        tolerance=table._capture.contact_tol, views=views,
        cells=[(i, tuple(r.occurrence for r in table.for_cell(i)))
               for i in table._evidence.external_ids]))


def compare(base, candidate, *, identical=True):
    if identical:
        assert base._evidence is candidate._evidence
    first, second = record(base), record(candidate)
    assert first == second, 'complete occurrence/product comparison differs'
    return hashlib.sha256(json.dumps(first, sort_keys=True).encode()).hexdigest()


def preparation_provenance(path):
    metadata = provenance(path)
    metadata['implementation_base'] = BASE
    metadata['source_manifest'] = {
        name: {'baseline': digest(Path(path)/name), 'candidate': digest(ROOT/name)}
        for name in git(ROOT, 'ls-files', 'src').splitlines()}
    metadata['loaded_baseline_sources'] = {
        name: {'path': module.__file__, 'sha256': digest(module.__file__)}
        for name, module in sorted(sys.modules.items())
        if name.startswith(PACKAGE) and getattr(module, '__file__', '').endswith('.py')}
    return metadata
