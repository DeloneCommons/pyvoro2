"""Test/benchmark-only comparison with an explicit unmodified G1a checkout."""
from dataclasses import asdict
import hashlib
import importlib
from itertools import product
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import types

import numpy as np
import pyvoro2
import pyvoro2._core as spatial
import pyvoro2._core2d as planar


ROOT = Path(__file__).resolve().parents[1]
CHANGED_KERNELS = {'src/pyvoro2/_internal/contact_geometry.py',
                   'src/pyvoro2/_internal/boundary_attribution.py'}


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def candidate_kernel_paths():
    """Require the imported Python kernels to come from this checkout."""
    paths = {}
    for name in sorted(CHANGED_KERNELS):
        module = importlib.import_module('pyvoro2._internal.' + Path(name).stem)
        actual = Path(module.__file__).resolve()
        expected = (ROOT/name).resolve()
        if actual != expected:
            raise RuntimeError(
                f'Candidate kernel {module.__name__} imported from {actual}; '
                f'expected {expected}. Use the candidate checkout Python sources '
                '(for example, an editable installation).')
        paths[name] = actual
    return paths


def load_baseline(path):
    """Load actual base source, without copying or source-transforming its engine.

    Only the two changed modules may differ. Public callers, capture, native
    sources, enumerator and transport must match for this paired experiment.
    """
    candidate_kernel_paths()
    path = Path(path).resolve()
    files = git(ROOT, 'ls-files', 'src', 'cpp', 'vendor', 'CMakeLists.txt',
                'pyproject.toml').splitlines()
    assert not git(path, 'status', '--porcelain', '--', *files), 'dirty baseline'
    for name in files:
        if name not in CHANGED_KERNELS:
            assert (ROOT/name).read_bytes() == (path/name).read_bytes(), name
    package_name = 'pyvoro2._g1p_baseline'
    package = types.ModuleType(package_name)
    package.__path__ = [str(path/'src/pyvoro2/_internal')]
    sys.modules[package_name] = package
    return importlib.import_module(package_name + '.boundary_attribution')


def table_record(table):
    """All row fields in original order, plus indexed, graph and coverage views."""
    views = []
    for reference, reciprocal in product(('anchor', 'effective'), (False, True)):
        try:
            assert table.require_complete(reference=reference,
                                          reciprocal=reciprocal) is table
            strict = None
        except ValueError as error:
            strict = str(error)
        views.append(dict(reference=reference, reciprocal=reciprocal,
                          keys=table.keys(reference=reference, reciprocal=reciprocal),
                          incomplete=[r.occurrence for r in table.incomplete(
                              reference=reference, reciprocal=reciprocal)],
                          complete=table.is_complete(reference=reference,
                                                     reciprocal=reciprocal),
                          strict_error=strict))
    return dict(rows=[asdict(row) for row in table], dimension=table.dimension,
                cells=[(i, [r.occurrence for r in table.for_cell(i)])
                       for i in table._evidence.external_ids], views=views)


def serialized(record):
    return json.dumps(record, sort_keys=True, separators=(',', ':'))


def compare(first, second, evidence):
    assert first._evidence is second._evidence is evidence
    assert [r.occurrence for r in first] == [r.occurrence for r in second]
    for a, b in zip(first, second):
        assert serialized(asdict(a)) == serialized(asdict(b)), a.occurrence
        assert first[a.occurrence] == a and second[b.occurrence] == b
    original, candidate = table_record(first), table_record(second)
    assert serialized(original) == serialized(candidate)
    return hashlib.sha256(serialized(original).encode()).hexdigest()


def provenance(baseline):
    kernels = candidate_kernel_paths()
    native_sources = git(ROOT, 'ls-files', 'cpp', 'vendor', 'CMakeLists.txt',
                         'pyproject.toml').splitlines()
    cpuinfo = Path('/proc/cpuinfo')
    cpu = next((line.split(':', 1)[1].strip() for line in
                cpuinfo.read_text().splitlines() if line.startswith('model name')),
               'unknown') if cpuinfo.exists() else platform.processor()
    return dict(
        base=git(baseline, 'rev-parse', 'HEAD'), head=git(ROOT, 'rev-parse', 'HEAD'),
        status=git(ROOT, 'status', '--porcelain'), python=sys.version,
        numpy=np.__version__, platform=platform.platform(), cpu=cpu,
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity')
        else None, package=pyvoro2.__file__,
        thread_env={key: os.environ.get(key) for key in
                    ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                     'PYTHONHASHSEED')},
        native={m.__name__: dict(path=m.__file__, sha256=digest(m.__file__))
                for m in (spatial, planar)},
        native_sources={name: digest(ROOT/name) for name in native_sources},
        kernels={name: dict(base=digest(Path(baseline)/name),
                            candidate=digest(path), candidate_path=str(path))
                 for name, path in kernels.items()})
