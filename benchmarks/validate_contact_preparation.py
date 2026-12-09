"""Bounded P3 comparisons with actual P1, including published D1 controls.

No research pickle or prototype is loaded. Optional D1 controls are regenerated
from their manifest-verified fixture source, using the fresh native runtime.
"""
import argparse
from contextlib import ExitStack
from dataclasses import fields
import gzip
import hashlib
import importlib
import json
from pathlib import Path
import pickle
import sys
from unittest.mock import patch

import pytest
import pyvoro2.api as api3
import pyvoro2.planar.api as api2
from pyvoro2._internal import boundary_attribution as engine

from contact_preparation_comparison import (
    PRODUCTS, compare, load_p1, preparation_provenance, record,
)


class Comparison:
    def __init__(self, baseline):
        self.baseline = baseline
        self.current = engine.attribute
        self.calls = []
        self.nodeid = None

    def pytest_runtest_setup(self, item):
        self.nodeid = item.nodeid

    def attribute(self, evidence, contact_tol=None, **kwargs):
        before = pickle.dumps(evidence)
        current = self.current(evidence, contact_tol, **kwargs)
        # Both engines consume identical immutable prior evidence on upgrades.
        # Do not keep tables here: the lifetime controls must be able to release
        # their captures. No preparation state is shared between the packages.
        base_kwargs = dict(kwargs)
        previous = kwargs.get('_previous')
        if previous is not None:
            rows = []
            for row in previous:
                values = {f.name: getattr(row, f.name) for f in fields(row)}
                if row.wall is not None:
                    values['wall'] = self.baseline.PhysicalWall(**{
                        f.name: getattr(row.wall, f.name) for f in fields(row.wall)})
                rows.append(self.baseline.ContactBoundary(**values))
            # Translate immutable records between independent dataclass types;
            # their equality deliberately rejects a foreign package's walls.
            base_kwargs['_previous'] = self.baseline.BoundaryAttribution(
                tuple(rows), previous._capture, previous.products)
            compare(base_kwargs['_previous'], previous)
        with patch.object(self.baseline, '_WORK_LIMIT', engine._WORK_LIMIT):
            base = self.baseline.attribute(evidence, contact_tol, **base_kwargs)
        signature = compare(base, current)
        assert pickle.dumps(evidence) == before
        self.calls.append(dict(test=self.nodeid, rows=len(current.rows),
                               products=sorted(current.products),
                               tolerance=contact_tol, limit=engine._WORK_LIMIT,
                               signature=signature))
        return current


def research_controls(path, baseline, output):
    manifest = path/'SHA256SUMS'
    verified = 0
    for line in manifest.read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        entry = (path/name.lstrip('*')).resolve()
        assert entry.is_relative_to(path.resolve())
        assert hashlib.sha256(entry.read_bytes()).hexdigest() == expected, name
        verified += 1
    sys.path.insert(0, str(path/'validation'))
    controls = importlib.import_module('analytic_captures')
    calls, rows = [], {}
    for case in controls.cases():
        for label, products in PRODUCTS.items():
            with patch.object(baseline, '_WORK_LIMIT', case.limit), patch.object(
                    engine, '_WORK_LIMIT', case.limit):
                base = baseline.attribute(case.evidence, case.tolerance,
                                          products=products)
                current = engine.attribute(case.evidence, case.tolerance,
                                           products=products)
            if 'identity' in products:
                controls.analytic_assertions(case, base)
                controls.analytic_assertions(case, current)
            signature = compare(base, current)
            calls.append(dict(case=case.name, products=label, limit=case.limit,
                              tolerance=case.tolerance, rows=len(current.rows),
                              signature=signature))
            rows[case.name+':'+label] = record(current)
    with gzip.open(output/'analytic.rows.json.gz', 'wt') as stream:
        json.dump(rows, stream)
    return dict(manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                verified_entries=verified, calls=calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--research', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args, tests = parser.parse_known_args()
    if tests and tests[0] == '--':
        tests.pop(0)
    if not tests:
        tests = ['-q', *[str(p) for p in sorted(Path(
            'tests/forward/common').glob('test_contact*.py'))]]
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = load_p1(args.baseline)
    analytic = (research_controls(args.research, baseline, args.output)
                if args.research else None)
    comparison = Comparison(baseline)
    with ExitStack() as stack:
        for module in (engine, api2, api3):
            stack.enter_context(patch.object(module, 'attribute', comparison.attribute))
        result = pytest.main(tests, plugins=[comparison])
    report = dict(provenance=preparation_provenance(args.baseline),
                  pytest_arguments=tests, exit_code=int(result),
                  comparisons=len(comparison.calls),
                  occurrence_comparisons=sum(c['rows'] for c in comparison.calls),
                  calls=comparison.calls, analytic=analytic)
    (args.output/'differential.json').write_text(json.dumps(report, indent=2)+'\n')
    raise SystemExit(result)


if __name__ == '__main__':
    main()
