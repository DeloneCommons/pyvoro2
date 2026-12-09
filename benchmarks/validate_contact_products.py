"""Compare P1 full and selected products against verified P2 on every test capture."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
import pickle
from unittest.mock import patch

import pytest
import pyvoro2.api as api3
import pyvoro2.planar.api as api2
from pyvoro2._internal import boundary_attribution as engine

from contact_comparison import compare
from contact_product_comparison import load_p2, product_provenance

FULL = frozenset({'identity', 'reciprocal', 'measures'})


class Comparison:
    def __init__(self, baseline):
        self.baseline = baseline
        self.current = engine.attribute
        self.nodeid = None
        self.calls = []

    def pytest_runtest_setup(self, item):
        self.nodeid = item.nodeid

    def attribute(self, evidence, contact_tol=None, **kwargs):
        before = pickle.dumps(evidence)
        self.baseline._WORK_LIMIT = engine._WORK_LIMIT
        base = self.baseline.attribute(evidence, contact_tol)
        candidate = self.current(evidence, contact_tol, **kwargs)
        # Upgrades under changed test budgets intentionally preserve prior proof.
        previous = kwargs.get('_previous')
        if candidate.products == FULL and previous is None:
            signature = compare(base, candidate, evidence)
        else:
            signature = None
            for old, new in zip(base, candidate):
                if 'identity' in candidate.products:
                    for field in ('adjacent_cell', 'anchor_shift',
                                  'effective_shift', 'wall'):
                        if getattr(old, field) is not None:
                            assert asdict(old)[field] == asdict(new)[field], (
                                self.nodeid, field, asdict(old), asdict(new))
                if 'measures' in candidate.products:
                    assert old.measure == new.measure
        # Check omitted products on the same snapshot. The single test counting
        # precisely one engine call must not include our additional computation;
        # its square capture is covered by many other identity comparisons.
        call_count_test = self.nodeid and self.nodeid.endswith(
            'test_each_unique_combined_relation_is_evaluated_once')
        if candidate.products == FULL and previous is None and not call_count_test:
            identity = self.current(evidence, contact_tol, products={'identity'})
            for old, new in zip(base, identity):
                for field in ('adjacent_cell', 'anchor_shift',
                              'effective_shift', 'wall'):
                    if getattr(old, field) is not None:
                        assert asdict(old)[field] == asdict(new)[field], (
                            self.nodeid, field, asdict(old), asdict(new))
        assert pickle.dumps(evidence) == before
        self.calls.append(dict(test=self.nodeid, rows=len(base.rows),
                               products=sorted(candidate.products),
                               tolerance=contact_tol, limit=engine._WORK_LIMIT,
                               full_signature=signature))
        return candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args, tests = parser.parse_known_args()
    if tests and tests[0] == '--':
        tests.pop(0)
    if not tests:
        tests = ['-q', 'tests/forward', 'tests/inverse', 'tests/integration',
                 'tests/fuzz', '--ignore=tests/forward/common/test_contact_products.py']
    comparison = Comparison(load_p2(args.baseline))
    metadata = product_provenance(args.baseline)
    with ExitStack() as stack:
        for module in (engine, api2, api3):
            stack.enter_context(patch.object(module, 'attribute', comparison.attribute))
        result = pytest.main(tests, plugins=[comparison])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(
        provenance=metadata, pytest_arguments=tests, exit_code=int(result),
        comparisons=len(comparison.calls),
        occurrence_comparisons=sum(c['rows'] for c in comparison.calls),
        calls=comparison.calls), indent=2) + '\n')
    raise SystemExit(result)


if __name__ == '__main__':
    main()
