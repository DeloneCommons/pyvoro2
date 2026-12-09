"""Run existing tests while comparing every attribution on the same capture.

Example: python benchmarks/validate_contact_acceleration.py --baseline ../base
Pass pytest arguments after --. This is optional audit evidence, not a second
production engine or a permanent dependence on Git history in the test suite.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import pickle
from unittest.mock import patch

import pytest
import pyvoro2.api as api3
import pyvoro2.planar.api as api2
from pyvoro2._internal import boundary_attribution as engine

from contact_comparison import compare, load_baseline, provenance


class Comparison:
    def __init__(self, baseline):
        self.baseline = baseline
        self.current = engine.attribute
        self.nodeid = None
        self.calls = []

    def pytest_runtest_setup(self, item):
        self.nodeid = item.nodeid

    def attribute(self, evidence, contact_tol=None):
        before = pickle.dumps(evidence)
        # Tests may deliberately change the per-phase budget. Both engines
        # receive that same policy, including every exhausted-search control.
        self.baseline._WORK_LIMIT = engine._WORK_LIMIT
        base = self.baseline.attribute(evidence, contact_tol)
        candidate = self.current(evidence, contact_tol)
        signature = compare(base, candidate, evidence)
        assert pickle.dumps(evidence) == before
        self.calls.append(dict(test=self.nodeid, rows=len(base.rows),
                               tolerance=contact_tol, limit=engine._WORK_LIMIT,
                               signature=signature))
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
                 'tests/fuzz']
    comparison = Comparison(load_baseline(args.baseline))
    metadata = provenance(args.baseline)
    # Install before collection so direct test imports also use the wrapper.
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
