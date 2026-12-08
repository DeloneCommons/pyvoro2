"""Paired G1p-P2 full-product timings; no permanent wall-clock acceptance gate.

Use the same fresh native build for both Python engines. Run without concurrent
tests/builds; setup, differential comparisons and allocation tracing are untimed.
"""
import argparse
from collections import Counter
import gc
import gzip
from itertools import product
import json
from pathlib import Path
import pickle
import random
import statistics
import time
import tracemalloc
from unittest.mock import patch

import numpy as np
import pyvoro2 as pv
import pyvoro2.api as api3
import pyvoro2.planar as pp
import pyvoro2.planar.api as api2
from pyvoro2._internal import boundary_attribution as candidate

from benchmark_contact_reuse import workload
from contact_comparison import (
    compare, load_baseline, provenance, serialized, table_record,
)


CASES = ('cloud64', 'cloud256', 'molecular128', 'spatial-box',
         'planar-box-64', 'planar-periodic-96', 'nearfcc')


def fixture(name):
    """Exact D0 fixture definitions, reusing the maintained molecular/cloud input."""
    rng = np.random.default_rng(351)
    if name.startswith('cloud') or name == 'molecular128':
        points, domain, options = workload(name)
        return api3, points, domain, options
    if name.startswith('planar'):
        n = int(name.rsplit('-', 1)[1])
        points = rng.uniform(.05, .95, (n, 2))
        if 'box' in name:
            return api2, points, pp.Box(((0., 1.),)*2), {}
        return api2, points, pp.RectangularCell(((0., 1.),)*2, periodic=(True, True)), {
            'mode': 'power', 'weights': rng.uniform(-.015, .025, n)}
    if name == 'spatial-box':
        return api3, rng.uniform(.05, .95, (64, 3)), pv.Box(((0., 1.),)*3), {}
    motif = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    points = np.concatenate([motif+o for o in product((0, 1), repeat=3)])
    points += np.random.default_rng(0).normal(size=points.shape)*1e-8
    return api3, points, pv.PeriodicCell(np.eye(3)*2), {
        'mode': 'power', 'weights': np.zeros(len(points))}


def run_case(name, baseline, repeats, output, memory):
    api, points, domain, options = fixture(name)
    options.update(return_vertices=False, return_adjacency=False,
                   **{'return_edges' if api is api2 else 'return_faces': False})
    _, evidence = api._compute_with_native_evidence(points, domain=domain, **options)
    before = pickle.dumps(evidence)
    base = baseline.attribute(evidence)
    result = candidate.attribute(evidence)
    signature = compare(base, result, evidence)
    assert before == pickle.dumps(evidence)
    with gzip.open(output/f'{name}.rows.json.gz', 'wt') as stream:
        stream.write(serialized(table_record(base)))
    with gzip.open(output/f'{name}.capture.pickle.gz', 'wb') as stream:
        stream.write(before)

    def graph():
        table = api.compute(points, domain=domain, return_contacts=True,
                            **options).require_contacts()
        return (table.keys(reference='effective'),
                table.is_complete(reference='effective'))

    functions = dict(
        plain=lambda: api.compute(points, domain=domain, **options),
        capture=lambda: api._compute_with_native_evidence(
            points, domain=domain, **options),
        full=lambda: api.compute(points, domain=domain, return_contacts=True,
                                 **options),
        graph=graph)
    engines = dict(base=baseline, candidate=candidate)
    keys = list(product(engines, ('plain', 'capture', 'attribute', 'full', 'graph')))
    samples = {f'{mode}:{operation}': [] for mode, operation in keys}
    order = []
    rng = random.Random(772)
    for iteration in range(repeats+1):
        rng.shuffle(keys)
        order.append([f'{mode}:{operation}' for mode, operation in keys])
        for mode, operation in keys:
            function = (lambda: engines[mode].attribute(evidence)) if (
                operation == 'attribute') else functions[operation]
            with patch.object(api, 'attribute', engines[mode].attribute):
                gc.collect()
                start = time.perf_counter_ns()
                answer = function()
                elapsed = (time.perf_counter_ns()-start)/1e9
                del answer
            if iteration:
                samples[f'{mode}:{operation}'].append(elapsed)
    allocations = {}
    if memory:
        for mode in engines:
            with patch.object(api, 'attribute', engines[mode].attribute):
                gc.collect()
                tracemalloc.start()
                answer = functions['full']()
                live, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                assert answer.require_contacts().rows == result.rows
                del answer
            allocations[mode] = dict(retained_python_bytes=live, peak_python_bytes=peak)
    return dict(case=name, sites=len(points), rows=len(base.rows), signature=signature,
                evidence_pickle_bytes=len(before), raw_seconds=samples,
                medians_seconds={key: statistics.median(v)
                                 for key, v in samples.items()},
                execution_order_including_warmup=order, python_allocations=allocations,
                work=[sum(row.search_work[k] for row in base) for k in (0, 1)],
                issues=dict(Counter(issue for row in base for issue in row.issues)),
                full_product_equal=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', choices=CASES, action='append')
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--memory', action='store_true')
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('--repeat must be positive')
    baseline = load_baseline(args.baseline)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = provenance(args.baseline)
    for name in args.case or CASES:
        report = run_case(name, baseline, args.repeat, args.output, args.memory)
        report['provenance'] = metadata
        report['method'] = ('One shuffled warmup round, seeded shuffled paired rounds; '
                            'GC collected before and enabled during calls. Patching, '
                            'comparison and tracemalloc outside quiet timings. '
                            'Identical fresh native binaries, input and flags.')
        (args.output/f'{name}.json').write_text(json.dumps(report, indent=2)+'\n')
        print(name, report['medians_seconds'], flush=True)


if __name__ == '__main__':
    main()
