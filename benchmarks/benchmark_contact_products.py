"""Quiet paired P1 product/consumer measurements against accepted P2.

Timings, call instrumentation and Python allocation tracing are separate.
Run with one CPU and BLAS/OpenMP thread, without concurrent tests/builds.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
import gc
import copy
import gzip
import importlib
import json
from pathlib import Path
import pickle
import random
import statistics
import time
import tracemalloc
from unittest.mock import patch

import numpy as np
import pyvoro2.api as api3
import pyvoro2.planar.api as api2
from pyvoro2._internal import boundary_attribution as engine
from pyvoro2._internal import contact_geometry
from pyvoro2._internal.realization_reference import RealizationReference

from benchmark_contact_acceleration import fixture
from contact_comparison import compare, serialized, table_record
from contact_product_comparison import load_p2, product_provenance

CASES = ('spatial-box', 'planar-box-64', 'planar-periodic-96',
         'cloud64', 'molecular128', 'nearfcc')
PRODUCTS = {
    'measures': frozenset({'measures'}),
    'identity': frozenset({'identity'}),
    'identity_measures': frozenset({'identity', 'measures'}),
    'reciprocal': frozenset({'identity', 'reciprocal'}),
    'full': frozenset({'identity', 'reciprocal', 'measures'}),
}


def instrument(function, api):
    counts, seconds = Counter(), Counter()

    def wrapped(name, actual):
        def call(*args, **kwargs):
            counts[name] += 1
            start = time.perf_counter_ns()
            try:
                return actual(*args, **kwargs)
            finally:
                seconds[name] += (time.perf_counter_ns()-start)/1e9
        return call

    core = api._require_core2d() if api is api2 else api._require_core()
    targets = [(engine, n) for n in ('OwnerGeometry', '_eligible', '_wall',
               '_local_box', '_whole_match', 'directed', 'enumerate_box',
                                     'observed_measure', 'observed_measure_squared')]
    targets += [(api, 'capture_native_evidence'), (api, 'prepare_generators'),
                (api, 'attribute'), (engine, 'attribute'),
                (RealizationReference, 'shift_offset'),
                (contact_geometry, 'ldexp')]
    targets += [(core, n) for n in dir(core) if n.startswith('compute_')]
    with ExitStack() as stack:
        for module, name in targets:
            stack.enter_context(patch.object(
                module, name, wrapped(name, getattr(module, name))))
        result = function()
    return dict(calls=dict(counts), instrumented_seconds=dict(seconds)), result


def describe(result):
    if hasattr(result, 'contacts'):
        table = result.contacts
    else:
        table = result
    if table is None:
        return dict(products=[], rows=0, work=[0, 0])
    return dict(products=sorted(getattr(table, 'products', PRODUCTS['full'])),
                rows=len(table.rows),
                work=[sum(r.search_work[k] for r in table) for k in (0, 1)],
                issues=dict(Counter(i for r in table for i in r.issues)))


def paired(functions, repeat):
    keys, rng = list(functions), random.Random(179)
    samples, order = {k: [] for k in keys}, []
    for iteration in range(repeat+1):
        rng.shuffle(keys)
        order.append(keys.copy())
        for key in keys:
            gc.collect()
            start = time.perf_counter_ns()
            value = functions[key]()
            elapsed = (time.perf_counter_ns()-start)/1e9
            del value
            if iteration:
                samples[key].append(elapsed)
    return dict(raw_seconds=samples, medians_seconds={
        k: statistics.median(v) for k, v in samples.items()},
        execution_order_including_warmup=order)


def baseline_domain(domain):
    module = importlib.import_module(domain.__class__.__module__.replace(
        'pyvoro2', 'pyvoro2._g1p_p2', 1))
    cls = getattr(module, type(domain).__name__)
    if hasattr(domain, 'bounds'):
        return cls(domain.bounds, **({'periodic': domain.periodic}
                   if hasattr(domain, 'periodic') else {}))
    return cls(domain.vectors, origin=domain.origin)


def run_case(name, baseline, repeat, output):
    api, points, domain, options = fixture(name)
    local_options = dict(options, return_geometry=False)
    # The pinned reference package still takes the individual geometry flags.
    options.update(return_vertices=False, return_adjacency=False,
                   **{'return_edges' if api is api2 else 'return_faces': False})
    base_api = importlib.import_module('pyvoro2._g1p_p2.' + (
        'planar.api' if api is api2 else 'api'))
    base_domain = baseline_domain(domain)
    retained = api.compute(points, domain=domain, contacts='retain', **local_options)
    evidence = retained._contact_capture.evidence
    base = baseline.attribute(evidence)
    full = copy.copy(retained).derive_contacts('reciprocal', measures=True)
    signature = compare(base, full, evidence)
    # Full API comparison also checks identical native capture and public calls.
    base_public = base_api.compute(points, domain=base_domain,
                                   return_contacts=True, **options)
    assert serialized(table_record(base_public.contacts)
                      ) == serialized(table_record(full))
    for key, products in PRODUCTS.items():
        table = engine.attribute(evidence, products=products)
        for old, new in zip(base, table):
            if 'identity' in products:
                assert all(asdict(old)[field] == asdict(new)[field] for field in (
                    'adjacent_cell', 'anchor_shift', 'effective_shift', 'wall'))
        if 'identity' in products:
            assert table.derive_contacts('reciprocal', measures=True).rows == full.rows
    with gzip.open(output/f'{name}.capture.pickle.gz', 'wb') as stream:
        stream.write(pickle.dumps(evidence))
    with gzip.open(output/f'{name}.rows.json.gz', 'wt') as stream:
        stream.write(serialized(table_record(base)))
    # Each deferred sample includes a shallow fork of pristine retained state.
    functions = {
        'p2:plain': lambda: base_api.compute(points, domain=base_domain, **options),
        'p2:capture': lambda: base_api._compute_with_native_evidence(
            points, domain=base_domain, **options),
        'p2:attribute': lambda: baseline.attribute(evidence),
        'p2:full': lambda: base_api.compute(points, domain=base_domain,
                                            return_contacts=True, **options),
        'plain': lambda: api.compute(points, domain=domain, **local_options),
        'retain': lambda: api.compute(
            points, domain=domain, contacts='retain', **local_options),
        'deferred': lambda: copy.copy(retained).derive_contacts(
            'identity').derive_contacts('reciprocal').derive_contacts(measures=True),
    }
    for label, products in PRODUCTS.items():
        product = ('reciprocal' if 'reciprocal' in products else
                   'identity' if 'identity' in products else None)
        functions[label] = lambda p=product, m='measures' in products: api.compute(
            points, domain=domain, contacts=p, boundary_measures=m, **local_options)
        functions['attribute:' +
                  label] = lambda p=products: engine.attribute(evidence, products=p)
    timing = paired(functions, repeat)
    instrumentation = {}
    for label in ('plain', 'retain', *PRODUCTS, 'deferred'):
        record, value = instrument(functions[label], api)
        record.update(describe(value))
        instrumentation[label] = record
    for label in ('plain', 'retain'):
        assert instrumentation[label]['calls'].get('attribute', 0) == 0
    assert instrumentation['plain']['calls'].get('capture_native_evidence', 0) == 0
    assert instrumentation['measures']['calls'].get('OwnerGeometry', 0) == 0
    assert instrumentation['identity']['calls'].get('ldexp', 0) == 0
    assert not any(n.startswith('compute_')
                   for n in instrumentation['deferred']['calls'])
    allocations = {}
    for label in ('plain', 'retain', 'measures', 'identity',
                  'full', 'p2:full', 'deferred'):
        gc.collect()
        tracemalloc.start()
        value = functions[label]()
        live, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        allocations[label] = dict(retained_python_bytes=live, peak_python_bytes=peak)
        del value
    return dict(case=name, sites=len(points), rows=len(full.rows), signature=signature,
                full_product_equal=True,
                evidence_pickle_bytes=len(pickle.dumps(evidence)),
                instrumentation=instrumentation,
                python_allocations=allocations, **timing)


def inverse_case(baseline, repeat):
    from pyvoro2.inverse.separator import (
        match_realized_pairs, resolve_separator_observations,
    )
    api, points, domain, options = fixture('spatial-box')
    p2_inverse = importlib.import_module('pyvoro2._g1p_p2.inverse.separator')
    base_domain = baseline_domain(domain)
    # All positive observed pairs, so this is a genuine complete Boolean check.
    table = api.compute(points, domain=domain, contacts='identity').contacts
    observations = [(i, j, .5) for i, j, _ in table.keys(reference='effective')]
    current_obs = resolve_separator_observations(points, observations, domain=domain)
    base_obs = p2_inverse.resolve_separator_observations(
        points, observations, domain=base_domain)
    # Each deferred sample includes a shallow fork of pristine retained state.
    functions = {
        'p1:boolean_inverse': lambda: match_realized_pairs(
            points, domain=domain, constraints=current_obs, weights=np.zeros(
                len(points)),
            tessellation_check='none', return_boundary_measure=False,
            return_tessellation_diagnostics=False, return_cells=False),
        'p2:boolean_inverse': lambda: p2_inverse.match_realized_pairs(
            points, domain=base_domain, constraints=base_obs, weights=np.zeros(
                len(points)),
            tessellation_check='none', return_boundary_measure=False,
            return_tessellation_diagnostics=False, return_cells=False),
    }
    first, second = [f() for f in functions.values()]
    assert first.to_records(current_obs) == second.to_records(base_obs)
    instrumentation, _ = instrument(functions['p1:boolean_inverse'], api3)
    assert instrumentation['calls'].get('observed_measure', 0) == 0
    assert instrumentation['calls'].get('_whole_match', 0) == 0
    return dict(case='boolean-inverse-spatial64', rows=len(observations), equal=True,
                instrumentation=instrumentation, **paired(functions, repeat))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--case', choices=CASES, action='append')
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('--repeat must be positive')
    baseline = load_p2(args.baseline)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = product_provenance(args.baseline)
    for name in args.case or CASES:
        report = run_case(name, baseline, args.repeat, args.output)
        report['provenance'] = metadata
        (args.output/f'{name}.json').write_text(json.dumps(report, indent=2)+'\n')
        print(name, report['medians_seconds'], flush=True)
    report = inverse_case(baseline, args.repeat)
    report['provenance'] = metadata
    (args.output/'inverse.json').write_text(json.dumps(report, indent=2)+'\n')
    print('inverse', report['medians_seconds'], flush=True)


if __name__ == '__main__':
    main()
