"""Quiet paired P3 confirmation; instrumentation and allocations run separately."""
import argparse
from collections import Counter
from contextlib import ExitStack
from fractions import Fraction as F
import gc
import copy
import gzip
import importlib
import json
import os
from pathlib import Path
import pickle
import random
import statistics
import time
import tracemalloc
from unittest.mock import patch

import pyvoro2.api as api3
import pyvoro2.planar.api as api2
from pyvoro2._internal import boundary_attribution as engine
from pyvoro2._internal import contact_geometry as geometry

from benchmark_contact_acceleration import CASES, fixture
from contact_preparation_comparison import (
    PACKAGE, PRODUCTS, baseline_domain, canonical, compare, load_p1, native_record,
    preparation_provenance, record,
)


def paired(functions, repeat, adjacent=False):
    keys, rng = list(functions), random.Random(181)
    samples, order = {k: [] for k in keys}, []
    for iteration in range(repeat+1):
        if adjacent:
            groups = {}
            for key in functions:
                groups.setdefault(key.partition(':')[2], []).append(key)
            operations = list(groups)
            rng.shuffle(operations)
            keys = []
            for operation in operations:
                rng.shuffle(groups[operation])
                keys.extend(groups[operation])
        else:
            rng.shuffle(keys)
        order.append(keys.copy())
        for key in keys:
            gc.collect()
            wall, cpu = time.perf_counter_ns(), time.process_time_ns()
            value = functions[key]()
            elapsed = dict(wall=(time.perf_counter_ns()-wall)/1e9,
                           cpu=(time.process_time_ns()-cpu)/1e9)
            del value
            if iteration:
                samples[key].append(elapsed)
    return dict(raw_seconds=samples, medians_seconds={
        k: {clock: statistics.median(s[clock] for s in v) for clock in ('wall', 'cpu')}
        for k, v in samples.items()}, execution_order_including_warmup=order,
        adjacent_variant_pairs=adjacent)


def instrument(function, eng, geom, api):
    calls = Counter()

    def wrapped(name, actual):
        def call(*args, **kwargs):
            calls[name] += 1
            if name == 'integral_vectors':
                calls['aligned_coordinate_count'] += sum(len(p) for p in args[0])
            return actual(*args, **kwargs)
        return call

    targets = [(eng, n) for n in ('OwnerGeometry', '_eligible', '_whole_match',
               'directed', 'observed_measure', 'observed_measure_squared')]
    targets += [(geom, 'integral_vectors'), (eng, 'integral_vectors'),
                (geom, 'vector'), (eng, 'vector'), (geom, 'ldexp'),
                (api, 'capture_native_evidence')]
    core = api._require_core2d() if api.__name__.endswith('planar.api') else (
        api._require_core())
    targets += [(core, n) for n in dir(core) if n.startswith('compute_')]
    if hasattr(geom, 'PreparedBoundary'):
        targets += [(geom.PreparedBoundary, 'from_owner')]
    with ExitStack() as stack:
        for module, name in targets:
            stack.enter_context(patch.object(
                module, name, wrapped(name, getattr(module, name))))
        value = function()
    return dict(calls), value


def allocations(function):
    # Collect dead containers before both readings. Retained bytes describe a
    # live result, not interpreter free lists. Native allocations are untraced.
    gc.collect()
    tracemalloc.start()
    value = function()
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    retained, _ = tracemalloc.get_traced_memory()
    del value
    gc.collect()
    released, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return dict(retained_python_bytes=retained, peak_python_bytes=peak,
                after_result_release_bytes=released)


def setup(name, baseline, output):
    api, points, domain, options = fixture(name)
    local_options = dict(options, return_geometry=False)
    # The pinned reference package still takes the individual geometry flags.
    options.update(return_vertices=False, return_adjacency=False,
                   **{'return_edges' if api is api2 else 'return_faces': False})
    base_api = importlib.import_module(PACKAGE + (
        '.planar.api' if api is api2 else '.api'))
    base_domain = baseline_domain(domain)
    retained = api.compute(points, domain=domain, contacts='retain', **local_options)
    base_retained = base_api.compute(points, domain=base_domain,
                                     contacts='retain', **options)
    evidence = retained._contact_capture.evidence
    assert native_record(evidence) == native_record(
        base_retained._contact_capture.evidence)
    before = pickle.dumps(evidence)
    functions, signatures, rows = {}, {}, {}
    for label, products in PRODUCTS.items():
        old = baseline.attribute(evidence, products=products)
        new = engine.attribute(evidence, products=products)
        signatures[label] = compare(old, new)
        rows[label] = record(new)
        old_full = old.derive_contacts('reciprocal', measures=True)
        new_full = new.derive_contacts('reciprocal', measures=True)
        compare(old_full, new_full)
    assert pickle.dumps(evidence) == before
    variants = (('p1', baseline, base_api, base_domain), ('p3', engine, api, domain))
    for label, eng, public, dom in variants:
        for product in ('plain', 'retain', *PRODUCTS):
            requested = PRODUCTS.get(product, ())
            contact = ('retain' if product == 'retain' else
                       'reciprocal' if 'reciprocal' in requested else
                       'identity' if 'identity' in requested else None)
            functions[label+':'+product] = (
                lambda p=public, d=dom, c=contact, m='measures' in requested,
                opts=options if label == 'p1' else local_options:
                p.compute(points, domain=d, contacts=c, boundary_measures=m, **opts))
            if requested:
                functions[label+':attribute:'+product] = (
                    lambda e=eng, r=requested: e.attribute(evidence, products=r))
        # Each deferred sample includes a shallow fork of pristine retained state.
        functions[label+':deferred'] = (
            lambda r=base_retained if label == 'p1' else retained:
            copy.copy(r).derive_contacts('identity').derive_contacts('reciprocal')
            .derive_contacts(measures=True))
    for label in PRODUCTS:
        a, b = functions['p1:'+label](), functions['p3:'+label]()
        compare(a.contacts, b.contacts, identical=False)
        assert native_record(a.contacts._evidence) == native_record(
            b.contacts._evidence)
    with gzip.open(output/f'{name}.rows.json.gz', 'wt') as stream:
        json.dump(rows, stream)
    with gzip.open(output/f'{name}.capture.pickle.gz', 'wb') as stream:
        stream.write(before)
    description = dict(case=name, sites=len(points), rows=len(new.rows),
                       signatures=signatures, native_observations_equal=True,
                       options=canonical(options),
                       work=[sum(r.search_work[k] for r in new) for k in (0, 1)],
                       issues=dict(Counter(i for r in new for i in r.issues)))
    return functions, description, api, base_api


def inverse(baseline, repeat, phase, adjacent=False):
    current = importlib.import_module('pyvoro2.inverse.separator')
    original = importlib.import_module(PACKAGE+'.inverse.separator')
    _, points, domain, options = fixture('cloud64')
    functions, records = {}, {}
    for label, mod, dom in (('p1', original, baseline_domain(domain)),
                            ('p3', current, domain)):
        obs = mod.resolve_separator_observations(
            points, [(i, i+1, .5) for i in range(len(points)-1)], domain=dom)
        functions[label] = lambda m=mod, d=dom, o=obs: m.match_realized_pairs(
            points, domain=d, constraints=o, weights=options['weights'],
            tessellation_check='none', unaccounted_pair_check='none',
            return_boundary_measure=False, return_tessellation_diagnostics=False,
            return_cells=False)
        records[label] = canonical(functions[label]().to_records(obs))
    assert records['p1'] == records['p3']
    result = dict(case='boolean-inverse-cloud64', observations=63,
                  outputs=records, all_equal=True)
    if phase == 'timing':
        result.update(paired(functions, repeat, adjacent))
    else:
        calls, _ = instrument(functions['p3'], engine, geometry, api3)
        assert not calls.get('ldexp', 0) and not calls.get('observed_measure', 0)
        result['calls'] = calls
    return result


def mixed_scales(baseline, base_geometry, repeat):
    """Include preparation and both predicates, with an off-boundary exponent.

    Batch 100 fresh operations per sample to resolve these small exact controls.
    The matched boundary needs scale 15 regardless of the owner-only exponent.
    """
    results = []
    for exponent in (0, -80, -600, -1074):
        first = ((F(1, 3), -F(1, 5)), (F(1, 3), F(1, 5)))
        second = ((-F(1, 3), F(1, 5)), (-F(1, 3), -F(1, 5)))
        connector = (F(2, 3), F(0))

        def operation(eng, geom, prepared):
            a = geom.OwnerGeometry(first + ((0, 2.**exponent),), 0)
            b = geom.OwnerGeometry(second + ((0, F(1, 7)),), 0)
            left = geom.PreparedBoundary.from_owner(a, (0, 1)) if prepared else first
            right = geom.PreparedBoundary.from_owner(b, (0, 1)) if prepared else second
            assert geom.directed(a, left, connector, 0)
            assert geom.directed(b, right, tuple(-x for x in connector), 0)
            assert eng._whole_match(left, right, connector, F(0)) == (True, (1, 0))
            if prepared:
                assert left.aligned[0] == right.aligned[0] == 15

        def batch(eng, geom, prepared):
            for _ in range(100):
                operation(eng, geom, prepared)

        functions = {'p1': lambda: batch(baseline, base_geometry, False),
                     'p3': lambda: batch(engine, geometry, True)}
        results.append(dict(exponent=exponent, batch_size=100,
                            whole_match_scale=15, **paired(functions, repeat)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--cpu', type=int)
    parser.add_argument('--case', choices=CASES, action='append')
    parser.add_argument('--phase', choices=('timing', 'instrument', 'memory'),
                        default='timing')
    parser.add_argument('--inverse', action='store_true')
    parser.add_argument('--mixed-scales', action='store_true')
    parser.add_argument('--confirm', action='store_true',
                        help='Adjacent P1/P3 whole-call pairs; omit deferred timings')
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('--repeat must be positive')
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    baseline = load_p1(args.baseline)
    base_geometry = importlib.import_module(PACKAGE+'._internal.contact_geometry')
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.case or CASES:
        functions, report, api, base_api = setup(name, baseline, args.output)
        if args.phase == 'timing':
            if args.confirm:
                functions = {k: v for k, v in functions.items() if k.partition(':')[2]
                             in ('plain', 'retain', 'measures', 'identity',
                                 'reciprocal', 'full')}
            report.update(paired(functions, args.repeat, args.confirm))
        elif args.phase == 'instrument':
            report['calls'] = {}
            for label, eng, geom, public in (('p1', baseline, base_geometry, base_api),
                                             ('p3', engine, geometry, api)):
                for product in ('plain', 'retain', *PRODUCTS, 'deferred'):
                    calls, _ = instrument(functions[label+':'+product],
                                          eng, geom, public)
                    report['calls'][label+':'+product] = calls
        else:
            report['allocations'] = {
                key: allocations(functions[key]) for key in (
                    f'{label}:{p}' for label in ('p1', 'p3')
                    for p in ('plain', 'retain', 'measures', 'identity', 'full'))}
        report['provenance'] = preparation_provenance(args.baseline)
        (args.output/f'{name}.{args.phase}.json').write_text(
            json.dumps(report, indent=2)+'\n')
        print(name, args.phase, report.get('medians_seconds', 'OK'), flush=True)
    if args.inverse:
        result = inverse(baseline, args.repeat, args.phase, args.confirm)
        result['provenance'] = preparation_provenance(args.baseline)
        (args.output/f'inverse.{args.phase}.json').write_text(
            json.dumps(result, indent=2)+'\n')
        print('inverse', result.get('medians_seconds', 'OK'), flush=True)
    if args.mixed_scales:
        result = dict(controls=mixed_scales(baseline, base_geometry, args.repeat),
                      provenance=preparation_provenance(args.baseline))
        (args.output/'mixed-scales.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
