"""One quiet G1a exact-reuse workload; run identically on both revisions.

Example: python benchmarks/benchmark_contact_reuse.py cloud256 > cloud256.json
Timings have no pass/fail threshold. Operation counts use a separate invocation.
"""
import argparse
from dataclasses import asdict
import hashlib
from itertools import product
import json
import resource
import statistics
import sys
import time

import numpy as np
import pyvoro2 as pv
from pyvoro2._internal import boundary_attribution as engine


def workload(name):
    rng = np.random.default_rng(351)
    if name == 'molecular128':
        # Synthetic 64 heteronuclear diatomics; no experimental structure claimed.
        centers = 4*(np.array(list(product(range(4), repeat=3)))+.5)
        centers = centers + rng.uniform(-.15, .15, centers.shape)
        direction = rng.normal(size=centers.shape)
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        points = np.stack((centers-.565*direction, centers+.565*direction), axis=1)
        return points.reshape(-1, 3), pv.PeriodicCell(np.eye(3)*16), {
            'mode': 'power', 'radii': np.tile([1.7, 1.52], len(centers))}
    count = int(name.removeprefix('cloud'))
    basis = np.array([[1., 0, 0], [.15, 1., 0], [.05, .1, 1.]])
    points = rng.uniform(.05, .95, (count, 3)) @ basis
    weights = rng.uniform(-.05, .05, count)*count**(-2/3)
    return points, pv.PeriodicCell(basis), dict(mode='power', weights=weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=[
        'cloud64', 'cloud256', 'cloud1024', 'molecular128'])
    args = parser.parse_args()
    points, domain, options = workload(args.case)
    options.update(return_vertices=False, return_faces=False, return_adjacency=False)

    def run(contacts=True):
        return pv.compute(points, domain=domain,
                          contacts='reciprocal' if contacts else None,
                          boundary_measures=contacts, **options)

    run()  # untimed warmup
    samples, plain = [], []
    for _ in range(3):
        start = time.perf_counter()
        result = run()
        samples.append(time.perf_counter()-start)
        start = time.perf_counter()
        run(False)
        plain.append(time.perf_counter()-start)
    counts = dict(directed=0, whole_match=0)
    originals = engine.directed, engine._whole_match

    def directed(*args):
        counts['directed'] += 1
        return originals[0](*args)

    def whole(*args):
        counts['whole_match'] += 1
        return originals[1](*args)

    engine.directed, engine._whole_match = directed, whole
    caches = []
    cache_class = getattr(engine, '_SuccessfulRelations', None)
    if cache_class is not None:
        def capture_cache(limit):
            cache = cache_class(limit)
            caches.append(cache)
            return cache
        engine._SuccessfulRelations = capture_cache
    result = run()
    table = result.require_contacts()
    selected = tuple((ref, reciprocal, table.keys(reference=ref, reciprocal=reciprocal),
                      table.is_complete(reference=ref, reciprocal=reciprocal))
                     for ref, reciprocal in product(('anchor', 'effective'),
                                                    (False, True)))
    cache_entries = sum(len(c.relations) for c in caches)
    # Container/key/shift/map tuple storage, excluding shared occurrence tuples
    # and Python integer objects. RSS below also includes native/interpreter state.
    cache_bytes = sum(sys.getsizeof(c.relations) + sum(
        sys.getsizeof(k) + sys.getsizeof(k[2]) +
        (sys.getsizeof(v) if v is not None else 0)
        for k, v in c.relations.items()) for c in caches)
    import pyvoro2._core as core
    with open(core.__file__, 'rb') as binary:
        native_sha = hashlib.sha256(binary.read()).hexdigest()
    signature = hashlib.sha256()
    for row in table:
        signature.update(json.dumps(asdict(row), sort_keys=True).encode())
    signature.update(json.dumps(selected).encode())
    report = dict(case=args.case, python=sys.version, numpy=np.__version__,
                  package=pv.__file__, native=core.__file__, native_sha256=native_sha,
                  samples_s=samples, median_s=statistics.median(samples),
                  plain_samples_s=plain, counts=counts, rows=len(table.rows),
                  work=tuple(sum(r.search_work[k] for r in table) for k in (0, 1)),
                  signature=signature.hexdigest(),
                  issues={key: sum(key in r.issues for r in table)
                          for key in sorted({i for r in table for i in r.issues})},
                  cache_entries=cache_entries, cache_container_bytes=cache_bytes,
                  max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
