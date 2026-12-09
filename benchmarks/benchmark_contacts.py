"""Reproducible G1a workload measurements; no timing pass/fail thresholds.

The difficult basis is frame-admitted arithmetic stress only. Native
container construction is deliberately not part of that stress probe.
"""

import json
import pickle
import platform
import sys
import time
import statistics
import warnings
import tracemalloc
from collections import Counter
from fractions import Fraction as F
import numpy as np
import pyvoro2 as pv
import pyvoro2.planar as p2
from pyvoro2._internal.lattice_box import enumerate_box, WorkAllowance, SearchIncomplete
from pyvoro2._internal.spatial.domain_geometry import _NativePeriodicSnapshot


def main():
    rng = np.random.default_rng(351)
    cases = []
    for dim, api in [(2, p2), (3, pv)]:
        points = rng.uniform(0.05, 0.95, (64, dim))
        for periodic in [False, True]:
            domain = (
                (
                    p2.RectangularCell(((0.0, 1.0),) * 2, periodic=(True, True))
                    if dim == 2
                    else pv.PeriodicCell(np.eye(3))
                )
                if periodic
                else api.Box(((0.0, 1.0),) * dim)
            )
            for power in [False, True]:
                opts = (
                    dict(mode='power', weights=rng.uniform(-0.015, 0.025, len(points)))
                    if power
                    else {}
                )
                cases.append(
                    (
                        f'{dim}d-cloud64-'
                        + ('periodic' if periodic else 'box')
                        + '-'
                        + ('power' if power else 'standard'),
                        api,
                        points,
                        domain,
                        opts,
                    )
                )
    for name, points in [
        ('BCC', [[0, 0, 0], [0.5, 0.5, 0.5]]),
        ('FCC', [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]),
    ]:
        cases.append((name, pv, points, pv.PeriodicCell(np.eye(3)), {}))
    records = []
    for name, api, points, domain, opts in cases:
        times = {}
        for want in [False, True]:
            samples = []
            for repeat in range(3):
                start = time.perf_counter()
                result = api.compute(
                    points, domain=domain, contacts='reciprocal' if want else None,
                    boundary_measures=want, **opts
                )
                samples.append(time.perf_counter() - start)
            times[want] = statistics.median(samples)
        table = result.require_contacts()
        issues = Counter(i for r in table for i in r.issues)
        records.append(
            dict(
                name=name,
                plain_s=times[False],
                contacts_s=times[True],
                overhead=times[True] / times[False],
                rows=len(table.rows),
                reciprocal_work=sum(r.search_work[0] for r in table),
                local_work=sum(r.search_work[1] for r in table),
                max_row_work=max((max(r.search_work) for r in table), default=0),
                issues=dict(issues),
                anchor_complete=table.is_complete(reference='anchor'),
                reciprocal_complete=table.is_complete(
                    reference='anchor', reciprocal=True
                ),
                table_pickle_bytes=len(pickle.dumps(table)),
            )
        )
    # Traced Python allocation peak includes temporary exact arithmetic and raw output.
    name, api, points, domain, opts = cases[6]
    tracemalloc.start()
    result = api.compute(points, domain=domain, contacts='reciprocal',
                         boundary_measures=True, **opts)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    M = 524288
    basis = ((M, 0.0, 0.0), (M - 1, 1 / M, 0.0), (0.0, 0.0, 1.0))
    with warnings.catch_warnings(record=True) as caught:
        frame = _NativePeriodicSnapshot.from_raw(vectors=basis, origin=(0.0, 0.0, 0.0))
    work = WorkAllowance(100000)
    leaves = 0
    start = time.perf_counter()
    try:
        for c in enumerate_box(
            tuple(tuple(F(v) for v in row) for row in basis),
            (True,) * 3,
            ((F(1, 4), F(3, 4)), (F(-1, 2), F(1, 2)), (F(0), F(0))),
            work,
        ):
            leaves += 1
        status = 'complete'
    except SearchIncomplete:
        status = 'incomplete'
    stress = dict(
        basis=basis,
        frame_params=frame.params,
        warnings=[str(w.message) for w in caught],
        work=work.used,
        leaves=leaves,
        status=status,
        seconds=time.perf_counter() - start,
        native_executed=False,
    )
    report = dict(
        python=sys.version,
        platform=platform.platform(),
        numpy=np.__version__,
        repeats=3,
        records=records,
        memory=dict(case=name, current_bytes=current, peak_bytes=peak),
        stress=stress,
    )
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
