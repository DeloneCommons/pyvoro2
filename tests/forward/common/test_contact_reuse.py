"""Successful exact-relation reuse cannot alter search evidence or accounting."""
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from pyvoro2._internal import boundary_attribution as engine
from pyvoro2._internal.native_evidence import NativeBoundary
from test_contacts import square_evidence
from test_contact_science import roots_evidence
from test_native_evidence import setup_case


def signature(table):
    # Dataclass equality includes every row field and the complete local pool.
    return (tuple(sorted(table.rows, key=lambda r: r.occurrence)), tuple(
        (table.keys(reference=ref, reciprocal=reciprocal),
         tuple(r.occurrence for r in sorted(table.incomplete(
             reference=ref, reciprocal=reciprocal), key=lambda r: r.occurrence)),
         table.is_complete(reference=ref, reciprocal=reciprocal))
        for ref, reciprocal in product(('anchor', 'effective'), (False, True))))


def evidence_case(kind):
    ev = square_evidence()
    if kind == 'ordinary':
        return ev
    if kind in ('roots', 'ambiguous_roots'):
        return roots_evidence(kind == 'roots')
    if kind == 'hidden':
        g = replace(ev.generators[1], computed=False, boundaries=(), local_vertices=())
        return replace(ev, generators=(ev.generators[0], g))
    if kind in ('duplicate', 'degenerate'):
        g = ev.generators[1]
        mate = next(b for b in g.boundaries if b.native_label == 0)
        boundary = (replace(mate, ordinal=8) if kind == 'duplicate' else
                    NativeBoundary(8, (0, 0), 0))
        return replace(ev, generators=(ev.generators[0], replace(
            g, boundaries=g.boundaries+(boundary,))))
    if kind == 'self':
        api, domain, _ = setup_case(3, 'rectangle', (True,)*3)
        return api._compute_with_native_evidence([[.5]*3], domain=domain)[1]
    api, domain, points = setup_case(3, 'periodic', 1)
    if kind == 'near_symmetric':
        import pyvoro2 as pv
        motif = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
        points = np.concatenate([motif+offset for offset in product((0, 1), repeat=3)])
        points += np.random.default_rng(42).normal(size=points.shape)*1e-8
        domain = pv.PeriodicCell(np.eye(3)*2)
    return api._compute_with_native_evidence(
        points, domain=domain, mode='power', weights=np.zeros(len(points)))[1]


def test_each_unique_combined_relation_is_evaluated_once(monkeypatch):
    counts = dict(directed=0, whole=0)
    original_directed, original_whole = engine.directed, engine._whole_match

    def directed(*args):
        counts['directed'] += 1
        return original_directed(*args)

    def whole(*args):
        counts['whole'] += 1
        return original_whole(*args)

    monkeypatch.setattr(engine, 'directed', directed)
    monkeypatch.setattr(engine, '_whole_match', whole)
    table = engine.attribute(square_evidence())
    table.require_complete(reference='anchor', reciprocal=True)
    assert counts == dict(directed=2, whole=1)


@pytest.mark.parametrize('kind', [
    'ordinary', 'roots', 'ambiguous_roots', 'hidden', 'duplicate', 'degenerate',
    'self', 'near_symmetric'])
@pytest.mark.parametrize('limit', [0, 1, 2, 3, 4, 8, 100000])
@pytest.mark.parametrize('reverse', [False, True])
def test_reuse_preserves_full_rows_graphs_completeness_and_work(
        monkeypatch, kind, limit, reverse):
    ev = evidence_case(kind)
    if reverse:
        ev = replace(ev, generators=tuple(
            replace(g, boundaries=g.boundaries[::-1]) for g in ev.generators))
    monkeypatch.setattr(engine, '_WORK_LIMIT', limit)
    cached = engine.attribute(ev)
    cache_class = engine._SuccessfulRelations
    monkeypatch.setattr(engine, '_SuccessfulRelations', lambda _: cache_class(0))
    uncached = engine.attribute(ev)
    assert signature(cached) == signature(uncached)


def test_relation_key_reversal_slots_and_retained_bound():
    cache = engine._SuccessfulRelations(1)
    a, b = (4, 2), (9, 3)
    shift = (2**80, 0, -3)
    reverse = tuple(-x for x in shift)
    cache.remember(a, b, shift, (2, 0, 1))
    assert cache.get(a, b, shift) == (True, (2, 0, 1))
    assert cache.get(b, a, reverse) == (True, (1, 2, 0))
    assert cache.get(b, a, shift) == (False, None)
    cache.remember(a, b, (0, 0, 1), None)
    assert len(cache.relations) == 1
    assert cache.get(a, b, (0, 0, 1)) == (False, None)
    nonunique = engine._SuccessfulRelations(1)
    nonunique.remember(a, b, shift, None)
    assert nonunique.get(b, a, reverse) == (True, None)
