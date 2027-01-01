"""Canonical v5 model projection and validation with the public term constructors.

The row and site axes stay distinct even when their lengths coincide. The
private reader checks a plain report against itself. It cannot authenticate
the source data or replace the original observations in an application.
"""

from __future__ import annotations

from dataclasses import fields
import math

import numpy as np

from ._identity import (
    _bind_full_source,
    _fingerprint_payload,
    _observation_identity,
    _originating_observations,
    _source_identity,
)
from .constraints import SeparatorObservations
from .model import (
    _check_site_storage,
    ExponentialBoundaryPenalty,
    FitModel,
    FixedValue,
    HuberLoss,
    Interval,
    L2Regularization,
    ReciprocalBoundaryPenalty,
    SoftIntervalPenalty,
    SquaredLoss,
)
from .problem import _loss_space, _measurement_geometry


def _term_record(term, measurement, size):
    """Expand only row parameters, retaining broadcasts even at size zero."""
    record = {'kind': type(term).__name__}
    broadcast = {}
    for item in fields(term):
        name = item.name
        value = getattr(term, name)
        if isinstance(term, (Interval, FixedValue)) or (
            isinstance(term, SoftIntervalPenalty) and name != 'space'
        ):
            if isinstance(value, np.ndarray):
                value = value.tolist()
            else:
                broadcast[name] = value
                value = [value] * size
        record[name] = value
    record.setdefault('space', measurement)
    if isinstance(term, (Interval, FixedValue, SoftIntervalPenalty)):
        record['broadcast'] = broadcast
    return record


def _snapshot(model):
    obs = _originating_observations(model, context='report model')
    source = _source_identity(obs)
    n, m = obs.n_points, obs.n_constraints
    loss = _measurement_geometry(obs, _loss_space(obs, model))
    reg = model.regularization
    _check_site_storage(reg, n)
    # Preserve the input form even on a constant or empty site axis.
    scalar = reg.strength if isinstance(reg.strength, float) else None
    mismatch = _term_record(model.mismatch, obs.measurement, m)
    mismatch.update(
        target=loss.target.tolist(),
        alpha=[None if math.isinf(v) else v for v in loss.alpha.tolist()],
        beta=loss.beta.tolist(),
    )
    return {
        'source_fingerprint': None if source is None else source.fingerprint,
        'observation_fingerprint': _observation_identity(obs).fingerprint,
        'measurement': obs.measurement,
        'row_ids': list(_observation_identity(obs).row_ids),
        'site_i': obs.i.tolist(),
        'site_j': obs.j.tolist(),
        'delta': obs.delta.tolist(),
        'distance2': obs.distance2.tolist(),
        'target': obs.target.tolist(),
        'confidence': obs.confidence.tolist(),
        'mismatch': mismatch,
        'feasible': (
            None if model.feasible is None
            else _term_record(model.feasible, obs.measurement, m)
        ),
        'penalties': [
            _term_record(p, obs.measurement, m) for p in model.penalties
        ],
        'sites': {
            'index': list(range(n)),
            'ids': None if obs.ids is None else obs.ids.tolist(),
            'regularization': {
                'kind': 'L2Regularization',
                'scalar_strength': scalar,
                'strength': reg.strength.tolist() if scalar is None else [scalar] * n,
                'reference': None if reg.reference is None else reg.reference.tolist(),
            },
        },
    }


def _model_record(model: FitModel) -> dict:
    snapshot = _snapshot(model)
    return {
        'model': snapshot,
        'model_fingerprint': _fingerprint_payload({'model': snapshot}),
    }


def _read_term(record, choices):
    """Re-enter validation even for terms disabled on the entire selection."""
    cls = {c.__name__: c for c in choices}[record['kind']]
    args = {f.name: record[f.name] for f in fields(cls)}
    if cls in (Interval, FixedValue, SoftIntervalPenalty):
        args.update(record['broadcast'])
    return cls(**args)


def _read_rows(report, domain):
    """Recover the v1 identity from canonical connectors and caller indices."""
    source = report['source']
    rows = report['constraints']
    data = report['model']
    sites = data['sites']
    n, d = source['n_points'], source['dimension']
    if len(sites['index']) != n or len(sites['regularization']['strength']) != n:
        raise ValueError('inconsistent model site axis')
    if source['binding'] == 'bound' and sites['ids'] != source['ids']:
        raise ValueError('inconsistent model site IDs')

    def column(key):
        return [r[key] for r in rows]

    # Empty native arrays retain their two-dimensional connector shapes.
    obs = SeparatorObservations(
        n_points=n, ids=sites['ids'], measurement=data['measurement'],
        i=data['site_i'], j=data['site_j'], target=data['target'],
        confidence=data['confidence'], distance=column('distance'),
        distance2=data['distance2'], target_fraction=column('target_fraction'),
        target_position=column('target_position'), input_index=column('input_index'),
        explicit_shift=column('explicit_shift') if rows else np.empty(0, bool),
        shifts=column('shift') if rows else np.empty((0, d), np.int64),
        delta=data['delta'] if rows else np.empty((0, d)), warnings=(),
    )
    identity = _observation_identity(obs)
    if identity.fingerprint != report['observation_set']['fingerprint']:
        raise ValueError('inconsistent model observation identity')
    if source['binding'] == 'bound':
        # A valid source fingerprint alone does not establish that its points
        # and domain actually produce these ordered, oriented connectors.
        points = np.asarray(source['points'], dtype=np.float64).reshape(n, d)
        _bind_full_source(obs, points, domain)
        if _source_identity(obs).fingerprint != source['fingerprint']:
            raise ValueError('inconsistent model geometry source')
    labels = obs.pair_labels(use_ids=report['use_ids'])
    for k, row in enumerate(rows):
        if (
            row['row_id'] != identity.row_ids[k]
            or row['site_i'] != labels[0][k] or row['site_j'] != labels[1][k]
            or row['target'] != obs.target[k] or row['confidence'] != obs.confidence[k]
            or row['distance'] != obs.distance[k]
            or row['target_fraction'] != obs.target_fraction[k]
            or row['target_position'] != obs.target_position[k]
        ):
            raise ValueError('inconsistent model observation row')
    return obs


def _verified_model(report, domain) -> FitModel:
    """Check all columns, resolved units, domains and scalar expansions."""
    data = report['model']
    obs = _read_rows(report, domain)
    regularization = data['sites']['regularization']
    scalar = regularization['scalar_strength']
    hard = data['feasible']
    model = FitModel(
        _read_term(data['mismatch'], (SquaredLoss, HuberLoss)),
        feasible=None if hard is None else _read_term(hard, (Interval, FixedValue)),
        penalties=tuple(_read_term(p, (
            SoftIntervalPenalty, ExponentialBoundaryPenalty, ReciprocalBoundaryPenalty,
        )) for p in data['penalties']),
        regularization=L2Regularization(
            regularization['strength'] if scalar is None else scalar,
            regularization['reference'],
        ),
    ).bind(obs)
    expected = _snapshot(model)
    # In Python 1 == True. Compare the typed encoding as well as the contents.
    if data != expected or not (
        _fingerprint_payload({'model': data}) == report['model_fingerprint']
        == _fingerprint_payload({'model': expected})
    ):
        raise ValueError('inconsistent separator model snapshot')
    return model
