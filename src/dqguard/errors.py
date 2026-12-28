"""Planted errors used while building the checks (the "dev" set).

Each error takes a clean batch, a random generator and a severity, and returns
a damaged copy. `TARGETS` names the column (or batch-level check) an alert must
point at for a catch to count as "for the right reason".

The held-out error types live in `fresh_errors.py`. That file was written only
after the checks and thresholds were committed, so it could not shape them.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np

from .batch import Batch, is_null

FRACTIONS = [0.01, 0.03, 0.10, 0.30]


def _pick(rng: np.random.Generator, n: int, frac: float) -> np.ndarray:
    k = max(1, int(round(frac * n)))
    return rng.choice(n, size=min(k, n), replace=False)


def null_spike(batch: Batch, rng, frac: float) -> Batch:
    """An upstream join stops filling `email` for a share of rows."""
    out = batch.copy()
    for i in _pick(rng, out.n_rows, frac):
        out.columns["email"][i] = ""
    return out


def unit_change(batch: Batch, rng, factor: float) -> Batch:
    """`amount` arrives in another unit (cents instead of pesos, or a currency rate applied)."""
    out = batch.copy()
    out.columns["amount"] = [f"{float(a) * factor:.2f}" for a in out.columns["amount"]]
    return out


def duplicate_rows(batch: Batch, rng, frac: float) -> Batch:
    """A retry appends rows that were already sent."""
    idx = list(range(batch.n_rows)) + list(_pick(rng, batch.n_rows, frac))
    return batch.take(idx)


def new_category(batch: Batch, rng, frac: float) -> Batch:
    """Orders from a country the pipeline has never seen."""
    out = batch.copy()
    for i in _pick(rng, out.n_rows, frac):
        out.columns["country"][i] = "VE"
    return out


def volume_drop(batch: Batch, rng, drop: float) -> Batch:
    """Part of the export goes missing."""
    keep = sorted(rng.choice(batch.n_rows, size=max(1, int(round((1 - drop) * batch.n_rows))), replace=False))
    return batch.take(keep)


def type_break(batch: Batch, rng, frac: float) -> Batch:
    """`quantity` starts carrying a unit, so it no longer reads as a number."""
    out = batch.copy()
    for i in _pick(rng, out.n_rows, frac):
        out.columns["quantity"][i] = f"{out.columns['quantity'][i]} pcs"
    return out


def stale_dates(batch: Batch, rng, frac: float) -> Batch:
    """Old orders are re-sent inside today's file."""
    out = batch.copy()
    for i in _pick(rng, out.n_rows, frac):
        if not is_null(out.columns["order_date"][i]):
            out.columns["order_date"][i] = (out.day - timedelta(days=int(rng.integers(3, 31)))).isoformat()
    return out


# name -> (function, severities, targets)
DEV_ERRORS = {
    "null_spike": (null_spike, FRACTIONS, {"email"}),
    "unit_change": (unit_change, [1.1, 2.0, 10.0, 100.0], {"amount"}),
    "duplicate_rows": (duplicate_rows, FRACTIONS, {"order_id", "__rows__"}),
    "new_category": (new_category, FRACTIONS, {"country"}),
    "volume_drop": (volume_drop, [0.1, 0.3, 0.5, 0.8], {"__volume__"}),
    "type_break": (type_break, FRACTIONS, {"quantity"}),
    "stale_dates": (stale_dates, FRACTIONS, {"order_date"}),
}
