"""Held-out error types, written after commit 911f6bb froze the checks and thresholds.

These use mechanisms the dev set does not have. Two of them (near_duplicates,
inconsistent_total) need a check across columns or across rows that the guard
does not have. They were included to show where per-column checks stop
working, not expected to be caught.
"""

from __future__ import annotations

from datetime import date, timedelta

from .batch import Batch, is_null
from .errors import FRACTIONS, _pick


def column_renamed(batch: Batch, rng, _severity) -> Batch:
    """The source renames `amount` to `total_amount`."""
    out = batch.copy()
    out.columns = {("total_amount" if k == "amount" else k): v for k, v in out.columns.items()}
    return out


def columns_swapped(batch: Batch, rng, frac: float) -> Batch:
    """A mapping bug writes `quantity` into `discount_pct` and the other way round."""
    out = batch.copy()
    q, d = out.columns["quantity"], out.columns["discount_pct"]
    for i in _pick(rng, out.n_rows, frac):
        q[i], d[i] = d[i], q[i]
    return out


def category_case(batch: Batch, rng, frac: float) -> Batch:
    """Country codes arrive in lower case or with a trailing space."""
    out = batch.copy()
    for j, i in enumerate(_pick(rng, out.n_rows, frac)):
        value = out.columns["country"][i]
        out.columns["country"][i] = value.lower() if j % 2 == 0 else value + " "
    return out


def date_format(batch: Batch, rng, frac: float) -> Batch:
    """Some rows come as DD/MM/YYYY instead of YYYY-MM-DD."""
    out = batch.copy()
    for i in _pick(rng, out.n_rows, frac):
        d = date.fromisoformat(out.columns["order_date"][i])
        out.columns["order_date"][i] = d.strftime("%d/%m/%Y")
    return out


def truncated_email(batch: Batch, rng, frac: float) -> Batch:
    """A narrow field in a staging table cuts emails to 12 characters."""
    out = batch.copy()
    for i in _pick(rng, out.n_rows, frac):
        if not is_null(out.columns["email"][i]):
            out.columns["email"][i] = out.columns["email"][i][:12]
    return out


def negative_amounts(batch: Batch, rng, frac: float) -> Batch:
    """Refunds get mixed into the orders feed as negative amounts."""
    out = batch.copy()
    for i in _pick(rng, out.n_rows, frac):
        out.columns["amount"][i] = f"-{out.columns['amount'][i]}"
    return out


def channel_mix_shift(batch: Batch, rng, frac: float) -> Batch:
    """A tracking change labels part of the web orders as app orders. Every value is still valid."""
    out = batch.copy()
    web = [i for i, c in enumerate(out.columns["channel"]) if c == "web"]
    for i in rng.choice(web, size=max(1, int(round(frac * len(web)))), replace=False):
        out.columns["channel"][i] = "app"
    return out


def future_dates(batch: Batch, rng, frac: float) -> Batch:
    """A time zone bug pushes some order dates one day after the batch date."""
    out = batch.copy()
    for i in _pick(rng, out.n_rows, frac):
        out.columns["order_date"][i] = (out.day + timedelta(days=1)).isoformat()
    return out


def near_duplicates(batch: Batch, rng, frac: float) -> Batch:
    """Retried orders come back with a new order_id, so they are not exact copies. Expected miss."""
    extra = batch.take(_pick(rng, batch.n_rows, frac))
    last = max(int(x.split("-")[1]) for x in batch.columns["order_id"])
    extra.columns["order_id"] = [f"ORD-{last + 1 + i:08d}" for i in range(extra.n_rows)]
    out = batch.copy()
    for name in out.columns:
        out.columns[name] += extra.columns[name]
    return out


def inconsistent_total(batch: Batch, rng, frac: float) -> Batch:
    """`amount` no longer equals quantity x price x (1 - discount), off by 5-20%. Expected miss."""
    out = batch.copy()
    for i in _pick(rng, out.n_rows, frac):
        factor = 1 + rng.choice([-1, 1]) * rng.uniform(0.05, 0.20)
        out.columns["amount"][i] = f"{float(out.columns['amount'][i]) * factor:.2f}"
    return out


FRESH_ERRORS = {
    "column_renamed": (column_renamed, [1], {"amount"}),
    "columns_swapped": (columns_swapped, FRACTIONS, {"quantity", "discount_pct"}),
    "category_case": (category_case, FRACTIONS, {"country"}),
    "date_format": (date_format, FRACTIONS, {"order_date"}),
    "truncated_email": (truncated_email, FRACTIONS, {"email"}),
    "negative_amounts": (negative_amounts, FRACTIONS, {"amount"}),
    "channel_mix_shift": (channel_mix_shift, [0.05, 0.10, 0.20, 0.40], {"channel"}),
    "future_dates": (future_dates, FRACTIONS, {"order_date"}),
    "near_duplicates": (near_duplicates, FRACTIONS, {"order_id", "__rows__"}),
    "inconsistent_total": (inconsistent_total, FRACTIONS, {"amount"}),
}
