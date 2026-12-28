"""Measure the guard: false alarms on clean batches, and catches on planted errors.

All batches measured here come after the history the profile learned from, with
different random seeds, so the profile never saw them.

A planted error counts as caught "for the right reason" only if a blocking
alert names the damaged column. Otherwise a false alarm somewhere else in the
batch would score as a catch.
"""

from __future__ import annotations

import math
from datetime import timedelta

import numpy as np

from . import guard, samples
from .errors import DEV_ERRORS


def margin(k: int, n: int) -> float:
    """Half-width of the 95% Wilson interval of a rate, in percentage points.

    Unlike the plain normal formula, it does not shrink to zero at 0% or 100%.
    """
    if n == 0:
        return 0.0
    z = 1.96
    p = k / n
    return 100 * z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)


def clean_pool(start_offset: int, days: int, seeds: int, first_seed: int = 1000):
    """Clean batches from `start_offset` days after the history ends."""
    start = samples.EPOCH + timedelta(days=56 + start_offset)
    for s in range(seeds):
        yield from samples.make_batches(start, days, first_seed + s)


def false_alarms(profile: dict, start_offset: int = 0, days: int = 28, seeds: int = 10) -> dict:
    counts = {"pass": 0, "warn": 0, "block": 0}
    by_check: dict[str, int] = {}
    for batch in clean_pool(start_offset, days, seeds):
        report = guard.check(batch, profile)
        counts[report.verdict] += 1
        for alert in report.alerts:
            if alert.level == "block":
                key = f"{alert.column}/{alert.check}"
                by_check[key] = by_check.get(key, 0) + 1
    total = sum(counts.values())
    return {"batches": total, **counts, "blocked_by": dict(sorted(by_check.items(), key=lambda kv: -kv[1]))}


def detection(profile: dict, errors: dict, n: int = 100, seed: int = 7,
              disabled: frozenset[str] = frozenset(), severities: slice = slice(None)) -> dict:
    """For each error type and severity: how many damaged batches were blocked, and for the right reason."""
    rng = np.random.default_rng(seed)
    bases = list(clean_pool(0, 28, max(1, math.ceil(n / 28)), first_seed=5000))[:n]
    results = {}
    for name, (func, levels, targets) in errors.items():
        rows = []
        for level in levels[severities]:
            blocked = right = warned = 0
            for base in bases:
                report = guard.check(func(base, rng, level), profile, disabled)
                if report.verdict == "block":
                    blocked += 1
                    if any(a.level == "block" and a.column in targets for a in report.alerts):
                        right += 1
                elif report.verdict == "warn":
                    warned += 1
            rows.append({"severity": level, "batches": len(bases), "blocked": blocked,
                         "blocked_right_reason": right, "warned": warned})
        results[name] = rows
    return results


CHECKS = ["missing_column", "parse", "nulls", "range", "shift", "unknown", "mix", "shape",
          "duplicate_key", "duplicate_rows", "dates", "volume"]


def ablation(profile: dict, errors: dict = DEV_ERRORS, n: int = 50) -> dict:
    """Turn each check off in turn and see which catches disappear (third severity of each error)."""
    base = detection(profile, errors, n=n, severities=slice(2, 3))
    out = {"all_checks": {k: v[0]["blocked_right_reason"] for k, v in base.items()}, "batches": n, "without": {}}
    for check_name in CHECKS:
        res = detection(profile, errors, n=n, disabled=frozenset({check_name}), severities=slice(2, 3))
        changed = {k: v[0]["blocked_right_reason"] for k, v in res.items()
                   if v[0]["blocked_right_reason"] != out["all_checks"][k]}
        out["without"][check_name] = changed
    return out


# ---------------------------------------------------------------- markdown

def _rate(k: int, n: int) -> str:
    return f"{100 * k / n:.0f}% ± {margin(k, n):.0f}" if n else "-"


def detection_table(results: dict) -> str:
    lines = ["| error | severity | blocked | blocked for the right reason | warned only |",
             "|---|---|---|---|---|"]
    for name, rows in results.items():
        for r in rows:
            n = r["batches"]
            lines.append(f"| {name} | {r['severity']} | {_rate(r['blocked'], n)} | "
                         f"{_rate(r['blocked_right_reason'], n)} | {_rate(r['warned'], n)} |")
    return "\n".join(lines)


def false_alarm_table(rows: dict[str, dict]) -> str:
    lines = ["| clean batches | batches | blocked | warned | most common blocking alert |", "|---|---|---|---|---|"]
    for label, r in rows.items():
        top = ", ".join(f"{k} ({v})" for k, v in list(r["blocked_by"].items())[:3]) or "-"
        lines.append(f"| {label} | {r['batches']} | {_rate(r['block'], r['batches'])} | "
                     f"{_rate(r['warn'], r['batches'])} | {top} |")
    return "\n".join(lines)


def ablation_table(result: dict) -> str:
    lines = [f"Caught for the right reason, out of {result['batches']} batches per error, at the third severity.", "",
             "| check turned off | catches that changed |", "|---|---|"]
    for check_name, changed in result["without"].items():
        text = ", ".join(f"{k}: {result['all_checks'][k]} → {v}" for k, v in changed.items()) or "none"
        lines.append(f"| {check_name} | {text} |")
    return "\n".join(lines)
