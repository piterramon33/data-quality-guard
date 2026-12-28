"""Learn a profile from clean batches, then check new batches against it.

Every check turns one batch into a single number and compares it with how that
number moved across the clean history. Thresholds are never hand-picked per
column: each is `max(floor, 1.5 x the worst value seen on clean history)`, so a
column that is naturally noisy gets a looser limit on its own.

Checks (the names used in alerts and in `disabled=`):
  missing_column, extra_column   the header changed
  parse      cells that no longer read as the column's type
  nulls      more empty cells than usual
  range      numbers outside the range history ever reached
  shift      the batch's typical value moved (catches changes that stay in range)
  unknown    category values never seen before
  mix        the share of each known category moved
  shape      text whose pattern (letters, digits, punctuation) was never seen
  duplicate_key  a column that was always unique has repeats
  duplicate_rows identical rows
  dates      dates outside the usual distance from the batch date
  volume     row count far from the usual count for that weekday
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from .batch import Batch, is_null

MARGIN = 1.5
Z_FLOOR = 5.0
SHIFT_FLOOR = 5.0
VOLUME_FLOOR = 4.0
PSI_FLOOR = 0.02
MIN_COUNT = 3  # never alarm on fewer than this many bad cells
WARN_AT = 0.6  # a score between this and 1 is a warning, at 1 or more it blocks

_INT = re.compile(r"-?\d+")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


# ---------------------------------------------------------------- parsing

def parse(cell: str, kind: str):
    """The parsed value, or None if the cell does not read as `kind`."""
    try:
        if kind == "int":
            return int(cell) if _INT.fullmatch(cell) else None
        if kind == "float":
            value = float(cell)
            return value if math.isfinite(value) else None
        if kind == "date":
            return date.fromisoformat(cell) if _DATE.fullmatch(cell) else None
    except ValueError:
        return None
    return cell


def infer_kind(values: list[str]) -> str:
    if not values:
        return "str"
    for kind in ("int", "float", "date"):
        ok = sum(parse(v, kind) is not None for v in values)
        if ok >= 0.999 * len(values):
            return kind
    return "str"


def shape(text: str) -> str:
    """'juan.perez12@gmail.com' -> 'a.a9@a.a'."""
    return re.sub(r"[^\W\d_]+", "a", re.sub(r"\d+", "9", text))


# ---------------------------------------------------------------- statistics

def rate_z(k: int, n: int, p0: float, floor_p: float) -> float:
    """How surprising k bad cells out of n are when the usual rate is p0."""
    if n == 0:
        return 0.0
    p = max(p0, floor_p)
    return (k - n * p0) / math.sqrt(n * p * (1 - p))


def psi(counts: Counter, freq: dict[str, float]) -> float:
    """Population stability index over the known categories."""
    total = sum(counts[c] for c in freq)
    if total == 0:
        return 0.0
    value = 0.0
    for cat, p0 in freq.items():
        p = max(counts[cat] / total, 1e-4)
        q = max(p0, 1e-4)
        value += (p - q) * math.log(p / q)
    return value


def _threshold(history_values: list[float], floor: float) -> float:
    worst = max((abs(v) for v in history_values), default=0.0)
    return max(floor, MARGIN * worst)


def column_measures(cells: list[str], col: dict, day: date) -> dict:
    """Raw counts and statistics of one column in one batch."""
    n = len(cells)
    present = [c for c in cells if not is_null(c)]
    kind = col["kind"]
    parsed = [parse(c, kind) for c in present]
    good = [v for v in parsed if v is not None]
    m = {"n": n, "nulls": n - len(present), "present": len(present), "parse": len(present) - len(good)}

    if kind in ("int", "float") and "range" in col:
        values = np.array(good, dtype=float)
        lo, hi = col["range"]["lo"], col["range"]["hi"]
        m["range"] = int(np.sum((values < lo) | (values > hi))) if len(values) else 0
        s = col["shift"]
        if len(values):
            x = np.log(np.maximum(values, 1e-9)) if s["log"] else values
            m["shift"] = float(np.mean(np.clip(x, s["clip"][0], s["clip"][1])))
            m["median"] = float(np.median(values))
    if kind == "date" and "dates" in col:
        allowed = {int(lag) for lag in col["dates"]["lags"]}
        m["dates"] = sum((day - d).days not in allowed for d in good)
    if "categories" in col:
        counts = Counter(present)
        freq = col["categories"]["freq"]
        m["unknown"] = sum(v for k, v in counts.items() if k not in freq)
        m["unknown_values"] = [k for k, _ in Counter({k: v for k, v in counts.items() if k not in freq}).most_common(3)]
        m["mix"] = psi(counts, freq)
    if "shapes" in col:
        known = set(col["shapes"]["known"])
        odd = [c for c in present if shape(c) not in known]
        m["shape"] = len(odd)
        m["shape_examples"] = odd[:3]
    if col.get("key"):
        counts = Counter(present)
        m["duplicate_key"] = sum(v - 1 for v in counts.values() if v > 1)
    return m


def volume_z(n_rows: int, day: date, vol: dict) -> float:
    return (math.log(max(n_rows, 1)) - vol["median_log"][day.weekday()]) / vol["sd"]


def duplicate_row_count(batch: Batch) -> int:
    return batch.n_rows - len(set(batch.rows()))


# ---------------------------------------------------------------- learning

def learn(history: list[Batch]) -> dict:
    """Build a profile from clean batches."""
    if len(history) < 14:
        raise ValueError("need at least 14 clean batches (two of each weekday) to learn from")
    columns = list(history[0].columns)
    total_rows = sum(b.n_rows for b in history)
    floor_p = 1.0 / (total_rows + 1)
    profile = {"version": 1, "batches": len(history), "rows": total_rows, "floor_p": floor_p,
               "columns": columns, "column": {}}

    for name in columns:
        all_cells = [c for b in history for c in b.columns.get(name, [])]
        present = [c for c in all_cells if not is_null(c)]
        kind = infer_kind(present)
        parsed = [parse(c, kind) for c in present]
        col = {
            "kind": kind,
            "nulls": {"rate": (len(all_cells) - len(present)) / max(len(all_cells), 1)},
            "parse": {"rate": sum(v is None for v in parsed) / max(len(present), 1)},
        }
        good = [v for v in parsed if v is not None]

        if kind in ("int", "float") and good:
            values = np.array(good, dtype=float)
            q_lo, q_hi = np.quantile(values, [0.001, 0.999])
            span = max(q_hi - q_lo, 1e-9)
            lo, hi = q_lo - 0.1 * span, q_hi + 0.1 * span
            if values.min() >= 0:
                lo = max(lo, 0.0)
            col["range"] = {"lo": float(lo), "hi": float(hi)}
            col["range"]["rate"] = float(np.mean((values < lo) | (values > hi)))
            use_log = bool(values.min() > 0 and np.quantile(values, 0.99) > 3 * np.median(values))
            x = np.log(values) if use_log else values
            col["shift"] = {"log": use_log, "clip": [float(v) for v in np.quantile(x, [0.01, 0.99])],
                            "median": float(np.median(values))}
        elif kind == "date" and good:
            lags = Counter((b.day - d).days for b in history
                           for d in (parse(c, "date") for c in b.columns.get(name, []) if not is_null(c))
                           if d is not None)
            total = sum(lags.values())
            allowed = {str(lag): cnt / total for lag, cnt in lags.items() if cnt / total >= 0.001}
            col["dates"] = {"lags": allowed, "rate": 1 - sum(allowed.values())}
        elif kind == "str" and present:
            counts = Counter(present)
            if len(counts) <= 50 and len(counts) <= 0.05 * len(present):
                col["categories"] = {"freq": {k: v / len(present) for k, v in counts.most_common()},
                                     "rate": 0.0}
            else:
                shapes = Counter(shape(c) for c in present)
                col["shapes"] = {"known": sorted(s for s, cnt in shapes.items() if cnt >= 2)}
                col["shapes"]["rate"] = sum(cnt for s, cnt in shapes.items() if cnt < 2) / len(present)

        per_batch_unique = all(
            len({c for c in b.columns.get(name, []) if not is_null(c)})
            == sum(not is_null(c) for c in b.columns.get(name, []))
            for b in history
        )
        if per_batch_unique and len(set(present)) >= 0.99 * len(present) and kind in ("str", "int"):
            col["key"] = True
        profile["column"][name] = col

    # weekday volume baseline
    logs = [[] for _ in range(7)]
    for b in history:
        logs[b.day.weekday()].append(math.log(max(b.n_rows, 1)))
    pooled = float(np.median([v for day_logs in logs for v in day_logs]))
    median_log = [float(np.median(v)) if len(v) >= 2 else pooled for v in logs]
    resid = np.array([math.log(max(b.n_rows, 1)) - median_log[b.day.weekday()] for b in history])
    sd = float(1.4826 * np.median(np.abs(resid - np.median(resid)))) or float(np.std(resid)) or 0.05
    profile["volume"] = {"median_log": median_log, "sd": sd}
    profile["duplicate_rows"] = {"rate": sum(duplicate_row_count(b) for b in history) / total_rows}

    _calibrate(profile, history)
    return profile


def _calibrate(profile: dict, history: list[Batch]) -> None:
    """Second pass: measure every clean batch and set each threshold from the worst one."""
    floor_p = profile["floor_p"]
    for name, col in profile["column"].items():
        z = {"nulls": [], "parse": [], "range": [], "dates": [], "unknown": [], "shape": []}
        shifts, mixes = [], []
        for b in history:
            m = column_measures(b.columns.get(name, []), col, b.day)
            for check in z:
                if check in m and check in col:
                    denominator = m["n"] if check == "nulls" else m["present"]
                    z[check].append(rate_z(m[check], denominator, col[check]["rate"], floor_p))
            if "unknown" in m:
                z["unknown"].append(rate_z(m["unknown"], m["present"], col["categories"]["rate"], floor_p))
            if "shape" in m:
                z["shape"].append(rate_z(m["shape"], m["present"], col["shapes"]["rate"], floor_p))
            if "shift" in m:
                shifts.append(m["shift"])
            if "mix" in m:
                mixes.append(m["mix"])
        for check, values in z.items():
            target = {"unknown": "categories", "shape": "shapes"}.get(check, check)
            if target in col:
                col[target]["z" if check not in ("unknown",) else "z_unknown"] = _threshold(values, Z_FLOOR)
        if shifts:
            mean, sd = float(np.mean(shifts)), float(np.std(shifts)) or 1e-9
            col["shift"].update({"mean": mean, "sd": sd,
                                 "z": _threshold([(s - mean) / sd for s in shifts], SHIFT_FLOOR)})
        if mixes:
            col["categories"]["psi"] = _threshold(mixes, PSI_FLOOR)

    vol = profile["volume"]
    vol["z"] = _threshold([volume_z(b.n_rows, b.day, vol) for b in history], VOLUME_FLOOR)
    dup = profile["duplicate_rows"]
    dup["z"] = _threshold([rate_z(duplicate_row_count(b), b.n_rows, dup["rate"], floor_p) for b in history],
                          Z_FLOOR)


# ---------------------------------------------------------------- checking

@dataclass
class Alert:
    column: str
    check: str
    level: str  # "block" or "warn"
    score: float  # statistic / threshold; 1 or more blocks
    message: str


@dataclass
class Report:
    day: date
    rows: int
    verdict: str  # "pass", "warn" or "block"
    alerts: list[Alert] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"day": self.day.isoformat(), "rows": self.rows, "verdict": self.verdict,
                "alerts": [asdict(a) for a in self.alerts]}


def _pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}%" if n else "0%"


def check(batch: Batch, profile: dict, disabled: frozenset[str] | set[str] = frozenset()) -> Report:
    """Check one batch. `disabled` turns named checks off (used to show each one matters)."""
    alerts: list[Alert] = []
    floor_p = profile["floor_p"]

    def add(column, check_name, score, message, min_ok=True):
        if check_name in disabled or not min_ok or score < WARN_AT:
            return
        level = "block" if score >= 1 else "warn"
        alerts.append(Alert(column, check_name, level, round(float(score), 2), message))

    expected = profile["columns"]
    for name in expected:
        if name not in batch.columns:
            add(name, "missing_column", math.inf, f"{name}: column is missing from the file")
    for name in batch.columns:
        if name not in profile["column"]:
            add(name, "extra_column", WARN_AT, f"{name}: column never seen before (ignored by the other checks)")

    for name, col in profile["column"].items():
        if name not in batch.columns:
            continue
        m = column_measures(batch.columns[name], col, batch.day)
        n, present = m["n"], m["present"]

        z = rate_z(m["nulls"], n, col["nulls"]["rate"], floor_p)
        add(name, "nulls", z / col["nulls"]["z"],
            f"{name}: {_pct(m['nulls'], n)} empty vs {100 * col['nulls']['rate']:.1f}% normally "
            f"({m['nulls']} of {n} rows)", m["nulls"] >= MIN_COUNT)

        z = rate_z(m["parse"], present, col["parse"]["rate"], floor_p)
        add(name, "parse", z / col["parse"]["z"],
            f"{name}: {m['parse']} of {present} values do not read as {col['kind']}", m["parse"] >= MIN_COUNT)

        if "range" in m:
            r = col["range"]
            z = rate_z(m["range"], present, r["rate"], floor_p)
            add(name, "range", z / r["z"],
                f"{name}: {m['range']} values outside the usual range {r['lo']:.2f} to {r['hi']:.2f}",
                m["range"] >= MIN_COUNT)
        if "shift" in m:
            s = col["shift"]
            z = (m["shift"] - s["mean"]) / s["sd"]
            if s["log"] and s["median"] > 0:
                detail = (f"median {m['median']:.2f} vs {s['median']:.2f} usually "
                          f"({m['median'] / s['median']:.2f}x)")
            else:
                detail = f"average {m['shift']:.2f} vs {s['mean']:.2f} usually"
            add(name, "shift", abs(z) / s["z"], f"{name}: {detail} ({z:+.1f} sd)")
        if "dates" in m:
            d = col["dates"]
            z = rate_z(m["dates"], present, d["rate"], floor_p)
            lags = sorted(int(x) for x in d["lags"])
            add(name, "dates", z / d["z"],
                f"{name}: {m['dates']} dates are not {lags[0]} to {lags[-1]} days before the batch date",
                m["dates"] >= MIN_COUNT)
        if "unknown" in m:
            c = col["categories"]
            z = rate_z(m["unknown"], present, c["rate"], floor_p)
            add(name, "unknown", z / c["z_unknown"],
                f"{name}: {m['unknown']} rows with values never seen before, e.g. {m['unknown_values']}",
                m["unknown"] >= MIN_COUNT)
            add(name, "mix", m["mix"] / c["psi"],
                f"{name}: the share of each value moved (PSI {m['mix']:.3f}, limit {c['psi']:.3f})")
        if "shape" in m:
            sh = col["shapes"]
            z = rate_z(m["shape"], present, sh["rate"], floor_p)
            add(name, "shape", z / sh["z"],
                f"{name}: {m['shape']} values with an unusual pattern, e.g. {m['shape_examples']}",
                m["shape"] >= MIN_COUNT)
        if m.get("duplicate_key"):
            add(name, "duplicate_key", math.inf,
                f"{name}: {m['duplicate_key']} repeated values in a column that is always unique")

    vol = profile["volume"]
    z = volume_z(batch.n_rows, batch.day, vol)
    usual = math.exp(vol["median_log"][batch.day.weekday()])
    add("__volume__", "volume", abs(z) / vol["z"],
        f"{batch.n_rows} rows vs about {usual:.0f} usually on a {batch.day.strftime('%A')}")

    dup = profile["duplicate_rows"]
    k = duplicate_row_count(batch)
    add("__rows__", "duplicate_rows", rate_z(k, batch.n_rows, dup["rate"], floor_p) / dup["z"],
        f"{k} rows are exact copies of other rows", k >= 2)

    alerts.sort(key=lambda a: -a.score)
    verdict = "block" if any(a.level == "block" for a in alerts) else ("warn" if alerts else "pass")
    return Report(batch.day, batch.n_rows, verdict, alerts)


# ---------------------------------------------------------------- storage

def save_profile(profile: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(profile, indent=1), encoding="utf-8")


def load_profile(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
