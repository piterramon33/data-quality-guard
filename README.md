# data-quality-guard

[![CI](https://github.com/piterramon33/data-quality-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/piterramon33/data-quality-guard/actions/workflows/ci.yml)

A daily file lands, the pipeline loads it, and three days later someone notices
the amounts were in cents. This guard sits in front of the load. It learns what a
normal batch looks like from clean history and blocks a bad batch before it goes
in. Each alert says, in plain words, which column looks wrong and how.

```
$ dqguard check out/damaged/orders_2026-03-04_unit_change.csv -p out/profile.json
out/damaged/orders_2026-03-04_unit_change.csv: BLOCK (548 rows, 2026-03-04)
  [block] amount: 253 values outside the usual range 0.00 to 543.70
  [block] amount: median 503.40 vs 46.60 usually (10.80x) (+42.5 sd)

$ dqguard check out/damaged/orders_2026-03-03_null_spike.csv -p out/profile.json
out/damaged/orders_2026-03-03_null_spike.csv: BLOCK (527 rows, 2026-03-03)
  [block] email: 12.7% empty vs 2.2% normally (67 of 527 rows)
```

It needs no rules written per column. From two months of clean files it learns:

- each column's **type**;
- its usual **null rate**, **range** and **typical value**;
- the **category values** and their **mix**;
- the **pattern** of text such as IDs and emails;
- which columns are **always unique**;
- how far **dates** fall from the file date;
- the **row count** for each weekday.

Every threshold is set from how much that number moved across the clean history:
`max(floor, 1.5 × the worst clean value)`. A column that is noisy by nature gets a
looser limit without anyone tuning it.

Only `numpy` is needed. `dqguard check` exits 0 (pass), 1 (warn) or 2 (block), so
a pipeline can stop on it.

## How it was measured

The data is synthetic: daily order exports with ten columns. Clean batches have
the kind of variation a real feed has:
- fewer rows on weekends, with more in-store sales;
- an email null rate that changes from day to day;
- prices rising 3% a month;
- a rare country that shows up now and then;
- some orders dated a day or two before the file.

A guard that stays quiet on constant data proves nothing.

The profile learns from 8 weeks of history. Everything below is measured on
**later batches with other random seeds**, which the profile never saw. There
are 200 batches per cell, and the full tables with 95% margins of error are in
[`reports/`](reports).

A planted error counts as **caught for the right reason** only if a blocking
alert names the damaged column. Otherwise a false alarm somewhere else in the
batch would count as a catch.

### The freeze

The checks and thresholds were committed in `911f6bb` before the held-out error
types were coded. The held-out types were then written in `425df8f` and measured
once. No threshold changed after that.

The freeze has one limit: the ideas behind most held-out types were listed in
the design notes before the checks were written. What was frozen first is the
code, not the knowledge that these errors exist. One change came later, in the reports
only: the margin of error now uses the Wilson interval. The old formula showed
"± 0" at 0% and 100%.

## Results

### False alarms on clean batches

| clean batches (280 each) | blocked | warned |
|---|---|---|
| first 4 weeks after the history | **1%** ± 1 | 13% ± 4 |
| 3 months later, same profile | 12% ± 4 | 73% ± 5 |
| 6 months later, same profile | **89%** ± 4 | 11% ± 4 |
| 6 months later, profile relearned on the 8 weeks before | **2%** ± 2 | 15% ± 4 |

Fresh after learning, 1 clean batch in 100 is blocked. Left alone, the profile
goes stale. Prices rise 3% a month, so after six months nearly every clean batch
looks like a price change, and it is blocked. Relearning on the last 8 weeks
brings false blocks back to 2%. **Relearn the profile every month.** Warnings
are much noisier than blocks, about 1 clean batch in 7. Treat them as a note in
the log, not a page to someone.

### Error types used while building (dev)

The share of damaged batches blocked for the right reason, at four severities:
share of rows damaged, factor applied, or share of rows lost.

| error | mild → severe | caught for the right reason |
|---|---|---|
| null_spike: email goes empty | 1%, 3%, 10%, 30% of rows | 0%, 16%, 100%, 100% |
| unit_change: amount × factor | ×1.1, ×2, ×10, ×100 | 10%, 100%, 100%, 100% |
| duplicate_rows | 1%, 3%, 10%, 30% | 100% at every level |
| new_category: unseen country | 1%, 3%, 10%, 30% | 96%, 100%, 100%, 100% |
| volume_drop: rows lost | 10%, 30%, 50%, 80% | 4%, 86%, 100%, 100% |
| type_break: "3 pcs" in a number column | 1%, 3%, 10%, 30% | 96%, 100%, 100%, 100% |
| stale_dates: old orders re-sent | 1%, 3%, 10%, 30% | 96%, 100%, 100%, 100% |

The misses are the honest part. Three errors hide inside the normal day-to-day
noise of their own column:
- an extra 1-3% of empty emails;
- a 10% change in amounts;
- losing 10% of the rows.

Catching them would mean false alarms on clean days.

### Held-out error types (written after the freeze, measured once)

These use mechanisms the dev set does not have.

| error | mild → severe | caught for the right reason |
|---|---|---|
| column_renamed: amount → total_amount | one level | 100% |
| columns_swapped: quantity ↔ discount_pct | 1%, 3%, 10%, 30% of rows | 95%, 100%, 100%, 100% |
| category_case: "ar", "AR " | 1%, 3%, 10%, 30% | 96%, 100%, 100%, 100% |
| date_format: DD/MM/YYYY | 1%, 3%, 10%, 30% | 96%, 100%, 100%, 100% |
| truncated_email: cut to 12 characters | 1%, 3%, 10%, 30% | 94%, 100%, 100%, 100% |
| negative_amounts: refunds mixed in | 1%, 3%, 10%, 30% | 98%, 100%, 100%, 100% |
| future_dates: time zone bug, +1 day | 1%, 3%, 10%, 30% | 96%, 100%, 100%, 100% |
| channel_mix_shift: web labelled as app | 5%, 10%, 20%, 40% of web | 0%, 0%, 4%, 100% |
| **near_duplicates**: retries with a new order_id | 1%, 3%, 10%, 30% | **0% at every level** |
| **inconsistent_total**: amount ≠ qty × price × (1 − discount) | 1%, 3%, 10%, 30% | **0% at every level** |

Seven of the ten held-out types are caught by checks that were never coded or
tuned against them, mostly by the type, pattern and category checks. Three are
not:

- **Channel mix.** A shift is caught only when it is large. Weekends already move
  the mix (more store sales), so the limit learned from history is loose. A
  baseline per weekday would tighten it. It is not built.
- **Near duplicates.** These need a check across rows: same customer, amount and
  minute, but a different ID. At 30% the batch is blocked in 64% of cases, but by
  the row-count check, which is the wrong reason, and the table does not count it.
- **Inconsistent totals.** These need a check across columns. Every value is
  still in range, so a check that looks at one column at a time cannot see it.

Both of those last two are blind spots of the design, not tuning problems.

### Does each check matter?

Each check was turned off in turn, at the third severity, with 100 batches per
error type. The number shown is batches caught for the right reason.

| check turned off | what was lost |
|---|---|
| parse | type_break: 100 → 0 |
| nulls | null_spike: 100 → 0 |
| unknown | new_category: 100 → 0 |
| dates | stale_dates: 100 → 0 |
| volume | volume_drop: 100 → 0 |
| range, shift, duplicate_key, duplicate_rows, others | nothing on the dev set |

Five checks are each the only line of defence for their error. Two pairs cover
for each other, so turning off one alone loses nothing:
- `range` and `shift` both catch a ×10 unit change;
- `duplicate_key` and `duplicate_rows` both catch re-sent rows.

The held-out types are where `shape` (truncated emails), `missing_column` and the
`range` lower bound (negative amounts) earn their place.

## Use

```bash
pip install -e ".[dev]"
dqguard demo out                               # 8 weeks of clean CSVs, 1 clean and 6 damaged test files
dqguard learn out/history -o out/profile.json
dqguard check out/damaged/orders_2026-03-04_unit_change.csv -p out/profile.json
dqguard check some_file.csv -p out/profile.json --date 2026-03-04 --json
```

The batch date comes from a `YYYY-MM-DD` in the file name, or from `--date`.

To reproduce the reports (slow: about an hour on a modest laptop):

```bash
dqguard evaluate --set dev      # reports/dev.md
dqguard evaluate --set fresh    # reports/fresh.md
dqguard evaluate --set clean    # reports/clean.md
dqguard evaluate --set ablation # reports/ablation.md
```

From Python:

```python
from dqguard import guard
from dqguard.batch import Batch

profile = guard.learn([Batch.from_csv(p) for p in history_files])
report = guard.check(Batch.from_csv("orders_2026-03-04.csv"), profile)
if report.verdict == "block":
    raise SystemExit("\n".join(a.message for a in report.alerts))
```

## Layout

| file | what it does |
|---|---|
| `src/dqguard/batch.py` | a batch as raw text cells, so format errors stay visible; CSV in and out |
| `src/dqguard/guard.py` | learning the profile, calibrating thresholds, checking a batch |
| `src/dqguard/samples.py` | synthetic clean daily exports |
| `src/dqguard/errors.py` | the 7 dev error types |
| `src/dqguard/fresh_errors.py` | the 10 held-out error types |
| `src/dqguard/evaluate.py` | false alarms, detection, turning checks off |
| `scripts/run_reports.py` | rebuilds the clean and ablation reports |

## Limits

- Checks look at one column at a time, plus row count and exact duplicates.
  Rules across columns (totals, foreign keys) and near-duplicate rows are not
  covered, and the held-out results show it.
- The data is synthetic. Real feeds have their own oddities, such as holidays,
  promotions and backfills. A real deployment would need a holiday calendar and
  a way to mark a known event so it does not block.
- The profile must be relearned as the data drifts. Monthly worked here.
- Thresholds come from 8 weeks of history. With less, the limits are rougher.
