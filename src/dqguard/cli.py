"""Command line: learn a profile, check a batch, make demo data, run the evaluation.

  dqguard demo out/                      write 8 weeks of clean CSVs plus a few damaged ones
  dqguard learn out/history -o profile.json
  dqguard check out/damaged/orders_2026-03-03_unit_change.csv -p profile.json
  dqguard evaluate --set dev             measure on the dev error types

`check` exits 0 on pass, 1 on warn and 2 on block, so a pipeline can stop on it.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import evaluate, guard, samples
from .batch import Batch
from .errors import DEV_ERRORS

EXIT = {"pass": 0, "warn": 1, "block": 2}


def cmd_demo(args) -> int:
    out = Path(args.out)
    (out / "history").mkdir(parents=True, exist_ok=True)
    (out / "damaged").mkdir(parents=True, exist_ok=True)
    for batch in samples.history(seed=1):
        batch.to_csv(out / "history" / f"orders_{batch.day.isoformat()}.csv")
    rng = np.random.default_rng(3)
    fresh = samples.make_batches(samples.EPOCH + timedelta(days=56), 7, seed=2)
    fresh[0].to_csv(out / "damaged" / f"orders_{fresh[0].day.isoformat()}_clean.csv")
    for batch, (name, (func, levels, _)) in zip(fresh[1:], DEV_ERRORS.items()):
        func(batch, rng, levels[2]).to_csv(out / "damaged" / f"orders_{batch.day.isoformat()}_{name}.csv")
    print(f"wrote 56 clean days to {out / 'history'} and 7 test files to {out / 'damaged'}")
    return 0


def cmd_learn(args) -> int:
    files = sorted(Path(args.history).glob("*.csv"))
    if not files:
        print(f"no CSV files in {args.history}", file=sys.stderr)
        return 2
    profile = guard.learn([Batch.from_csv(f) for f in files])
    guard.save_profile(profile, args.output)
    print(f"learned from {profile['batches']} batches ({profile['rows']} rows); profile saved to {args.output}")
    return 0


def cmd_check(args) -> int:
    profile = guard.load_profile(args.profile)
    day = date.fromisoformat(args.date) if args.date else None
    report = guard.check(Batch.from_csv(args.file, day), profile)
    if args.json:
        print(json.dumps(report.to_dict(), indent=1, default=str))
    else:
        print(f"{args.file}: {report.verdict.upper()} ({report.rows} rows, {report.day.isoformat()})")
        for alert in report.alerts:
            print(f"  [{alert.level}] {alert.message}")
    return EXIT[report.verdict]


def cmd_evaluate(args) -> int:
    profile = guard.learn(samples.history(seed=1))
    out = Path(args.reports)
    out.mkdir(parents=True, exist_ok=True)
    if args.set == "clean":
        rows = {
            "first 4 weeks after the history": evaluate.false_alarms(profile, 0),
            "3 months later, same profile": evaluate.false_alarms(profile, 90),
            "6 months later, same profile": evaluate.false_alarms(profile, 180),
            "6 months later, profile relearned on the 8 weeks before": evaluate.false_alarms(
                guard.learn(samples.make_batches(samples.EPOCH + timedelta(days=180), 56, seed=1)), 180),
        }
        text = evaluate.false_alarm_table(rows)
        data = rows
    elif args.set == "ablation":
        data = evaluate.ablation(profile, n=args.n // 2)
        text = evaluate.ablation_table(data)
    else:
        if args.set == "dev":
            errors = DEV_ERRORS
        else:
            from .fresh_errors import FRESH_ERRORS
            errors = FRESH_ERRORS
        data = evaluate.detection(profile, errors, n=args.n)
        text = evaluate.detection_table(data)
    (out / f"{args.set}.md").write_text(text + "\n", encoding="utf-8")
    (out / f"{args.set}.json").write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dqguard", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="write demo CSVs")
    p.add_argument("out")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("learn", help="learn a profile from a folder of clean CSVs")
    p.add_argument("history")
    p.add_argument("-o", "--output", default="profile.json")
    p.set_defaults(func=cmd_learn)

    p = sub.add_parser("check", help="check one CSV against a profile")
    p.add_argument("file")
    p.add_argument("-p", "--profile", default="profile.json")
    p.add_argument("--date", help="batch date (default: YYYY-MM-DD in the file name)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("evaluate", help="measure false alarms and catches")
    p.add_argument("--set", choices=["dev", "fresh", "clean", "ablation"], default="dev")
    p.add_argument("-n", type=int, default=200, help="batches per error type and severity")
    p.add_argument("--reports", default="reports")
    p.set_defaults(func=cmd_evaluate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
