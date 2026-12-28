"""Rebuild every report: re-render dev/fresh tables from their JSON, then run clean and ablation.

    python scripts/run_reports.py            # from the repo root
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dqguard import cli, evaluate  # noqa: E402

reports = Path("reports")
for name in ("dev", "fresh"):
    path = reports / f"{name}.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        (reports / f"{name}.md").write_text(evaluate.detection_table(data) + "\n", encoding="utf-8")
        print(f"re-rendered {name}.md", flush=True)

for name in ("clean", "ablation"):
    print(f"=== {name}", flush=True)
    cli.main(["evaluate", "--set", name, "-n", "200"])
print("ALL DONE", flush=True)
