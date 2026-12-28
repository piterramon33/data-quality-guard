"""A batch is one delivery of rows, kept as raw text cells.

Cells stay strings on purpose: many real data problems are text problems (a
date in another format, "3 pcs" in a number column, "N/A" used as a null), and
they can only be seen before anything is parsed.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

NULL_TOKENS = frozenset({"", "NULL", "null", "N/A", "NA", "n/a", "None", "nan", "NaN"})


def is_null(cell: str) -> bool:
    return cell in NULL_TOKENS


@dataclass
class Batch:
    """Rows delivered for one day. `columns` maps a column name to its cells."""

    day: date
    columns: dict[str, list[str]] = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        if not self.columns:
            return 0
        return len(next(iter(self.columns.values())))

    def rows(self) -> list[tuple[str, ...]]:
        return list(zip(*self.columns.values()))

    def copy(self) -> "Batch":
        return Batch(self.day, {name: list(cells) for name, cells in self.columns.items()})

    def take(self, indices) -> "Batch":
        """A new batch with only the given row positions, in that order."""
        idx = list(indices)
        return Batch(self.day, {name: [cells[i] for i in idx] for name, cells in self.columns.items()})

    def to_csv(self, path: str | Path) -> None:
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(list(self.columns))
            writer.writerows(self.rows())

    @classmethod
    def from_csv(cls, path: str | Path, day: date | None = None) -> "Batch":
        """Read a CSV file. Without `day`, the date is taken from a YYYY-MM-DD in the file name."""
        path = Path(path)
        if day is None:
            day = date_from_name(path.name)
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.reader(handle)
            header = next(reader)
            cells: list[list[str]] = [[] for _ in header]
            for row in reader:
                row = list(row) + [""] * (len(header) - len(row))
                for i in range(len(header)):
                    cells[i].append(row[i])
        return cls(day, dict(zip(header, cells)))


def date_from_name(name: str) -> date:
    match = re.search(r"(\d{4})-(\d{2})-(\d{2})", name)
    if not match:
        raise ValueError(
            f"cannot tell the batch date from {name!r}: put YYYY-MM-DD in the file name or pass --date"
        )
    return date(int(match[1]), int(match[2]), int(match[3]))
