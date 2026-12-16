"""Shared CSV export and formatted console table utilities."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Sequence


def write_csv(path: Path, headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> Path:
    """Write rows to a UTF-8-SIG CSV file (opens cleanly with Excel & Unicode)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    return path


def format_ascii_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], max_col_width: int = 48) -> str:
    """Format headers and rows as a clean fixed-width ASCII table for stdout."""
    def clip(val: Any) -> str:
        s = " ".join(str(val).split())
        return s if len(s) <= max_col_width else s[: max_col_width - 3] + "..."

    str_headers = [clip(h) for h in headers]
    str_rows = [[clip(cell) for cell in row] for row in rows]

    widths = [len(h) for h in str_headers]
    for row in str_rows:
        for idx, cell in enumerate(row):
            if idx < len(widths):
                widths[idx] = max(widths[idx], len(cell))

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(str_headers)) + " |"
    lines = [sep, header_line, sep]
    for row in str_rows:
        padded = [
            (row[i] if i < len(row) else "").ljust(widths[i])
            for i in range(len(widths))
        ]
        lines.append("| " + " | ".join(padded) + " |")
    lines.append(sep)
    return "\n".join(lines)
