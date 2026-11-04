#!/usr/bin/env python3
"""Promote an audited paired manifest to WanWorld Intervention naming."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_SOURCE = Path("/path/to/source_pairs.jsonl")
DEFAULT_OUTPUT = Path("/path/to/intervention_pairs.jsonl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.source.is_file():
        raise FileNotFoundError(args.source)
    rows = []
    with args.source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            # Legacy AEFM v1 rows may use a historical model prefix.
            row_format = str(row.get("format", ""))
            if not (row_format.endswith("_aefm_pair_group_v1") or row_format == "wanworld_intervention_pair_group_v1"):
                raise ValueError(f"unsupported source row at line {line_number}")
            row["format"] = "wanworld_intervention_pair_group_v1"
            rows.append(row)
    if not rows:
        raise ValueError(f"empty source manifest: {args.source}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    summary = {
        "format": "wanworld_intervention_pair_manifest_summary_v1",
        "source_manifest": str(args.source),
        "pair_groups": len(rows),
        "pairs": sum(len(row["pairs"]) for row in rows),
        "tasks": sorted({str(row["task"]) for row in rows}),
        "context_assurance": sorted({str(row.get("context_assurance", "")) for row in rows}),
    }
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
