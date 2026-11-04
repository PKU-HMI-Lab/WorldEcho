#!/usr/bin/env python3
"""Combine audited WanWorld intervention manifests without changing rows."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    source_records = []
    tasks = Counter()
    group_ids = set()
    for source in args.source:
        audit_path = source.with_suffix(".audit.json")
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit.get("status") != "pass":
            raise ValueError(f"source audit mismatch: {source}")
        source_records.append(
            {
                "manifest": str(source),
                "audit": str(audit_path),
            }
        )
        with source.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("format") != "wanworld_intervention_pair_group_v1":
                    raise ValueError(f"unsupported row: {source}:{line_number}")
                group_id = str(row.get("pair_group_id"))
                if group_id in group_ids:
                    raise ValueError(f"duplicate pair_group_id: {group_id}")
                group_ids.add(group_id)
                tasks[str(row["task"])] += len(row["pairs"])
                rows.append(row)
    if len(tasks) != len(args.source):
        raise ValueError(f"expected one distinct task per source, got {dict(tasks)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    tmp.replace(args.output)

    summary = {
        "format": "wanworld_intervention_pair_manifest_summary_v1",
        "pair_groups": len(rows),
        "pairs": sum(tasks.values()),
        "tasks": sorted(tasks),
        "pairs_per_task": dict(sorted(tasks.items())),
        "context_assurance": ["observable_strict_v1"],
        "sources": source_records,
    }
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    audit = {
        "format": "wanworld_intervention_pair_manifest_composition_audit_v1",
        "status": "pass",
        "manifest": str(args.output),
        "pair_groups": len(rows),
        "pairs": sum(tasks.values()),
        "tasks": len(tasks),
        "pairs_per_task": dict(sorted(tasks.items())),
        "source_audits_verified": True,
        "sources": source_records,
    }
    args.output.with_suffix(".audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
