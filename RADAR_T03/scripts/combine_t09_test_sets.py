#!/usr/bin/env python3
"""Combine completed T09 JSONL shards into owner-format JSON and references."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--problem", choices=("tsp", "cvrp", "pfsp"), required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--count", type=int, default=500)
    args = parser.parse_args()
    root = args.root / args.problem / f"n{args.n}"
    output = root / "instances.jsonl"
    if not output.exists():
        raise FileNotFoundError(output)
    records = [
        json.loads(line)
        for line in output.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(records) < args.count:
        raise RuntimeError(f"incomplete: {len(records)}/{args.count}")
    public = [{key: value for key, value in row.items() if not key.startswith("reference_")} for row in records]
    (root / "test.json").write_text(
        json.dumps(public, indent=2) + "\n",
        encoding="utf-8",
    )
    np.savez_compressed(
        root / "reference_solutions.npz",
        costs=np.asarray([row["reference_cost"] for row in records], dtype=np.float32),
        actions=np.asarray([row["reference_action"] for row in records], dtype=object),
        seeds=np.asarray([row["seed"] for row in records], dtype=np.int64),
    )
    (root / "complete.json").write_text(
        json.dumps(
            {
                "problem": args.problem,
                "n": args.n,
                "count": len(records),
                "path": str(root),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"problem": args.problem, "n": args.n, "count": len(records)}))


if __name__ == "__main__":
    main()
