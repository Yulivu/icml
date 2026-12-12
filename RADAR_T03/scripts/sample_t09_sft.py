#!/usr/bin/env python3
"""Sample n <= 50 owner SFT examples with a fixed seed."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--problem", choices=("tsp", "cvrp", "pfsp"), required=True)
    parser.add_argument("--limit", type=int, default=60000)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    payload = json.loads(args.source.read_text())
    if isinstance(payload, dict):
        payload = payload.get("data", payload.get("train", []))
    key = "n" if args.problem == "pfsp" else "num_nodes"
    candidates = [
        item
        for item in payload
        if int(item.get(key, 10**9)) <= 50
    ]
    rng = random.Random(args.seed)
    if len(candidates) > args.limit:
        selected = rng.sample(candidates, args.limit)
    else:
        selected = candidates
    rng.shuffle(selected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selected, indent=2) + "\n")
    (args.output.parent / f"{args.problem}_sample_meta.json").write_text(
        json.dumps(
            {
                "problem": args.problem,
                "source": str(args.source),
                "source_examples": len(payload),
                "n_le_50_examples": len(candidates),
                "selected_examples": len(selected),
                "seed": args.seed,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "problem": args.problem,
                "source_examples": len(payload),
                "n_le_50_examples": len(candidates),
                "selected_examples": len(selected),
            }
        )
    )


if __name__ == "__main__":
    main()
