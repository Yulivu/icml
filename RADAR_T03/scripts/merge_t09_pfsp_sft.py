#!/usr/bin/env python3
"""Build the PFSP SFT set without test or RL-instance leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


def load_json(path: Path) -> list[dict]:
    payload = json.loads(path.read_text())
    if isinstance(payload, dict):
        payload = payload.get("data", payload.get("train", []))
    if not isinstance(payload, list):
        raise TypeError(f"expected a list in {path}")
    return payload


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def instance_hash(item: dict) -> str:
    if "instance" not in item:
        raise KeyError(f"record has no instance field: {sorted(item)}")
    canonical = json.dumps(item["instance"], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--rl-file", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--previous-owner-fallback", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=60000)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()

    tests = []
    for n in (20, 50, 100):
        tests.extend(load_json(args.test_root / f"n{n}" / "test.json"))
    rl = load_json(args.rl_file)
    blocked = {instance_hash(item) for item in tests}
    blocked.update(instance_hash(item) for item in rl)

    source_metadata = []
    selected = []
    selected_hashes = set()
    for path in args.candidate:
        records = load_jsonl(path)
        source_hashes = {instance_hash(item) for item in records}
        kept = 0
        blocked_hits = 0
        duplicate_hits = 0
        for item in records:
            digest = instance_hash(item)
            if digest in blocked:
                blocked_hits += 1
                continue
            if digest in selected_hashes:
                duplicate_hits += 1
                continue
            selected.append(item)
            selected_hashes.add(digest)
            kept += 1
            if len(selected) >= args.limit:
                break
        source_metadata.append(
            {
                "path": str(path),
                "records": len(records),
                "unique_instances": len(source_hashes),
                "internal_duplicates": len(records) - len(source_hashes),
                "blocked_test_or_rl": blocked_hits,
                "duplicate_across_sources": duplicate_hits,
                "kept": kept,
            }
        )
        if len(selected) >= args.limit:
            break

    owner_metadata = None
    if args.previous_owner_fallback is not None:
        owner = load_json(args.previous_owner_fallback)
        owner_hashes = {instance_hash(item) for item in owner}
        rl_hashes = {instance_hash(item) for item in rl}
        owner_metadata = {
            "path": str(args.previous_owner_fallback),
            "records": len(owner),
            "unique_instances": len(owner_hashes),
            "overlap_with_rl": len(owner_hashes & rl_hashes),
            "used_for_training": False,
            "reason": "the available 3,200-record owner fallback is identical to RL data",
        }

    if len(selected) < args.limit:
        raise RuntimeError(f"only {len(selected)} unique non-test/non-RL records; need {args.limit}")
    random.Random(args.seed).shuffle(selected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selected, indent=2) + "\n")
    metadata = {
        "problem": "pfsp",
        "selected_examples": len(selected),
        "source_order": [str(path) for path in args.candidate],
        "test_examples": len(tests),
        "test_unique_instances": len({instance_hash(item) for item in tests}),
        "rl_examples": len(rl),
        "rl_unique_instances": len({instance_hash(item) for item in rl}),
        "blocked_unique_instances": len(blocked),
        "sources": source_metadata,
        "owner_fallback_audit": owner_metadata,
        "shuffle_seed": args.seed,
        "selection_rule": "all data must be disjoint from test and RL by canonical instance hash",
    }
    args.metadata.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
