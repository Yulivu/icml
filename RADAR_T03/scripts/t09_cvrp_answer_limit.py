#!/usr/bin/env python3
"""Measure valid CVRP SFT answer lengths for the 20-hour evaluation."""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import time
from pathlib import Path

from transformers import AutoTokenizer


NODE = re.compile(r"Node\s+(\d+),\s*coordinates:\s*\[[^\]]+\],\s*demand:\s*([-+\d.eE]+)")
ROUTES = re.compile(r"Routes:\s*(\[\[.*?\]\])", re.DOTALL)


def valid_answer(item: dict) -> bool:
    try:
        n = int(item["num_nodes"])
        demands = {int(i): float(d) for i, d in NODE.findall(item["input"])}
        capacity = float(item["vehicle_capacity"])
        match = ROUTES.search(item["output"])
        if match is None or set(demands) != set(range(n)) or not math.isfinite(capacity):
            return False
        routes = ast.literal_eval(match.group(1))
        if not isinstance(routes, list) or not routes:
            return False
        customers = []
        for route in routes:
            if not isinstance(route, list) or not route or route[0] != 0 or route[-1] != 0:
                return False
            interior = route[1:-1]
            if any(type(node) is not int or node <= 0 or node >= n for node in interior):
                return False
            if sum(demands[node] for node in interior) > capacity + 1e-9:
                return False
            customers.extend(interior)
        return sorted(customers) == list(range(1, n))
    except (KeyError, ValueError, TypeError, SyntaxError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--run-json", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    run = json.loads(args.run_json.read_text())
    examples = json.loads(args.train_file.read_text())[: int(run["examples_used"])]
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    valid = []
    invalid = 0
    for index, item in enumerate(examples):
        if valid_answer(item):
            valid.append((index, item))
        else:
            invalid += 1
    if not valid:
        raise RuntimeError("No valid CVRP answers found")
    maximum = 0
    maximum_index = None
    by_n: dict[str, int] = {}
    for offset in range(0, len(valid), 256):
        batch = valid[offset : offset + 256]
        texts = [str(item["output"]) + (tokenizer.eos_token or "") for _, item in batch]
        encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
        for (index, item), ids in zip(batch, encoded, strict=True):
            length = len(ids)
            by_n[str(item["num_nodes"])] = max(by_n.get(str(item["num_nodes"]), 0), length)
            if length > maximum:
                maximum, maximum_index = length, index
    result = {
        "training_examples_checked": len(examples),
        "valid_answers": len(valid),
        "invalid_answers": invalid,
        "max_answer_tokens_including_eos": maximum,
        "max_answer_example_index": maximum_index,
        "max_by_num_nodes": by_n,
        "max_new_tokens": math.ceil(1.25 * maximum),
        "seconds": time.monotonic() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
