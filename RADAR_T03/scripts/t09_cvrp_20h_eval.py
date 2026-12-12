#!/usr/bin/env python3
"""Greedy CVRP SFT/RL evaluation with the correct stacked adapters."""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPT = """Below is an instruction describing a combinatorial optimization problem. It is paired with an input that provides the data of the instance.
Your task is to produce a feasible solution that optimizes (minimizes or maximizes) the given objective. You can reason about how to achieve that in the <reasoning></reasoning> section.

### Instruction:{instruction}

### Input:{input}

### Response:"""


def classify(text: str, instance: list, hit_limit: bool) -> tuple[str, float | None]:
    if hit_limit:
        return "max_generation_length", None
    match = re.search(r"Routes:\s*(\[\[.*?\]\])", text, re.DOTALL)
    if not match:
        return "parse_failure", None
    try:
        routes = ast.literal_eval(match.group(1))
    except (SyntaxError, ValueError):
        return "parse_failure", None
    if not isinstance(routes, list) or not routes:
        return "other_invalid_route", None
    coords = np.asarray(instance[0], dtype=np.float64)
    demands = np.asarray(instance[1], dtype=np.float64)
    capacity = float(instance[2])
    customers = []
    cost = 0.0
    for route in routes:
        if not isinstance(route, list) or not route or route[0] != 0 or route[-1] != 0:
            return "other_invalid_route", None
        if any(type(node) is not int or node < 0 or node >= len(coords) for node in route):
            return "other_invalid_route", None
        interior = route[1:-1]
        if any(node == 0 for node in interior):
            return "other_invalid_route", None
        if sum(demands[node] for node in interior) > capacity + 1e-9:
            return "over_capacity", None
        customers.extend(interior)
        cost += sum(float(np.linalg.norm(coords[a] - coords[b])) for a, b in zip(route, route[1:]))
    if len(customers) != len(set(customers)):
        return "duplicate_node", None
    if set(customers) != set(range(1, len(coords))):
        return "missing_node", None
    return "feasible", cost


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--rl-adapter", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--answer-limit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.label):
        raise ValueError("label must be a simple filename")
    max_new_tokens = int(json.loads(args.answer_limit.read_text())["max_new_tokens"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = [args.output_dir / f"{args.label}_n{n}.{ext}" for n in (20, 50) for ext in ("jsonl", "json")]
    if any(path.exists() for path in paths):
        raise FileExistsError("evaluation output already exists")

    tokenizer = AutoTokenizer.from_pretrained(args.sft_adapter)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map={"": 0}
    )
    model = PeftModel.from_pretrained(base, args.sft_adapter).merge_and_unload()
    if args.rl_adapter is not None:
        model = PeftModel.from_pretrained(model, args.rl_adapter)
    model.eval()
    for n in (20, 50):
        started = time.monotonic()
        data = args.data_root / f"n{n}"
        tests = json.loads((data / "test.json").read_text())[: args.limit]
        with np.load(data / "reference_solutions.npz") as references:
            costs = references["costs"][: args.limit].copy()
            seeds = references["seeds"][: args.limit].copy()
        if len(tests) != args.limit or len(costs) != args.limit:
            raise ValueError(f"n={n} has fewer than {args.limit} examples or references")
        if any(int(item["num_nodes"]) != n or int(item["seed"]) != int(seed) for item, seed in zip(tests, seeds, strict=True)):
            raise ValueError(f"n={n} reference seed/order mismatch")
        results = []
        raw_path = args.output_dir / f"{args.label}_n{n}.jsonl"
        with raw_path.open("x") as raw:
            for offset in range(0, len(tests), args.batch_size):
                batch = tests[offset : offset + args.batch_size]
                prompts = [PROMPT.format(instruction=x["instruction"], input=x["input"]) for x in batch]
                encoded = tokenizer(prompts, padding=True, return_tensors="pt").to("cuda:0")
                if encoded["input_ids"].shape[1] > 8192:
                    raise ValueError("prompt exceeds the old L1 8192-token limit")
                with torch.inference_mode():
                    output = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False)
                prompt_width = encoded["input_ids"].shape[1]
                for j, item in enumerate(batch):
                    ids = output[j, prompt_width:].tolist()
                    eos = tokenizer.eos_token_id
                    eos_at = ids.index(eos) if eos is not None and eos in ids else None
                    clean = ids[: eos_at + 1] if eos_at is not None else ids
                    text = tokenizer.decode(clean, skip_special_tokens=True)
                    hit_limit = eos_at is None and len(clean) >= max_new_tokens
                    category, cost = classify(text, item["instance"], hit_limit)
                    reference = float(costs[offset + j])
                    gap = (cost - reference) / reference * 100 if cost is not None and reference > 0 else None
                    result = {
                        "index": item.get("index"), "seed": item["seed"],
                        "category": category, "cost": cost, "reference": reference,
                        "gap_percent": gap, "generated_tokens": len(clean), "raw_output": text,
                    }
                    raw.write(json.dumps(result, ensure_ascii=False) + "\n")
                    raw.flush()
                    results.append(result)
                print(f"{args.label} n={n} {len(results)}/{len(tests)}", flush=True)
        feasible = [x for x in results if x["category"] == "feasible"]
        gaps = [x["gap_percent"] for x in feasible if x["gap_percent"] is not None]
        summary = {
            "label": args.label, "n": n, "instances": len(results),
            "feasible": len(feasible), "feasibility_rate": len(feasible) / len(results),
            "gap_percent_mean": sum(gaps) / len(gaps) if gaps else None,
            "category_counts": dict(Counter(x["category"] for x in results)),
            "max_new_tokens": max_new_tokens, "batch_size": args.batch_size,
            "sft_adapter": str(args.sft_adapter),
            "rl_adapter": str(args.rl_adapter) if args.rl_adapter else None,
            "seconds": time.monotonic() - started, "raw_outputs": str(raw_path),
        }
        with (args.output_dir / f"{args.label}_n{n}.json").open("x") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
