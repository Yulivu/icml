#!/usr/bin/env python3
"""Evaluate old-SFT L-fast CVRP pilots on 200 n=50 instances."""

from __future__ import annotations

import argparse
import ast
import json
import re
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


def parse_routes(text: str) -> list[list[int]] | None:
    match = re.search(r"Routes:\s*(\[\[.*\]\])", text, re.DOTALL)
    if not match:
        return None
    try:
        routes = ast.literal_eval(match.group(1))
    except (SyntaxError, ValueError):
        return None
    return routes if isinstance(routes, list) else None


def instance_cost(routes: list[list[int]] | None, instance: list) -> float | None:
    if routes is None:
        return None
    coords = np.asarray(instance[0], dtype=np.float64)
    demands = np.asarray(instance[1], dtype=np.float64)
    capacity = float(instance[2])
    required = set(range(1, len(coords)))
    visited: set[int] = set()
    total = 0.0
    for route in routes:
        if not route or route[0] != 0 or route[-1] != 0:
            return None
        if any(node < 0 or node >= len(coords) for node in route):
            return None
        visited.update(route[1:-1])
        if sum(demands[node] for node in route if node != 0) > capacity + 1e-9:
            return None
        for left, right in zip(route, route[1:], strict=False):
            total += float(np.linalg.norm(coords[left] - coords[right]))
    return total if visited == required else None


def bootstrap_interval(values: np.ndarray, seed: int = 20261209) -> list[float]:
    if values.size == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(10000, values.size), replace=True).mean(axis=1)
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def evaluate_model(
    *,
    base_model: Path,
    adapter: Path,
    tokenizer: AutoTokenizer,
    tests: list[dict],
) -> dict:
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model = PeftModel.from_pretrained(base, adapter)
    model.eval()
    feasible = []
    costs = []
    for item in tests:
        prompt = PROMPT.format(instruction=item["instruction"], input=item["input"])
        encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=8192).to(0)
        with torch.inference_mode():
            output = model.generate(**encoded, max_new_tokens=512, do_sample=False)
        generated = tokenizer.decode(
            output[0, encoded["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        cost = instance_cost(parse_routes(generated), item["instance"])
        feasible.append(cost is not None and np.isfinite(cost))
        costs.append(float(cost) if cost is not None else float("nan"))
    del model, base
    torch.cuda.empty_cache()
    references = []
    for item in tests:
        match = re.search(r"(?:Objective|Makespan):\s*([0-9.]+)", item["output"])
        references.append(float(match.group(1)) if match else float("nan"))
    references_array = np.asarray(references, dtype=np.float64)
    cost_array = np.asarray(costs, dtype=np.float64)
    gaps = (cost_array[feasible] - references_array[feasible]) / references_array[feasible] * 100
    return {
        "adapter": str(adapter),
        "feasible": int(sum(feasible)),
        "instances": len(tests),
        "feasibility_rate": float(np.mean(feasible)),
        "gap_percent_mean": float(gaps.mean()) if gaps.size else None,
        "costs": cost_array.tolist(),
        "feasible_flags": [bool(value) for value in feasible],
        "gaps": gaps.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--test-file", type=Path, required=True)
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--l1-dir", type=Path, required=True)
    parser.add_argument("--l3-dir", type=Path, required=True)
    parser.add_argument("--l4-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()
    tests = json.loads(args.test_file.read_text())[: args.limit]
    tokenizer = AutoTokenizer.from_pretrained(args.sft_adapter)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "left"
    models = {
        "SFT": args.sft_adapter,
        "L1@50": args.l1_dir / "checkpoint-50",
        "L1@100": args.l1_dir / "checkpoint-100",
        "L3@50": args.l3_dir / "checkpoint-50",
        "L3@100": args.l3_dir / "checkpoint-100",
        "L4@50": args.l4_dir / "checkpoint-50",
        "L4@100": args.l4_dir / "checkpoint-100",
    }
    output = {"stage": "pilot_fast", "instances_requested": args.limit, "models": {}}
    for name, adapter in models.items():
        if not adapter.exists():
            print(f"SKIP {name}: missing {adapter}", flush=True)
            continue
        result = evaluate_model(
            base_model=args.base_model,
            adapter=adapter,
            tokenizer=tokenizer,
            tests=tests,
        )
        output["models"][name] = result
        print(
            name,
            result["feasible"],
            result["instances"],
            result["gap_percent_mean"],
            flush=True,
        )
    names = [
        name
        for name in models
        if name in output["models"]
    ]
    pairs = {}
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            both = np.asarray(output["models"][left]["feasible_flags"]) & np.asarray(
                output["models"][right]["feasible_flags"]
            )
            if not both.any():
                pairs[f"{left}-{right}"] = {
                    "instances": 0,
                    "mean_gap_difference": None,
                    "ci95": [None, None],
                }
                continue
            left_costs = np.asarray(output["models"][left]["costs"])[both]
            right_costs = np.asarray(output["models"][right]["costs"])[both]
            references = np.asarray(
                [
                    float(re.search(r"(?:Objective|Makespan):\s*([0-9.]+)", item["output"]).group(1))
                    for item, keep in zip(tests, both, strict=True)
                    if keep
                ]
            )
            diff = (left_costs - right_costs) / references * 100.0
            pairs[f"{left}-{right}"] = {
                "instances": int(both.sum()),
                "mean_gap_difference": float(diff.mean()),
                "ci95": bootstrap_interval(diff),
            }
    output["paired"] = pairs
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"pairs": pairs}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
