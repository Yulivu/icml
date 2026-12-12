#!/usr/bin/env python3
"""Small greedy SFT gate evaluator for T09 queue L."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def parse_int_list(text: str) -> list[int] | None:
    match = re.search(r"\[([^\]]+)\]", text)
    if not match:
        return None
    try:
        return [int(value.strip()) for value in match.group(1).split(",")]
    except ValueError:
        return None


def tsp_cost(order: list[int], coords: list[list[float]]) -> float | None:
    n = len(coords)
    if len(order) == n + 1 and order[0] == order[-1]:
        order = order[:-1]
    if sorted(order) != list(range(n)) or len(order) != n:
        return None
    points = np.asarray(coords, dtype=np.float64)
    return float(
        sum(
            np.linalg.norm(points[order[i]] - points[(i + 1) % len(order)])
            for i in range(len(order))
        )
    )


def cvrp_cost(routes: list[list[int]] | None, instance: list, capacity: float) -> float | None:
    if routes is None:
        return None
    coords, demands = np.asarray(instance[0], dtype=np.float64), np.asarray(instance[1], dtype=np.float64)
    required = set(range(1, len(coords)))
    visited: set[int] = set()
    total = 0.0
    for route in routes:
        if not route or route[0] != 0 or route[-1] != 0:
            return None
        if any(node < 0 or node >= len(demands) for node in route):
            return None
        visited.update(route[1:-1])
        if sum(demands[node] for node in route if node != 0) > capacity + 1e-9:
            return None
        for a, b in zip(route, route[1:], strict=False):
            total += float(np.linalg.norm(coords[a] - coords[b]))
    return total if visited == required else None


def pfsp_cost(order: list[int], instance: list) -> float | None:
    n = len(instance)
    if sorted(order) != list(range(1, n + 1)) or len(order) != n:
        return None
    pt = np.asarray(instance, dtype=np.float64)
    completion = np.zeros((pt.shape[1], n), dtype=np.float64)
    for column, job in enumerate(order):
        job -= 1
        for machine in range(pt.shape[1]):
            previous_job = completion[machine, column - 1] if column else 0.0
            previous_machine = completion[machine - 1, column] if machine else 0.0
            completion[machine, column] = max(previous_job, previous_machine) + pt[job, machine]
    return float(completion[-1, -1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--test-file", type=Path)
    parser.add_argument("--problem", choices=("tsp", "cvrp", "pfsp"), required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    test_file = (
        args.test_file
        if args.test_file is not None
        else args.repo / "data/sft" / args.problem / "eval/test.json"
    )
    tests = json.loads(test_file.read_text())
    if args.problem == "pfsp":
        tests = [item for item in tests if int(item.get("n", -1)) == args.n][: args.limit]
    else:
        tests = [item for item in tests if int(item.get("num_nodes", -1)) == args.n][: args.limit]
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()
    prompt_template = """Below is an instruction describing a combinatorial optimization problem. It is paired with an input that provides the data of the instance.
Your task is to produce a feasible solution that optimizes (minimizes or maximizes) the given objective.

### Instruction:{instruction}

### Input:{input}

### Response:"""
    feasible = 0
    gaps = []
    for item in tests:
        prompt = prompt_template.format(instruction=item["instruction"], input=item["input"])
        encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=8192).to(0)
        with torch.inference_mode():
            output = model.generate(**encoded, max_new_tokens=512, do_sample=False)
        generated = tokenizer.decode(output[0, encoded["input_ids"].shape[1] :], skip_special_tokens=True)
        cost = None
        if args.problem == "tsp":
            order = parse_int_list(generated)
            cost = tsp_cost(order, item["instance"]) if order else None
        elif args.problem == "cvrp":
            match = re.search(r"Routes:\s*(\[\[.*\]\])", generated, re.DOTALL)
            if match:
                try:
                    routes = json.loads(match.group(1))
                    cost = cvrp_cost(routes, item["instance"], float(item.get("vehicle_capacity", item["instance"][2])))
                except (json.JSONDecodeError, KeyError, TypeError):
                    cost = None
        else:
            order = parse_int_list(generated)
            cost = pfsp_cost(order, item["instance"]) if order else None
        if cost is not None and np.isfinite(cost):
            feasible += 1
            reference_match = re.search(r"(?:Objective|Makespan):\s*([0-9.]+)", item["output"])
            if reference_match:
                reference = float(reference_match.group(1))
                if reference > 0:
                    gaps.append((cost - reference) / reference * 100.0)
    result = {
        "problem": args.problem,
        "n": args.n,
        "instances": len(tests),
        "feasible": feasible,
        "feasibility_rate": feasible / max(1, len(tests)),
        "gap_percent_mean": float(np.mean(gaps)) if gaps else None,
        "sft_ok": feasible / max(1, len(tests)) >= 0.90,
    }
    write(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
