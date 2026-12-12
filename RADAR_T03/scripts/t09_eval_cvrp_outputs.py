#!/usr/bin/env python3
"""Evaluate CVRP adapters and retain raw outputs for failure diagnosis."""

from __future__ import annotations

import argparse
import ast
import json
import re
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


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def parse_routes(text: str) -> list[list[int]] | None:
    match = re.search(r"Routes:\s*(\[\[.*\]\])", text, re.DOTALL)
    if not match:
        return None
    try:
        routes = ast.literal_eval(match.group(1))
    except (SyntaxError, ValueError):
        return None
    return routes if isinstance(routes, list) else None


def classify_output(
    generated: str,
    instance: list,
    generation_hit_limit: bool,
) -> tuple[str, float | None]:
    if generation_hit_limit:
        return "max_generation_length", None
    routes = parse_routes(generated)
    if routes is None:
        return "parse_failure", None

    coords = np.asarray(instance[0], dtype=np.float64)
    demands = np.asarray(instance[1], dtype=np.float64)
    capacity = float(instance[2])
    required = set(range(1, len(coords)))
    interior = []
    total = 0.0
    for route in routes:
        if not isinstance(route, list) or not route or route[0] != 0 or route[-1] != 0:
            return "other_invalid_route", None
        if any(not isinstance(node, int) or node < 0 or node >= len(coords) for node in route):
            return "other_invalid_route", None
        customer_nodes = route[1:-1]
        if sum(demands[node] for node in customer_nodes) > capacity + 1e-9:
            return "over_capacity", None
        interior.extend(customer_nodes)
        for left, right in zip(route, route[1:], strict=False):
            total += float(np.linalg.norm(coords[left] - coords[right]))

    counts = Counter(interior)
    if any(count > 1 for count in counts.values()):
        return "duplicate_node", None
    visited = set(interior)
    if visited != required:
        return "missing_node", None
    return "feasible", total


def parse_model(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("model must be NAME=PATH")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("model must be NAME=PATH")
    return name, Path(path)


def evaluate(
    *,
    base_model: Path,
    tokenizer: AutoTokenizer,
    adapter: Path,
    tests: list[dict],
    max_new_tokens: int,
    batch_size: int,
) -> dict[str, object]:
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model = PeftModel.from_pretrained(base, adapter)
    model.eval()
    results = []
    for offset in range(0, len(tests), batch_size):
        batch = tests[offset : offset + batch_size]
        prompts = [
            PROMPT.format(instruction=item["instruction"], input=item["input"])
            for item in batch
        ]
        encoded = tokenizer(
            prompts,
            padding=True,
            return_tensors="pt",
            truncation=True,
            max_length=8192,
        ).to(0)
        with torch.inference_mode():
            output = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        prompt_width = encoded["input_ids"].shape[1]
        for row, item in enumerate(batch):
            generated_ids = output[row, prompt_width:]
            clean_ids = (
                generated_ids[generated_ids != tokenizer.pad_token_id]
                if tokenizer.pad_token_id is not None
                else generated_ids
            )
            generated = tokenizer.decode(clean_ids, skip_special_tokens=True)
            hit_limit = (
                len(clean_ids) >= max_new_tokens
                and (
                    tokenizer.eos_token_id is None
                    or len(clean_ids) == 0
                    or int(clean_ids[-1]) != tokenizer.eos_token_id
                )
            )
            category, cost = classify_output(generated, item["instance"], hit_limit)
            reference_match = re.search(r"(?:Objective|Makespan):\s*([0-9.]+)", item["output"])
            reference = float(reference_match.group(1)) if reference_match else None
            gap_percent = (
                (cost - reference) / reference * 100.0
                if cost is not None and reference is not None and reference > 0
                else None
            )
            results.append(
                {
                    "index": item.get("index"),
                    "category": category,
                    "cost": cost,
                    "reference": reference,
                    "gap_percent": gap_percent,
                    "generated_tokens": int(clean_ids.shape[0]),
                    "raw_output": generated,
                }
            )
        print(f"{adapter.name}: {len(results)}/{len(tests)}", flush=True)
    del model, base
    torch.cuda.empty_cache()

    category_counts = Counter(result["category"] for result in results)
    feasible_results = [result for result in results if result["category"] == "feasible"]
    examples = []
    for category in (
        "parse_failure",
        "missing_node",
        "duplicate_node",
        "over_capacity",
        "max_generation_length",
        "other_invalid_route",
    ):
        matching = [result for result in results if result["category"] == category]
        examples.extend(matching[:3])
    for result in results:
        if len(examples) >= 3:
            break
        if result["category"] == "feasible":
            examples.append(result)
    return {
        "adapter": str(adapter),
        "instances": len(results),
        "feasible": len(feasible_results),
        "feasibility_rate": len(feasible_results) / max(1, len(results)),
        "gap_percent_mean": (
            float(np.mean([result["gap_percent"] for result in feasible_results]))
            if feasible_results
            else None
        ),
        "category_counts": dict(sorted(category_counts.items())),
        "raw_examples": examples[:3],
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--test-file", type=Path, required=True)
    parser.add_argument("--model", action="append", type=parse_model, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    tests = [
        item
        for item in json.loads(args.test_file.read_text())
        if int(item.get("num_nodes", -1)) == 50
    ][: args.limit]
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "left"
    payload = {
        "stage": "supplement4_diagnosis",
        "instances_requested": args.limit,
        "instances_loaded": len(tests),
        "max_new_tokens": args.max_new_tokens,
        "models": {},
    }
    for name, adapter in args.model:
        result = evaluate(
            base_model=args.base_model,
            tokenizer=tokenizer,
            adapter=adapter,
            tests=tests,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
        )
        payload["models"][name] = result
        print(
            name,
            result["feasible"],
            result["instances"],
            result["gap_percent_mean"],
            result["category_counts"],
            flush=True,
        )
        write_json(args.output, payload)


if __name__ == "__main__":
    main()
