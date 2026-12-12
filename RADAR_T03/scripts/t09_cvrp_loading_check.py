#!/usr/bin/env python3
"""Check the CVRP base, SFT adapter, and initial RL adapter loading chain."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPT = """Below is an instruction describing a combinatorial optimization problem. It is paired with an input that provides the data of the instance.
Your task is to produce a feasible solution that optimizes (minimizes or maximizes) the given objective. You can reason about how to achieve that in the <reasoning></reasoning> section.

### Instruction:{instruction}

### Input:{input}

### Response:"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--test20", type=Path, required=True)
    parser.add_argument("--test50", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.sft_adapter)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    prompts = []
    for path in (args.test20, args.test50):
        item = json.loads(path.read_text())[0]
        prompts.append(PROMPT.format(instruction=item["instruction"], input=item["input"]))

    def logits(model):
        model.eval()
        values = []
        with torch.inference_mode():
            for prompt in prompts:
                encoded = tokenizer(prompt, return_tensors="pt").to("cuda:0")
                result = model(**encoded, logits_to_keep=1, use_cache=False).logits
                values.append(result[0, -1].float().cpu())
        return values

    def compare(left, right):
        return [
            {
                "max_abs_logit_difference": float((a - b).abs().max().item()),
                "mean_abs_logit_difference": float((a - b).abs().mean().item()),
                "left_top1_token": int(a.argmax().item()),
                "right_top1_token": int(b.argmax().item()),
                "finite": bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
            }
            for a, b in zip(left, right, strict=True)
        ]

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map={"": 0}
    )
    base_logits = logits(model)
    model = PeftModel.from_pretrained(model, args.sft_adapter)
    sft_logits = logits(model)
    model = model.merge_and_unload()
    merged_logits = logits(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        ),
    )
    rl_initial_logits = logits(model)
    result = {
        "base_model": str(args.base_model),
        "sft_adapter": str(args.sft_adapter),
        "prompt_sizes": [20, 50],
        "base_vs_sft": compare(base_logits, sft_logits),
        "sft_vs_merged": compare(sft_logits, merged_logits),
        "merged_vs_initial_rl_lora": compare(merged_logits, rl_initial_logits),
        "seconds": time.monotonic() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
