#!/usr/bin/env python3
"""Standard-stack CVRP GRPO L1 for T09 queue L."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer


def load_examples(path: Path, limit: int) -> list[dict]:
    payload = json.loads(path.read_text())
    return payload[:limit]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-examples", type=int, default=2000)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--max-prompt-length", type=int, default=8192)
    parser.add_argument("--max-completion-length", type=int, default=1000)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    from rewards import feasibility_reward_func_cvrp, optimality_reward_func_cvrp

    examples = load_examples(args.repo / "data/rl/cvrp/train/train_rl.json", args.max_examples)
    prompt_template = """Below is an instruction describing a combinatorial optimization problem. It is paired with an input that provides the data of the instance.
Your task is to produce a feasible solution that optimizes (minimizes or maximizes) the given objective. You can reason about how to achieve that in the <reasoning></reasoning> section.

### Instruction:{instruction}

### Input:{input}

### Response:"""
    records = []
    for item in examples:
        records.append(
            {
                "prompt": prompt_template.format(
                    instruction=item["instruction"], input=item["input"]
                ),
                "ground_truth": item["output"],
                "instance_coords": item["instance"][0],
                "instance_demands": item["instance"][1],
                "instance_capacity": item["instance"][2],
            }
        )
    dataset = Dataset.from_list(records)
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    sft_model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
    merged = sft_model.merge_and_unload()
    reference = copy.deepcopy(merged).to("cuda")
    reference.eval()
    reference.requires_grad_(False)
    merged = copy.deepcopy(merged)
    model = merged
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    config = GRPOConfig(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=8,
        gradient_accumulation_steps=8,
        num_train_epochs=1,
        max_steps=args.max_steps,
        learning_rate=1e-6,
        beta=0.05,
        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        use_vllm=False,
        bf16=True,
        optim="adamw_torch",
        logging_steps=1,
        save_steps=50,
        save_total_limit=2,
        report_to=[],
        remove_unused_columns=False,
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[optimality_reward_func_cvrp, feasibility_reward_func_cvrp],
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    trainer.ref_model = reference
    checkpoints = sorted(
        (
            path
            for path in args.output_dir.glob("checkpoint-*")
            if path.is_dir() and path.name.removeprefix("checkpoint-").isdigit()
        ),
        key=lambda path: int(path.name.removeprefix("checkpoint-")),
    )
    resume_from = None if args.no_resume or not checkpoints else checkpoints[-1]
    if resume_from is not None:
        print(f"Resuming from {resume_from}", flush=True)
        trainer.train(resume_from_checkpoint=str(resume_from))
    else:
        trainer.train()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    (args.output_dir / "run.json").write_text(
        json.dumps(
            {
                "group": "L1",
                "problem": "cvrp",
                "engine": "transformers-peft",
                "generation_backend": "transformers.generate",
                "num_generations": args.num_generations,
                "max_prompt_length": args.max_prompt_length,
                "max_completion_length": args.max_completion_length,
                "max_examples": args.max_examples,
                "max_steps": args.max_steps,
                "per_device_train_batch_size": 8,
                "gradient_accumulation_steps": 8,
                "learning_rate": 1e-6,
                "beta": 0.05,
                "optim": "adamw_torch",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
