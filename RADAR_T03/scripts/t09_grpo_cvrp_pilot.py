#!/usr/bin/env python3
"""Fast L3/L4 CVRP pilots on the legacy SFT model."""

from __future__ import annotations

import argparse
import ast
import copy
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer


def load_examples(path: Path, limit: int) -> list[dict]:
    return json.loads(path.read_text())[:limit]


def _edge_weights(answer: str, coords: list[list[float]]) -> list[float]:
    match = re.search(r"Routes:\s*(\[\[.*\]\])", answer, re.DOTALL)
    if not match:
        return []
    try:
        routes = ast.literal_eval(match.group(1))
    except (SyntaxError, ValueError):
        return []
    points = torch.as_tensor(coords, dtype=torch.float64)
    edges = []
    for route in routes:
        for left, right in zip(route, route[1:]):
            edges.append(float(torch.linalg.vector_norm(points[left] - points[right])))
    if not edges:
        return []
    mean = max(sum(edges) / len(edges), 1e-12)
    return [1.0 + abs(edge - mean) / mean for edge in edges]


class PilotTrainer(GRPOTrainer):
    def __init__(self, *args, variant: str, target_tokenizer, **kwargs):
        super().__init__(*args, **kwargs)
        self.variant = variant
        self.target_tokenizer = target_tokenizer

    def _prepare_inputs(self, inputs):
        prepared = super()._prepare_inputs(inputs)
        target_texts = [
            str(item["ground_truth"]) + self.target_tokenizer.eos_token
            for item in inputs
        ]
        encoded = self.target_tokenizer(
            target_texts,
            return_tensors="pt",
            padding=True,
            padding_side="right",
            add_special_tokens=False,
        )
        device = prepared["prompt_ids"].device
        prepared["target_ids"] = encoded["input_ids"].to(device)
        prepared["target_mask"] = encoded["attention_mask"].to(device)
        weights = []
        for item in inputs:
            answer = str(item["ground_truth"])
            base_weights = (
                _edge_weights(answer, item["instance_coords"])
                if self.variant == "L4"
                else []
            )
            if not base_weights:
                weights.append(None)
            else:
                weights.append(base_weights)
        prepared["target_action_weights"] = weights
        return prepared

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        base_loss = super().compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )
        prompt_ids = inputs["prompt_ids"]
        prompt_mask = inputs["prompt_mask"]
        target_ids = inputs["target_ids"]
        target_mask = inputs["target_mask"]
        target_length = target_ids.size(1)
        target_input_ids = torch.cat((prompt_ids, target_ids), dim=1)
        attention_mask = torch.cat((prompt_mask, target_mask), dim=1)
        logits = model(
            input_ids=target_input_ids,
            attention_mask=attention_mask,
            logits_to_keep=target_length + 1,
        ).logits
        logits = logits[:, :-1, :][:, -target_length:, :]
        token_ce = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target_ids.reshape(-1),
            reduction="none",
        ).reshape_as(target_ids)
        weights = torch.ones_like(target_mask, dtype=token_ce.dtype)
        if self.variant == "L4":
            for row, edge_weights in enumerate(inputs["target_action_weights"]):
                if edge_weights is None:
                    continue
                action_index = 0
                for column in range(target_length):
                    token = target_ids[row, column].item()
                    piece = self.target_tokenizer.decode([token], skip_special_tokens=True).strip()
                    if piece.isdigit():
                        if action_index < len(edge_weights):
                            weights[row, column] = float(edge_weights[action_index])
                        action_index += 1
        aux = (token_ce * weights * target_mask).sum() / target_mask.sum().clamp_min(1)
        return base_loss + aux


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=("L3", "L4"), required=True)
    parser.add_argument("--max-examples", type=int, default=2000)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--per-device-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-prompt-length", type=int, default=8192)
    parser.add_argument("--max-completion-length", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    from rewards import feasibility_reward_func_cvrp, optimality_reward_func_cvrp

    examples = load_examples(args.repo / "data/rl/cvrp/train/train_rl.json", args.max_examples)
    prompt_template = """Below is an instruction describing a combinatorial optimization problem. It is paired with an input that provides the data of the instance.
Your task is to produce a feasible solution that optimizes (minimizes or maximizes) the given objective. You can reason about how to achieve that in the <reasoning></reasoning> section.

### Instruction:{instruction}

### Input:{input}

### Response:"""
    records = [
        {
            "prompt": prompt_template.format(instruction=item["instruction"], input=item["input"]),
            "ground_truth": item["output"],
            "instance_coords": item["instance"][0],
            "instance_demands": item["instance"][1],
            "instance_capacity": item["instance"][2],
        }
        for item in examples
    ]
    dataset = Dataset.from_list(records)
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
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
    model = copy.deepcopy(merged)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = GRPOConfig(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=1,
        max_steps=args.max_steps,
        learning_rate=1e-6,
        beta=0.05,
        num_generations=8,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        use_vllm=False,
        bf16=True,
        optim="adamw_torch",
        logging_steps=1,
        save_steps=50,
        save_total_limit=3,
        report_to=[],
        remove_unused_columns=False,
    )
    trainer = PilotTrainer(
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
        variant=args.variant,
        target_tokenizer=tokenizer,
    )
    trainer.ref_model = reference
    resume_from = None
    if args.resume:
        checkpoints = sorted(
            (
                path
                for path in args.output_dir.glob("checkpoint-*")
                if path.is_dir() and path.name.removeprefix("checkpoint-").isdigit()
            ),
            key=lambda path: int(path.name.removeprefix("checkpoint-")),
        )
        if checkpoints:
            resume_from = checkpoints[-1]
            print(f"Resuming from {resume_from}", flush=True)
    trainer.train(resume_from_checkpoint=str(resume_from) if resume_from is not None else None)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    (args.output_dir / "run.json").write_text(
        json.dumps(
            {
                "group": args.variant,
                "pilot": "pilot_fast",
                "problem": "cvrp",
                "sft_examples": len(examples),
                "max_steps": args.max_steps,
                "per_device_train_batch_size": args.per_device_batch_size,
                "gradient_accumulation_steps": args.gradient_accumulation_steps,
                "num_generations": 8,
                "learning_rate": 1e-6,
                "beta": 0.05,
                "loss_variant": args.variant,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
