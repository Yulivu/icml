#!/usr/bin/env python3
"""Answer-only SFT runner for T09 with resumable checkpoints and speed budgeting."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint

PROMPT = """Below is an instruction describing a combinatorial optimization problem. It is paired with an input that provides the data of the instance.
Your task is to produce a feasible solution that optimizes (minimizes or maximizes) the given objective.

### Instruction:{instruction}

### Input:{input}

### Response:"""


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


class AnswerOnlyCollator:
    """Pad pre-tokenized examples without overwriting the answer-only labels."""

    def __init__(self, tokenizer: AutoTokenizer) -> None:
        self.tokenizer = tokenizer

    def __call__(self, examples: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_length = max(len(item["input_ids"]) for item in examples)
        input_ids = []
        attention_mask = []
        labels = []
        for item in examples:
            padding = max_length - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [self.tokenizer.pad_token_id] * padding)
            attention_mask.append(item["attention_mask"] + [0] * padding)
            labels.append(item["labels"] + [-100] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class SpeedProbeCallback(TrainerCallback):
    """Stop once the configured probe window has finished and record its speed."""

    def __init__(self, steps: int, output: Path) -> None:
        self.steps = steps
        self.output = output
        self.started = 0.0
        self.start_step = 0
        self.elapsed_seconds: float | None = None

    def on_train_begin(self, args, state, control, **kwargs) -> None:
        self.started = time.monotonic()
        self.start_step = state.global_step

    def on_step_end(self, args, state, control, **kwargs) -> None:
        if state.global_step < self.steps:
            return
        self.elapsed_seconds = time.monotonic() - self.started
        exact_steps = max(1, state.global_step - self.start_step)
        write_json(
            self.output,
            {
                "completed_steps": state.global_step,
                "start_step": self.start_step,
                "elapsed_steps": exact_steps,
                "elapsed_seconds": self.elapsed_seconds,
                "seconds_per_optimizer_step": self.elapsed_seconds / exact_steps,
            },
        )
        control.should_training_stop = True


def load_examples(path: Path, limit: int | None) -> list[dict[str, object]]:
    payload = json.loads(path.read_text())
    if isinstance(payload, dict):
        payload = payload.get("data", payload.get("train", []))
    if not isinstance(payload, list):
        raise TypeError(f"expected a list of training examples in {path}")
    if limit is not None:
        payload = payload[:limit]
    return payload


def tokenize_examples(
    examples: list[dict[str, object]],
    tokenizer: AutoTokenizer,
    max_length: int,
) -> tuple[Dataset, dict[str, object]]:
    input_ids = []
    attention_masks = []
    labels = []
    truncated = 0
    skipped = 0
    token_lengths = []
    answer_lengths = []
    eos = tokenizer.eos_token or ""
    for index, item in enumerate(examples):
        prompt = PROMPT.format(instruction=item["instruction"], input=item["input"])
        text = prompt + str(item["output"]) + eos
        encoded = tokenizer(
            text,
            truncation=False,
            add_special_tokens=True,
            return_attention_mask=True,
            return_offsets_mapping=True,
        )
        ids = encoded["input_ids"]
        if len(ids) > max_length:
            truncated += 1
            skipped += 1
            continue
        prompt_end = len(prompt)
        answer_labels = [
            token_id if offset[0] >= prompt_end else -100
            for token_id, offset in zip(ids, encoded["offset_mapping"], strict=True)
        ]
        answer_length = sum(label != -100 for label in answer_labels)
        if answer_length == 0:
            raise ValueError(
                f"example {index} has no answer tokens after prompt masking; "
                f"prompt_chars={prompt_end}, tokens={len(ids)}"
            )
        input_ids.append(ids)
        attention_masks.append(encoded["attention_mask"])
        labels.append(answer_labels)
        token_lengths.append(len(ids))
        answer_lengths.append(answer_length)
    metadata = {
        "source_examples": len(examples),
        "prepared_examples": len(input_ids),
        "truncated_examples": truncated,
        "skipped_examples": skipped,
        "answer_tokens_min": min(answer_lengths) if answer_lengths else None,
        "answer_tokens_max": max(answer_lengths) if answer_lengths else None,
        "tokens_min": min(token_lengths) if token_lengths else None,
        "tokens_max": max(token_lengths) if token_lengths else None,
    }
    if truncated:
        raise ValueError(
            f"{truncated} examples exceed max_length={max_length}; rerun with a larger --max-length"
        )
    if not input_ids:
        raise ValueError("no training examples remain after answer-only preparation")
    dataset = Dataset.from_dict(
        {
            "input_ids": input_ids,
            "attention_mask": attention_masks,
            "labels": labels,
        }
    )
    return dataset, metadata


def build_trainer(
    model,
    tokenizer: AutoTokenizer,
    dataset: Dataset,
    args: argparse.Namespace,
    callbacks: list[TrainerCallback],
) -> Trainer:
    training = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=None,
        report_to=[],
        bf16=True,
        optim=args.optim,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=args.seed,
    )
    return Trainer(
        model=model,
        args=training,
        train_dataset=dataset,
        data_collator=AnswerOnlyCollator(tokenizer),
        callbacks=callbacks,
    )


def latest_checkpoint(output_dir: Path) -> str | None:
    if not output_dir.exists():
        return None
    return get_last_checkpoint(str(output_dir))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--problem", choices=("tsp", "cvrp", "pfsp"), required=True)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--max-length", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--bias", default="lora_only")
    parser.add_argument("--optim", default="adamw_8bit")
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--probe-steps", type=int, default=200)
    parser.add_argument("--auto-budget-hours", type=float, default=8.0)
    parser.add_argument("--min-examples", type=int, default=20000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    examples = load_examples(args.train_file, args.max_examples)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    previous_run_path = args.output_dir / "run.json"
    previous_run = (
        json.loads(previous_run_path.read_text()) if previous_run_path.exists() else {}
    )
    dataset, preparation = tokenize_examples(examples, tokenizer, args.max_length)
    write_json(args.output_dir / "data_preparation.json", preparation)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias=args.bias,
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    )
    model.print_trainable_parameters()

    effective_batch = args.batch_size * args.grad_accum
    resume_checkpoint = latest_checkpoint(args.output_dir) if args.resume else None
    previous_shrink = previous_run.get("budget_shrink") if resume_checkpoint else None
    if isinstance(previous_shrink, dict):
        selected_examples = int(previous_shrink["selected_examples"])
        dataset = dataset.select(range(min(len(dataset), selected_examples)))
    total_steps = math.ceil(len(dataset) / effective_batch)
    run_metadata: dict[str, object] = {
        "problem": args.problem,
        "train_file": str(args.train_file),
        "examples_loaded": len(examples),
        "examples_available_after_tokenization": len(dataset),
        "data_preparation": preparation,
        "max_length": args.max_length,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "effective_batch_size": effective_batch,
        "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "weight_decay": args.weight_decay,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "bias": args.bias,
        "optimizer": args.optim,
        "seed": args.seed,
        "engine": "transformers-peft",
        "loss_scope": "answer_only",
        "response_template": "### Response:",
        "save_steps": args.save_steps,
        "save_total_limit": None,
        "resume_checkpoint_initial": resume_checkpoint,
    }
    write_json(args.output_dir / "run.json", run_metadata)

    trainer = build_trainer(model, tokenizer, dataset, args, [])
    previous_probe = previous_run.get("speed_probe") if resume_checkpoint else None
    if (
        previous_probe is None
        and args.probe_steps > 0
        and total_steps > args.probe_steps
    ):
        probe = SpeedProbeCallback(args.probe_steps, args.output_dir / "speed_probe.json")
        trainer = build_trainer(model, tokenizer, dataset, args, [probe])
        trainer.train(resume_from_checkpoint=resume_checkpoint)
        if probe.elapsed_seconds is None:
            raise RuntimeError(f"speed probe did not reach step {args.probe_steps}")
        probe_steps = args.probe_steps - probe.start_step
        seconds_per_step = probe.elapsed_seconds / max(1, probe_steps)
        projected_hours = seconds_per_step * total_steps / 3600.0
        run_metadata["speed_probe"] = {
            "completed_steps": args.probe_steps,
            "start_step": probe.start_step,
            "measured_steps": max(1, probe_steps),
            "elapsed_seconds": probe.elapsed_seconds,
            "seconds_per_optimizer_step": seconds_per_step,
            "projected_full_epoch_hours": projected_hours,
        }
        if projected_hours > args.auto_budget_hours:
            allowed_steps = max(
                1,
                math.floor(args.auto_budget_hours * 3600.0 / seconds_per_step),
            )
            capped_examples = max(args.min_examples, allowed_steps * effective_batch)
            capped_examples = min(len(dataset), capped_examples)
            capped_examples = max(
                min(len(dataset), args.min_examples),
                (capped_examples // effective_batch) * effective_batch,
            )
            trainer.train_dataset = dataset.select(range(capped_examples))
            total_steps = math.ceil(capped_examples / effective_batch)
            run_metadata["budget_shrink"] = {
                "reason": f"projected {projected_hours:.3f} h exceeds {args.auto_budget_hours:.3f} h",
                "minimum_examples": args.min_examples,
                "selected_examples": capped_examples,
                "selected_optimizer_steps": total_steps,
            }
        else:
            run_metadata["budget_shrink"] = None
        resume_checkpoint = latest_checkpoint(args.output_dir)
        if resume_checkpoint is None:
            raise FileNotFoundError(
                f"speed probe reached {args.probe_steps} steps but no checkpoint was written"
            )
    elif isinstance(previous_probe, dict):
        run_metadata["speed_probe"] = previous_probe
        run_metadata["budget_shrink"] = previous_shrink

    run_metadata["examples_used"] = (
        run_metadata["budget_shrink"]["selected_examples"]
        if isinstance(run_metadata.get("budget_shrink"), dict)
        else len(dataset)
    )
    run_metadata["optimizer_steps"] = total_steps
    run_metadata["resume_checkpoint_final"] = resume_checkpoint
    write_json(args.output_dir / "run.json", run_metadata)

    final_trainer = build_trainer(model, tokenizer, trainer.train_dataset, args, [])
    result = final_trainer.train(resume_from_checkpoint=resume_checkpoint)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    run_metadata["train_result"] = {
        key: value
        for key, value in result.metrics.items()
        if isinstance(value, (int, float, str, bool)) or value is None
    }
    write_json(args.output_dir / "run.json", run_metadata)


if __name__ == "__main__":
    main()
