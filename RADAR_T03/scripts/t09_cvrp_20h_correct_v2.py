#!/usr/bin/env python3
"""CVRP GRPO trainer with corrected T09 L3 and L4 auxiliary losses."""

from __future__ import annotations

import argparse
import ast
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from radar_t03.t06_ls import RADARLocalSearch
from radar_t03.t09_vector import (
    _vrp_state_from_actions,
    prepare_teacher,
    teacher_costs,
    vrp_next_actions,
    vrp_step_deltas,
)


def load_examples(path: Path, limit: int) -> list[dict]:
    payload = json.loads(path.read_text())
    return payload[:limit]


def parse_routes(text: str) -> list[list[int]] | None:
    matches = re.findall(r"Routes:\s*(\[\[.*?\]\])", text, re.DOTALL)
    if not matches:
        return None
    try:
        routes = ast.literal_eval(matches[-1])
    except (SyntaxError, ValueError):
        return None
    if not isinstance(routes, list) or not routes:
        return None
    return routes


def routes_to_action(routes: list[list[int]]) -> np.ndarray:
    values = []
    for route in routes:
        values.extend(int(node) for node in route)
    return np.asarray(values, dtype=np.int64)


def action_to_routes(action: np.ndarray) -> list[list[int]]:
    values = np.asarray(action, dtype=np.int64)
    routes = []
    for segment in np.split(values, np.flatnonzero(values == 0)):
        route = [int(node) for node in segment if int(node) != 0]
        if route:
            routes.append([0, *route, 0])
    return routes


def cvrp_cost(routes: list[list[int]], instance: list) -> float | None:
    coords = np.asarray(instance[0], dtype=np.float64)
    demands = np.asarray(instance[1], dtype=np.float64)
    capacity = float(instance[2])
    required = set(range(1, len(coords)))
    visited: set[int] = set()
    total = 0.0
    for route in routes:
        if not route or route[0] != 0 or route[-1] != 0:
            return None
        if any(not isinstance(node, int) or node < 0 or node >= len(coords) for node in route):
            return None
        customers = route[1:-1]
        if any(node == 0 for node in customers):
            return None
        if len(set(customers)) != len(customers) or visited.intersection(customers):
            return None
        if sum(demands[node] for node in customers) > capacity + 1e-9:
            return None
        visited.update(customers)
        for left, right in zip(route, route[1:], strict=False):
            total += float(np.linalg.norm(coords[left] - coords[right]))
    return total if visited == required else None


def serialize_routes(routes: list[list[int]], cost: float) -> str:
    return f"Routes: {routes}, Objective: {cost:.2f}"


def build_td(example: dict[str, Any]) -> dict[str, torch.Tensor]:
    coords = torch.as_tensor(example["instance_coords"], dtype=torch.float32)
    demands = torch.as_tensor(example["instance_demands"], dtype=torch.float32)
    distance = torch.linalg.vector_norm(coords[:, None] - coords[None, :], dim=-1)
    return {
        "depot": coords[0],
        "locs": coords[1:],
        "demand": demands[1:],
        "capacity": torch.as_tensor(float(example["instance_capacity"])),
        "distance_matrix": distance,
    }


def improve_routes(
    routes: list[list[int]],
    example: dict[str, Any],
) -> tuple[list[list[int]], float]:
    original_cost = cvrp_cost(routes, example["instance"])
    if original_cost is None:
        raise ValueError("cannot improve an infeasible route")
    try:
        search = RADARLocalSearch("rcvrp", build_td(example), seed=0)
        result = search.improve(routes_to_action(routes))
    except Exception:
        return routes, original_cost
    if not result.accepted or not np.isfinite(result.radar_cost):
        return routes, original_cost
    improved = action_to_routes(result.action)
    improved_cost = cvrp_cost(improved, example["instance"])
    if improved_cost is None or improved_cost > original_cost + 1e-9:
        return routes, original_cost
    return improved, float(improved_cost)


def numeric_token_table(tokenizer: AutoTokenizer, num_nodes: int) -> torch.Tensor:
    values = []
    for node in range(num_nodes):
        ids = tokenizer(str(node), add_special_tokens=False).input_ids
        if len(ids) != 1:
            raise ValueError(f"node {node} is not one token: {ids}")
        values.append(int(ids[0]))
    return torch.tensor(values, dtype=torch.long)


def action_token_positions(
    token_ids: torch.Tensor,
    *,
    expected_action: np.ndarray,
    node_token_ids: torch.Tensor,
) -> tuple[list[int], np.ndarray] | None:
    id_to_node = {int(token): node for node, token in enumerate(node_token_ids.tolist())}
    values = token_ids.tolist()
    numeric_positions = [index for index, token in enumerate(values) if token in id_to_node]
    expected = [int(node) for node in expected_action]
    if len(numeric_positions) < len(expected):
        return None
    # The final generated answer is the last maximal numeric run containing the
    # full parsed route. The objective digits come after this run.
    max_start = len(numeric_positions) - len(expected)
    for start in range(max_start, -1, -1):
        positions = numeric_positions[start : start + len(expected)]
        actual = [id_to_node[values[index]] for index in positions]
        if actual == expected:
            return positions, np.asarray(actual, dtype=np.int64)
    return None


class CorrectedPilotTrainer(GRPOTrainer):
    def __init__(
        self,
        *args,
        variant: str,
        aux_tokenizer: AutoTokenizer,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.variant = variant
        self.aux_tokenizer = aux_tokenizer
        self._node_token_ids_by_size: dict[int, torch.Tensor] = {}

    def _node_tokens(self, num_nodes: int) -> torch.Tensor:
        if num_nodes not in self._node_token_ids_by_size:
            self._node_token_ids_by_size[num_nodes] = numeric_token_table(
                self.aux_tokenizer,
                num_nodes,
            )
        return self._node_token_ids_by_size[num_nodes]

    def _prepare_inputs(self, inputs):
        # Arrow cannot represent the mixed list/list/scalar owner instance.
        # Reconstruct it from the homogeneous columns before reward/auxiliary work.
        for example in inputs:
            example["instance"] = [
                example["instance_coords"],
                example["instance_demands"],
                example["instance_capacity"],
            ]
        prepared = super()._prepare_inputs(inputs)
        completion_ids = prepared["completion_ids"]
        completion_mask = prepared["completion_mask"]
        completions = [
            self.aux_tokenizer.decode(ids[mask.bool()], skip_special_tokens=True)
            for ids, mask in zip(completion_ids, completion_mask, strict=True)
        ]

        parsed: list[dict[str, Any] | None] = []
        for completion, example in zip(completions, inputs, strict=True):
            routes = parse_routes(completion)
            cost = cvrp_cost(routes, example["instance"]) if routes is not None else None
            parsed.append(
                {
                    "routes": routes,
                    "cost": cost,
                    "feasible": cost is not None and np.isfinite(cost),
                }
            )

        improved_by_group: list[dict[str, Any] | None] = []
        improvement_count = 0
        for start in range(0, len(parsed), self.num_generations):
            group = parsed[start : start + self.num_generations]
            candidates = []
            for offset, candidate in enumerate(group):
                if not candidate["feasible"]:
                    continue
                improved_routes, improved_cost = improve_routes(
                    candidate["routes"],
                    inputs[start + offset],
                )
                candidates.append(
                    {
                        "routes": improved_routes,
                        "cost": improved_cost,
                        "text": serialize_routes(improved_routes, improved_cost),
                    }
                )
            if candidates:
                best = min(candidates, key=lambda item: item["cost"])
                improved_by_group.append(best)
                improvement_count += 1
            else:
                improved_by_group.append(None)

        if self.variant == "L3":
            target_texts = []
            group_included = []
            for index in range(len(parsed)):
                group_index = index // self.num_generations
                target = improved_by_group[group_index]
                group_included.append(
                    target is not None
                    and index % self.num_generations == 0
                )
                target_texts.append(
                    (target["text"] + self.aux_tokenizer.eos_token)
                    if target is not None
                    else self.aux_tokenizer.eos_token
                )
            old_side = self.aux_tokenizer.padding_side
            self.aux_tokenizer.padding_side = "right"
            encoded = self.aux_tokenizer(
                target_texts,
                padding=True,
                return_tensors="pt",
                add_special_tokens=False,
            )
            self.aux_tokenizer.padding_side = old_side
            device = completion_ids.device
            prepared["aux_target_ids"] = encoded["input_ids"].to(device)
            included = torch.tensor(group_included, dtype=torch.bool, device=device)
            prepared["aux_target_mask"] = (
                encoded["attention_mask"].to(device).bool()
                & included.unsqueeze(1)
            )

        if self.variant == "L4":
            num_nodes = len(inputs[0]["instance_coords"])
            node_token_ids = self._node_tokens(num_nodes).to(completion_ids.device)
            position_rows = []
            action_rows = []
            feasible_rows = []
            teacher_rows = []
            for index, candidate in enumerate(parsed):
                group_index = index // self.num_generations
                teacher = improved_by_group[group_index]
                feasible = bool(candidate["feasible"] and teacher is not None)
                feasible_rows.append(feasible)
                if feasible:
                    expected_action = routes_to_action(candidate["routes"])
                    token_meta = action_token_positions(
                        completion_ids[index],
                        expected_action=expected_action,
                        node_token_ids=node_token_ids,
                    )
                else:
                    token_meta = None
                if token_meta is None:
                    feasible = False
                    feasible_rows[-1] = False
                    positions, actions = [], []
                else:
                    positions, actions = token_meta
                position_rows.append(positions)
                action_rows.append(actions)
                teacher_rows.append(
                    routes_to_action(teacher["routes"]) if teacher is not None else np.empty(0)
                )
            prepared["aux_action_positions"] = position_rows
            prepared["aux_action_values"] = action_rows
            prepared["aux_feasible_rows"] = torch.tensor(
                feasible_rows,
                dtype=torch.bool,
                device=completion_ids.device,
            )
            prepared["aux_teacher_actions"] = teacher_rows
            prepared["aux_instances"] = [
                {
                    "instance": item["instance"],
                    "instance_coords": item["instance_coords"],
                    "instance_demands": item["instance_demands"],
                    "instance_capacity": item["instance_capacity"],
                }
                for item in inputs
            ]

        self._metrics["aux/student_feasible_rate"].append(
            float(np.mean([item["feasible"] for item in parsed]))
        )
        self._metrics["aux/improved_groups"].append(
            improvement_count / max(1, len(improved_by_group))
        )
        return prepared

    def _base_grpo_loss(self, model, inputs):
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids = inputs["completion_ids"]
        completion_mask = inputs["completion_mask"]
        input_ids = torch.cat((prompt_ids, completion_ids), dim=1)
        attention_mask = torch.cat((prompt_mask, completion_mask), dim=1)
        completion_length = completion_ids.size(1)
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_to_keep=completion_length + 1,
        ).logits[:, :-1]
        log_probs = F.log_softmax(logits, dim=-1)
        per_token_logps = log_probs.gather(
            -1,
            completion_ids.unsqueeze(-1),
        ).squeeze(-1)
        ref_per_token_logps = inputs["ref_per_token_logps"]
        per_token_kl = (
            torch.exp(ref_per_token_logps - per_token_logps)
            - (ref_per_token_logps - per_token_logps)
            - 1
        )
        advantages = inputs["advantages"].unsqueeze(1)
        per_token_loss = torch.exp(per_token_logps - per_token_logps.detach()) * advantages
        per_token_loss = -(per_token_loss - self.beta * per_token_kl)
        loss = (
            (per_token_loss * completion_mask).sum(dim=1)
            / completion_mask.sum(dim=1).clamp_min(1)
        ).mean()
        return loss, log_probs, logits

    def _l3_loss(self, model, inputs) -> torch.Tensor:
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        target_ids = inputs["aux_target_ids"]
        target_mask = inputs["aux_target_mask"]
        target_length = target_ids.size(1)
        input_ids = torch.cat((prompt_ids, target_ids), dim=1)
        attention_mask = torch.cat(
            (
                prompt_mask,
                target_mask.to(dtype=prompt_mask.dtype),
            ),
            dim=1,
        )
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_to_keep=target_length + 1,
        ).logits[:, :-1]
        token_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target_ids.reshape(-1),
            reduction="none",
        ).reshape_as(target_ids)
        mask = target_mask.bool()
        if not mask.any():
            return torch.zeros((), device=logits.device)
        return token_loss[mask].mean()

    def _l4_loss(
        self,
        log_probs: torch.Tensor,
        logits: torch.Tensor,
        inputs,
    ) -> torch.Tensor:
        completion_ids = inputs["completion_ids"]
        completion_length = completion_ids.size(1)
        device = completion_ids.device
        num_nodes = len(inputs["aux_instances"][0]["instance_coords"])
        node_token_ids = self._node_tokens(num_nodes).to(device)

        action_ids = torch.full_like(completion_ids, -1)
        action_mask = torch.zeros_like(completion_ids, dtype=torch.bool)
        for row, (positions, values) in enumerate(
            zip(inputs["aux_action_positions"], inputs["aux_action_values"], strict=True)
        ):
            if positions:
                position_tensor = torch.tensor(positions, dtype=torch.long, device=device)
                value_tensor = torch.tensor(values, dtype=torch.long, device=device)
                action_ids[row, position_tensor] = value_tensor
                action_mask[row, position_tensor] = True
        action_mask &= inputs["aux_feasible_rows"].unsqueeze(1)

        max_teacher = max(
            (len(action) for action in inputs["aux_teacher_actions"]),
            default=0,
        )
        if max_teacher == 0:
            return torch.zeros((), device=device)
        teacher = torch.full(
            (len(inputs["aux_teacher_actions"]), max_teacher),
            -1,
            dtype=torch.long,
            device=device,
        )
        for row, action in enumerate(inputs["aux_teacher_actions"]):
            if len(action):
                teacher[row, : len(action)] = torch.tensor(action, dtype=torch.long, device=device)
            else:
                teacher[row, 0] = 0

        coords = torch.tensor(
            np.asarray([item["instance_coords"] for item in inputs["aux_instances"]]),
            dtype=torch.float32,
            device=device,
        )
        demands = torch.tensor(
            np.asarray([item["instance_demands"] for item in inputs["aux_instances"]]),
            dtype=torch.float32,
            device=device,
        )
        capacities = torch.tensor(
            [float(item["instance_capacity"]) for item in inputs["aux_instances"]],
            dtype=torch.float32,
            device=device,
        )
        distance = torch.linalg.vector_norm(coords[:, :, None] - coords[:, None, :], dim=-1)
        zeros = torch.zeros(
            (len(inputs["aux_instances"]), num_nodes, num_nodes),
            dtype=torch.float32,
            device=device,
        )
        instances = {
            "distance": distance,
            "demand": demands,
            "capacity": capacities,
            "duration": zeros,
            "windows": torch.stack(
                (
                    torch.zeros(
                        (len(inputs["aux_instances"]), num_nodes),
                        dtype=torch.float32,
                        device=device,
                    ),
                    torch.full(
                        (len(inputs["aux_instances"]), num_nodes),
                        1e30,
                        dtype=torch.float32,
                        device=device,
                    ),
                ),
                dim=-1,
            ),
            "service": torch.zeros_like(capacities[:, None].expand(-1, num_nodes)),
            "num_nodes": torch.tensor(num_nodes, dtype=torch.long, device=device),
        }
        teacher, teacher_lengths = prepare_teacher(
            teacher,
            problem="rcvrp",
            num_nodes=num_nodes,
            device=device,
        )
        teacher_next = vrp_next_actions(
            instances=instances,
            teacher=teacher,
            teacher_lengths=teacher_lengths,
            actions=action_ids,
        )

        before, _ = _vrp_state_from_actions(actions=action_ids, instances=instances)
        feasible = (~before.visited) & (
            before.load.unsqueeze(-1) + demands.unsqueeze(1)
            <= capacities[:, None, None] + 1e-6
        )
        feasible[..., 0] = before.current != 0
        action_mask &= feasible.gather(2, action_ids.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        teacher_feasible = feasible.gather(2, teacher_next.unsqueeze(-1)).squeeze(-1)
        if (action_mask & ~teacher_feasible).any():
            raise ValueError("follower selected an infeasible action")

        node_scores = logits.gather(
            -1,
            node_token_ids.view(1, 1, -1).expand(
                logits.size(0),
                logits.size(1),
                -1,
            ),
        )
        count = min(16, node_scores.size(-1))
        topk = torch.topk(node_scores.detach().masked_fill(~feasible, -float("inf")), k=count, dim=-1).indices
        topk = topk.masked_fill(~feasible.gather(2, topk), -1)
        candidates = torch.empty(
            (*topk.shape[:-1], count + 1),
            dtype=torch.long,
            device=device,
        )
        candidates[..., :count] = topk
        candidates[..., count] = teacher_next.masked_fill(~teacher_feasible, -1)
        deltas = vrp_step_deltas(
            instances=instances,
            teacher=teacher,
            teacher_lengths=teacher_lengths,
            actions=action_ids,
            candidates=candidates,
            problem="rcvrp",
        )
        valid_candidates = candidates >= 0
        if (~torch.isfinite(deltas) & valid_candidates & action_mask.unsqueeze(-1)).any():
            raise FloatingPointError("non-finite feasible candidate delta")
        deltas = deltas.masked_fill(~valid_candidates, float("inf"))
        horizon = teacher.size(1)
        teacher_order = torch.full((teacher.size(0), num_nodes), horizon + 1, dtype=torch.long, device=device)
        positions = torch.arange(horizon, device=device).expand_as(teacher)
        teacher_order.scatter_reduce_(
            1, teacher.clamp_min(0),
            torch.where(teacher > 0, positions, torch.full_like(positions, horizon + 1)),
            reduce="amin", include_self=True,
        )
        best_delta = torch.full(
            teacher_next.shape,
            float("inf"),
            dtype=deltas.dtype,
            device=device,
        )
        best_index = torch.zeros_like(teacher_next)
        best_priority = torch.full_like(teacher_next, horizon + 2)
        for index in range(candidates.size(-1)):
            value = deltas[..., index]
            candidate = candidates[..., index]
            priority = teacher_order.gather(1, candidate.clamp_min(0))
            priority = torch.where(candidate == teacher_next, -1, priority)
            is_better = value < best_delta
            update = is_better | ((value == best_delta) & (priority < best_priority))
            best_delta = torch.where(update, value, best_delta)
            best_index = torch.where(update, torch.full_like(best_index, index), best_index)
            best_priority = torch.where(update, priority, best_priority)
        target = candidates.gather(-1, best_index.unsqueeze(-1)).squeeze(-1)
        best_delta = torch.where(action_mask, best_delta, torch.zeros_like(best_delta))
        student_delta = vrp_step_deltas(
            instances=instances,
            teacher=teacher,
            teacher_lengths=teacher_lengths,
            actions=action_ids,
            candidates=action_ids.clamp_min(0).unsqueeze(-1),
            problem="rcvrp",
        ).squeeze(-1)
        teacher_cost = teacher_costs(
            instances=instances,
            teacher=teacher,
            teacher_lengths=teacher_lengths,
            problem="rcvrp",
        )
        customer_count = (
            (teacher > 0)
            & (
                torch.arange(teacher.size(1), device=device).unsqueeze(0)
                < teacher_lengths.unsqueeze(1)
            )
        ).sum(dim=1)
        lbar = teacher_cost / customer_count.clamp_min(1).to(teacher_cost.dtype)
        weight = ((student_delta - best_delta) / lbar.clamp_min(1e-12).unsqueeze(1)).clamp_min(0.0)
        target_token = node_token_ids[target.clamp(0, num_nodes - 1)]
        target_logp = log_probs.gather(-1, target_token.unsqueeze(-1)).squeeze(-1)
        terms = -target_logp * weight
        mask = action_mask & torch.isfinite(terms) & (weight > 0)
        if not mask.any():
            self._metrics["aux/w_positive_rate"].append(0.0)
            return torch.zeros((), device=device)
        self._metrics["aux/w_positive_rate"].append(
            float(mask.sum().item()) / max(1, int(action_mask.sum().item()))
        )
        self._metrics["aux/lbar"].append(float(lbar.mean().item()))
        return terms[mask].mean()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("GRPO does not support returning outputs")
        base_loss, log_probs, logits = self._base_grpo_loss(model, inputs)
        if self.variant == "L3":
            aux_loss = self._l3_loss(model, inputs)
        else:
            aux_loss = self._l4_loss(log_probs, logits, inputs)
        self._metrics["aux/grpo_loss"].append(float(base_loss.detach().item()))
        self._metrics["aux/loss"].append(float(aux_loss.detach().item()))
        return base_loss + aux_loss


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
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--max-prompt-length", type=int, default=8192)
    parser.add_argument("--max-completion-length", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=0.6)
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
        learning_rate=args.learning_rate,
        beta=args.beta,
        temperature=args.temperature,
        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        use_vllm=False,
        bf16=True,
        optim="adamw_torch",
        logging_steps=1,
        save_steps=50,
        save_total_limit=None,
        report_to=[],
        remove_unused_columns=False,
    )
    trainer = CorrectedPilotTrainer(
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
        variant=args.variant,
        aux_tokenizer=tokenizer,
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
    resume_from = checkpoints[-1] if args.resume and checkpoints else None
    trainer.train(resume_from_checkpoint=str(resume_from) if resume_from is not None else None)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    metadata = {
        "group": args.variant,
        "problem": "cvrp",
        "implementation": "t09_grpo_cvrp_correct",
        "generation_backend": "transformers.generate",
        "max_examples": args.max_examples,
        "max_steps": args.max_steps,
        "per_device_train_batch_size": args.per_device_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "num_generations": args.num_generations,
        "learning_rate": args.learning_rate,
        "beta": args.beta,
        "temperature": args.temperature,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "save_steps": 50,
        "save_total_limit": None,
        "loss_scope": "improved_route_for_L3; sampled_logits_follower_A_for_L4",
    }
    (args.output_dir / "run.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
