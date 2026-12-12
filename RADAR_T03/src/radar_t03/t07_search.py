"""T07 enhanced E-LS mechanisms."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from rl4co.utils.decoding import decode_logprobs, process_logits
from rl4co.utils.ops import batchify, unbatchify

from .eas_bridge import RadarEASRunner
from .search import release_round
from .t06_search import ParallelLocalSearch, radar_action_cost


def _teacher_tensor(
    *,
    pools: list[list[np.ndarray]],
    batch_size: int,
    length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    teachers = np.zeros((batch_size, 8, length), dtype=np.int64)
    teacher_mask = np.zeros((batch_size, 8), dtype=np.bool_)
    for instance, pool in enumerate(pools):
        for rank, action in enumerate(pool[:8]):
            if len(action) == 0:
                continue
            teachers[instance, rank, : min(length, len(action))] = action[:length]
            teacher_mask[instance, rank] = True
    return (
        torch.as_tensor(teachers, dtype=torch.long, device=device),
        torch.as_tensor(teacher_mask, dtype=torch.bool, device=device),
    )


def _forward_eas_multi(
    *,
    decoder: Any,
    td: Any,
    cached_embeds: Any,
    teachers: torch.Tensor,
    num_starts: int,
    env: Any,
    force_teachers: bool,
    teacher_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, Any, torch.Tensor]:
    teacher_count = teachers.shape[1]
    total_starts = num_starts + teacher_count
    batch_factor = int(td.batch_size[0]) // teachers.shape[0]
    expanded_teachers = teachers.repeat(batch_factor, 1, 1)
    if teacher_mask is None:
        active_teachers = torch.ones(
            expanded_teachers.shape[:2],
            dtype=torch.bool,
            device=expanded_teachers.device,
        )
    else:
        active_teachers = teacher_mask.to(expanded_teachers.device).repeat(batch_factor, 1).bool()
    if not force_teachers:
        active_teachers.zero_()

    def teacher_step(step: int) -> torch.Tensor:
        if step < expanded_teachers.shape[2]:
            return expanded_teachers[:, :, step]
        return torch.zeros(
            expanded_teachers.shape[:2],
            dtype=torch.long,
            device=expanded_teachers.device,
        )
    decode_step = 0
    logprobs = []
    actions = []
    action = env.select_start_nodes(td, total_starts) % num_starts
    action = unbatchify(action, total_starts)
    if active_teachers.any():
        sampled_teacher = action[:, -teacher_count:]
        action[:, -teacher_count:] = torch.where(
            active_teachers,
            teacher_step(decode_step),
            sampled_teacher,
        )
    action = action.permute(1, 0).reshape(-1)
    td = batchify(td, total_starts)
    td.set("action", action)
    td = env.step(td)["next"]
    logprobs.append(torch.zeros_like(td["action_mask"]))
    actions.append(action)

    while not td["done"].all():
        decode_step += 1
        logits, mask = decoder.forward(td, cached_embeds, total_starts)
        logp = process_logits(
            logits,
            mask,
            temperature=decoder.temperature,
            tanh_clipping=decoder.tanh_clipping,
            mask_logits=decoder.mask_logits,
        )
        action = decode_logprobs(logp, mask, decode_type="sampling")
        action = unbatchify(action, total_starts)
        if active_teachers.any():
            sampled_teacher = action[:, -teacher_count:]
            action[:, -teacher_count:] = torch.where(
                active_teachers,
                teacher_step(decode_step),
                sampled_teacher,
            )
        action = action.permute(1, 0).reshape(-1)
        td.set("action", action)
        td = env.step(td)["next"]
        logprobs.append(logp)
        actions.append(action)
        max_steps = max(8, int(td["action_mask"].shape[-1]) * 2 + 4)
        if decode_step > max_steps:
            raise RuntimeError("multi-teacher decode did not terminate")

    logprobs_t = torch.stack(logprobs, 1)
    actions_t = torch.stack(actions, 1)
    rewards = env.get_reward(td, actions_t)
    return logprobs_t, actions_t, td, rewards


def _shaped_likelihood(
    logprobs: torch.Tensor,
    actions: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    batch_size: int,
    n_aug: int,
    group_size: int,
) -> torch.Tensor:
    if mask is None:
        logp = logprobs.gather(-1, actions.unsqueeze(-1)).squeeze(-1).sum(1)
    else:
        logp = logprobs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        logp = logp.masked_fill(~mask, 0.0).sum(1)
    return unbatchify(logp, (batch_size, n_aug, group_size)).reshape(
        batch_size,
        n_aug,
        group_size,
    )


def _update_best(
    *,
    state: dict[str, Any],
    candidate_actions: np.ndarray,
    candidate_costs: np.ndarray,
    update_teacher: bool,
) -> np.ndarray:
    replace = candidate_costs < state["best_costs"]
    if replace.any():
        actions = torch.as_tensor(
            candidate_actions[replace],
            dtype=torch.long,
            device=state["best_solutions"].device,
        )
        actions[actions < 0] = 0
        state["best_solutions"][replace, : actions.shape[1]] = actions
        state["best_costs"] = np.where(replace, candidate_costs, state["best_costs"])
    if update_teacher:
        state["teacher_solutions"].copy_(state["best_solutions"])
    return state["best_costs"]


def _add_to_pool(
    *,
    pool: list[np.ndarray],
    action: np.ndarray,
    problem: str,
    td: Any,
) -> None:
    action = np.asarray(action, dtype=np.int64)
    if action.size == 0:
        return
    first_padding = np.flatnonzero(action < 0)
    if first_padding.size:
        action = action[: first_padding[0]]
    if action.size == 0 or any(np.array_equal(action, old) for old in pool):
        return
    pool.append(action)
    pool.sort(key=lambda item: radar_action_cost(problem, td, item))
    del pool[8:]


def run_els_pool_batch(
    *,
    problem: str,
    runtime: Any,
    batch: Any,
    rounds: int,
    ls: ParallelLocalSearch,
    base_lambda: float,
    base_k: int,
    ils_iterations: int = 0,
) -> dict[str, Any]:
    runner = RadarEASRunner(kind="E1", runtime=runtime, template_batch=batch)
    state = runner.prepare_batch(batch)["state"]
    state["best_costs"] = np.full(int(batch.batch_size[0]), np.inf, dtype=np.float32)
    pools: list[list[np.ndarray]] = [[] for _ in range(int(batch.batch_size[0]))]
    trajectory = []
    try:
        for iteration in range(rounds):
            teachers, teacher_mask = _teacher_tensor(
                pools=pools,
                batch_size=int(batch.batch_size[0]),
                length=state["best_solutions"].shape[1],
                device=state["best_solutions"].device,
            )
            logprobs, actions, td_out, reward = _forward_eas_multi(
                decoder=state["decoder"],
                td=state["td_init"].clone(),
                cached_embeds=state["cached_embeds"],
                teachers=teachers,
                num_starts=runtime.n_start,
                env=runtime.env,
                force_teachers=True,
                teacher_mask=teacher_mask,
            )
            if isinstance(reward, tuple):
                reward = reward[0]
            group_size = runtime.n_start + 8
            log_likelihood = _shaped_likelihood(
                logprobs,
                actions,
                td_out.get("mask", None),
                batch_size=int(batch.batch_size[0]),
                n_aug=runtime.n_augment,
                group_size=group_size,
            )
            rewards = unbatchify(
                reward,
                (int(batch.batch_size[0]), runtime.n_augment, group_size),
            ).reshape(int(batch.batch_size[0]), runtime.n_augment, group_size)
            action_shape = unbatchify(
                actions,
                (int(batch.batch_size[0]), runtime.n_augment, group_size),
            ).reshape(int(batch.batch_size[0]), runtime.n_augment, group_size, -1)
            sample_rewards = rewards[:, :, : runtime.n_start].reshape(
                int(batch.batch_size[0]),
                -1,
            )
            sample_actions = action_shape[:, :, : runtime.n_start].reshape(
                int(batch.batch_size[0]),
                -1,
                action_shape.shape[-1],
            )
            top_indices = torch.topk(
                sample_rewards,
                k=min(base_k, sample_rewards.shape[1]),
                dim=-1,
            ).indices
            sampled_actions = torch.gather(
                sample_actions,
                1,
                top_indices[:, :, None].expand(-1, -1, sample_actions.shape[-1]),
            )
            candidate_costs = []
            candidate_actions = []
            for rank in range(sampled_actions.shape[1]):
                result = ls.improve(sampled_actions[:, rank].cpu().numpy())
                candidate_costs.append(result.costs)
                candidate_actions.append(result.actions)
            costs_array = np.stack(candidate_costs, axis=1)
            best_rank = costs_array.argmin(1)
            chosen_costs = costs_array[np.arange(int(batch.batch_size[0])), best_rank]
            chosen = [candidate_actions[rank][index] for index, rank in enumerate(best_rank)]
            width = max(len(action) for action in chosen)
            chosen_array = np.full((len(chosen), width), -1, dtype=np.int64)
            for index, action in enumerate(chosen):
                chosen_array[index, : len(action)] = action
            _update_best(
                state=state,
                candidate_actions=chosen_array,
                candidate_costs=chosen_costs,
                update_teacher=False,
            )
            for index, (action, _cost) in enumerate(zip(chosen, chosen_costs, strict=True)):
                _add_to_pool(
                    pool=pools[index],
                    action=action,
                    problem=problem,
                    td=runtime.td[index],
                )

            group_reward = rewards[:, :, : runtime.n_start]
            baseline = group_reward.mean(-1, keepdim=True)
            sample_logp = log_likelihood[:, :, : runtime.n_start]
            loss_rl = -((group_reward - baseline) * sample_logp).mean()
            teacher_logp = log_likelihood[:, :, -8:]
            il_mask = teacher_mask[:, None, :].expand_as(teacher_logp)
            il_count = il_mask.sum().clamp_min(1)
            loss_il = -(teacher_logp * il_mask).sum() / il_count
            loss = loss_rl + base_lambda * loss_il
            state["optimizer"].zero_grad(set_to_none=True)
            loss.backward()
            state["optimizer"].step()
            trajectory.append(state["best_costs"].copy())
            friend = state["best_solutions"].detach().cpu().numpy()
            final = ls.improve(friend)
            _update_best(
                state=state,
                candidate_actions=final.actions,
                candidate_costs=final.costs,
                update_teacher=False,
            )
            for index, action in enumerate(final.actions):
                _add_to_pool(
                    pool=pools[index],
                    action=action,
                    problem=problem,
                    td=runtime.td[index],
                )
            if ils_iterations:
                ils_result = ls.ils(
                    state["best_solutions"].cpu().numpy(),
                    iterations=ils_iterations,
                    seed=iteration,
                )
                _update_best(
                    state=state,
                    candidate_actions=ils_result.actions,
                    candidate_costs=ils_result.costs,
                    update_teacher=False,
                )
                for index, action in enumerate(ils_result.actions):
                    _add_to_pool(
                        pool=pools[index],
                        action=action,
                        problem=problem,
                        td=runtime.td[index],
                    )
            trajectory[-1] = state["best_costs"].copy()
            state["iteration"] = iteration + 1
            release_round(empty_cache=(iteration + 1) % 20 == 0)
    finally:
        runner.release(state)
        runner._reset_policy()
    return {
        "trajectory": np.asarray(trajectory, dtype=np.float32).T,
        "routes": state["best_solutions"].cpu().numpy(),
    }


def run_els_rew_batch(
    *,
    problem: str,
    runtime: Any,
    batch: Any,
    rounds: int,
    ls: ParallelLocalSearch,
    base_lambda: float,
    ils_iterations: int = 0,
) -> dict[str, Any]:
    runner = RadarEASRunner(kind="E1", runtime=runtime, template_batch=batch)
    state = runner.prepare_batch(batch)["state"]
    state["best_costs"] = np.full(int(batch.batch_size[0]), np.inf, dtype=np.float32)
    state["teacher_solutions"] = state["best_solutions"].clone()
    trajectory = []
    rng = np.random.default_rng(0)
    try:
        for iteration in range(rounds):
            teachers = state["teacher_solutions"][:, None, :]
            logprobs, actions, td_out, reward = _forward_eas_multi(
                decoder=state["decoder"],
                td=state["td_init"].clone(),
                cached_embeds=state["cached_embeds"],
                teachers=teachers,
                num_starts=runtime.n_start,
                env=runtime.env,
                force_teachers=iteration > 0,
            )
            group_size = runtime.n_start + 1
            batch_size = int(batch.batch_size[0])
            log_likelihood = _shaped_likelihood(
                logprobs,
                actions,
                td_out.get("mask", None),
                batch_size=batch_size,
                n_aug=runtime.n_augment,
                group_size=group_size,
            )
            action_shape = unbatchify(
                actions,
                (batch_size, runtime.n_augment, group_size),
            ).reshape(batch_size, runtime.n_augment, group_size, -1)
            sample_actions = action_shape[:, :, : runtime.n_start].reshape(
                batch_size,
                -1,
                action_shape.shape[-1],
            )
            sample_logp = log_likelihood[:, :, : runtime.n_start].reshape(batch_size, -1)
            selected_indices = np.stack(
                [rng.choice(sample_logp.shape[1], size=64, replace=False) for _ in range(batch_size)]
            )
            selected_actions = np.stack(
                [sample_actions[index, selected_indices[index]].cpu().numpy() for index in range(batch_size)]
            )
            rank_costs = []
            rank_actions = []
            for rank in range(64):
                rank_result = ls.improve(selected_actions[:, rank])
                rank_costs.append(rank_result.costs)
                rank_actions.append(rank_result.actions)
            ls_costs = np.stack(rank_costs, axis=1)
            route_width = max(action.shape[1] for action in rank_actions)
            ls_actions = np.full((batch_size, 64, route_width), -1, dtype=np.int64)
            for rank, actions in enumerate(rank_actions):
                ls_actions[:, rank, : actions.shape[1]] = actions
            selected_logp = torch.stack(
                [
                    sample_logp[index, torch.as_tensor(selected_indices[index], device=sample_logp.device)]
                    for index in range(batch_size)
                ]
            )
            ls_reward = torch.as_tensor(-ls_costs, dtype=torch.float32, device=selected_logp.device)
            advantage = ls_reward - ls_reward.mean(-1, keepdim=True)
            loss_rl = -(advantage * selected_logp).mean()
            loss_il = -log_likelihood[:, :, -1].mean()
            loss = loss_rl + base_lambda * loss_il
            state["optimizer"].zero_grad(set_to_none=True)
            loss.backward()
            state["optimizer"].step()

            best_indices = ls_costs.argmin(1)
            best_actions = ls_actions[np.arange(batch_size), best_indices]
            best_costs = ls_costs[np.arange(batch_size), best_indices]
            _update_best(
                state=state,
                candidate_actions=best_actions,
                candidate_costs=best_costs,
                update_teacher=True,
            )
            if ils_iterations:
                ils_result = ls.ils(
                    state["best_solutions"].cpu().numpy(),
                    iterations=ils_iterations,
                    seed=iteration,
                )
                _update_best(
                    state=state,
                    candidate_actions=ils_result.actions,
                    candidate_costs=ils_result.costs,
                    update_teacher=True,
                )
            trajectory.append(state["best_costs"].copy())
            state["iteration"] = iteration + 1
            release_round(empty_cache=(iteration + 1) % 20 == 0)
    finally:
        runner.release(state)
        runner._reset_policy()
    return {
        "trajectory": np.asarray(trajectory, dtype=np.float32).T,
        "routes": state["best_solutions"].cpu().numpy(),
    }
