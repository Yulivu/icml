"""E1-to-LS, S-LS, and E-LS search loops for T06."""

from __future__ import annotations

import multiprocessing as mp
import random
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from rl4co.utils.ops import batchify, unbatchify

from .eas_bridge import RadarEASRunner
from .search import encode_batch_once, get_decoding_strategy, release_round
from .t06_ls import RADARLocalSearch, radar_action_cost

WORKER_CONTEXTS: list[RADARLocalSearch] = []


def _init_worker(problem: str, tds: list[Any], seed: int) -> None:
    global WORKER_CONTEXTS
    WORKER_CONTEXTS = [RADARLocalSearch(problem, td, seed=seed + index) for index, td in enumerate(tds)]


def _improve_worker(index: int, action: np.ndarray) -> tuple[np.ndarray, float, bool, str]:
    result = WORKER_CONTEXTS[index].improve(action)
    return result.action, result.radar_cost, result.accepted, result.reason


def _split_routes(action: np.ndarray) -> list[list[int]]:
    values = np.asarray(action, dtype=np.int64)
    values = values[values >= 0]
    routes = []
    for segment in np.split(values, np.flatnonzero(values == 0)):
        route = segment[segment != 0].tolist()
        if route:
            routes.append(route)
    return routes


def _routes_to_action(routes: list[list[int]]) -> np.ndarray:
    action = []
    for route_index, route in enumerate(routes):
        if route_index:
            action.append(0)
        action.extend(route)
    return np.asarray(action, dtype=np.int64)


def _cheapest_insert(
    *,
    problem: str,
    td: Any,
    routes: list[list[int]],
    node: int,
) -> list[list[int]]:
    matrix = td["distance_matrix"].detach().cpu().numpy()
    if problem == "rcvrp":
        demand = td["demand"].detach().cpu().numpy()
        capacity = float(td["capacity"])
    else:
        demand = td["demand_linehaul"].detach().cpu().numpy()
        capacity = float(td["vehicle_capacity"].reshape(-1)[0])

    best_delta = float("inf")
    best_route = 0
    best_position = 0
    for route_index, route in enumerate(routes):
        route_demand = float(demand[np.asarray(route) - 1].sum()) if route else 0.0
        if route_demand + float(demand[node - 1]) > capacity + 1e-6:
            continue
        for position in range(len(route) + 1):
            prev_node = 0 if position == 0 else route[position - 1]
            next_node = 0 if position == len(route) else route[position]
            delta = (
                float(matrix[prev_node, node])
                + float(matrix[node, next_node])
                - float(matrix[prev_node, next_node])
            )
            if delta < best_delta:
                best_delta = delta
                best_route = route_index
                best_position = position
    if not np.isfinite(best_delta):
        routes.append([node])
    else:
        routes[best_route].insert(best_position, node)
    return routes


def _ils_worker(
    index: int,
    action: np.ndarray,
    iterations: int,
    seed: int,
) -> tuple[np.ndarray, float, int]:
    context = WORKER_CONTEXTS[index]
    rng = random.Random(seed + index)
    best_action = np.asarray(action, dtype=np.int64).copy()
    best_cost = radar_action_cost(context.problem, context.td, best_action)
    accepted = 0
    for _ in range(iterations):
        routes = _split_routes(best_action)
        customers = [node for route in routes for node in route]
        if len(customers) <= 10:
            break
        removed = set(rng.sample(customers, 10))
        candidate_routes = [[node for node in route if node not in removed] for route in routes]
        candidate_routes = [route for route in candidate_routes if route]
        for node in sorted(removed):
            candidate_routes = _cheapest_insert(
                problem=context.problem,
                td=context.td,
                routes=candidate_routes,
                node=node,
            )
        candidate = _routes_to_action(candidate_routes)
        improved = context.improve(candidate, allow_initial_infeasible=True)
        if improved.accepted and improved.radar_cost < best_cost:
            best_action = improved.action
            best_cost = improved.radar_cost
            accepted += 1
    return best_action, best_cost, accepted


def _ils_worker_atsp(
    index: int,
    action: np.ndarray,
    iterations: int,
    seed: int,
) -> tuple[np.ndarray, float, int]:
    context = WORKER_CONTEXTS[index]
    rng = random.Random(seed + index)
    values = np.asarray(action, dtype=np.int64)
    values = values[values >= 0]
    if values.size == 0 or values[0] != 0:
        values = np.concatenate(([0], values[values != 0]))
    best_action = values.copy()
    best_cost = radar_action_cost(context.problem, context.td, best_action)
    matrix = context.td["distance_matrix"].detach().cpu().numpy()
    accepted = 0
    for _ in range(iterations):
        customers = best_action[1:].tolist()
        if len(customers) <= 10:
            break
        removed = set(rng.sample(customers, 10))
        candidate = [0] + [node for node in customers if node not in removed]
        for node in sorted(removed):
            best_delta = float("inf")
            best_position = len(candidate)
            for position in range(1, len(candidate) + 1):
                previous = candidate[position - 1]
                following = 0 if position == len(candidate) else candidate[position]
                delta = (
                    float(matrix[previous, node])
                    + float(matrix[node, following])
                    - float(matrix[previous, following])
                )
                if delta < best_delta:
                    best_delta = delta
                    best_position = position
            candidate.insert(best_position, node)
        candidate_action = np.asarray(candidate, dtype=np.int64)
        improved = context.improve(candidate_action, allow_initial_infeasible=True)
        if improved.accepted and improved.radar_cost < best_cost:
            best_action = improved.action
            best_cost = improved.radar_cost
            accepted += 1
    return best_action, best_cost, accepted


@dataclass
class ParallelLSResult:
    actions: np.ndarray
    costs: np.ndarray
    accepted: np.ndarray
    reasons: list[str]


class ParallelLocalSearch:
    def __init__(self, *, problem: str, tds: list[Any], workers: int, seed: int) -> None:
        self.problem = problem
        self.workers = workers
        self.pool = mp.get_context("spawn").Pool(
            processes=workers,
            initializer=_init_worker,
            initargs=(problem, tds, seed),
        )

    def improve(self, actions: np.ndarray) -> ParallelLSResult:
        results = self.pool.starmap(
            _improve_worker,
            [(index, action) for index, action in enumerate(actions)],
        )
        width = max(len(action) for action, _, _, _ in results)
        padded = np.full((len(results), width), -1, dtype=np.int32)
        costs = np.empty(len(results), dtype=np.float32)
        accepted = np.empty(len(results), dtype=bool)
        reasons = []
        for index, (action, cost, was_accepted, reason) in enumerate(results):
            padded[index, : len(action)] = action
            costs[index] = cost
            accepted[index] = was_accepted
            reasons.append(reason)
        return ParallelLSResult(
            actions=padded,
            costs=costs,
            accepted=accepted,
            reasons=reasons,
        )

    def ils(self, actions: np.ndarray, iterations: int, seed: int) -> ParallelLSResult:
        worker = _ils_worker_atsp if self.problem == "atsp" else _ils_worker
        results = self.pool.starmap(
            worker,
            [(index, action, iterations, seed) for index, action in enumerate(actions)],
        )
        width = max(len(action) for action, _, _ in results)
        padded = np.full((len(results), width), -1, dtype=np.int32)
        costs = np.empty(len(results), dtype=np.float32)
        reasons = []
        for index, (action, cost, accepted) in enumerate(results):
            padded[index, : len(action)] = action
            costs[index] = cost
            reasons.append(str(accepted))
        return ParallelLSResult(
            actions=padded,
            costs=costs,
            accepted=np.ones(len(results), dtype=bool),
            reasons=reasons,
        )

    def close(self) -> None:
        self.pool.close()
        self.pool.join()


def _reward_per_instance(runtime: Any, td_reset: Any, actions: torch.Tensor) -> torch.Tensor:
    td_expanded = batchify(td_reset, runtime.n_start)
    if runtime.env.normalize:
        reward, _ = runtime.env.get_reward(td_expanded, actions)
    else:
        reward = runtime.env.get_reward(td_expanded, actions)
    return unbatchify(reward, (runtime.n_augment, runtime.n_start)).max(dim=-1)[0].max(dim=-1)[0]


@torch.inference_mode()
def decode_cached_actions(
    runtime: Any,
    encoded: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    policy = runtime.policy
    decoder = policy.decoder
    td_reset = encoded["td_reset"].clone()
    device = next(policy.parameters()).device
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        strategy = get_decoding_strategy(
            "multistart_sampling",
            temperature=policy.temperature,
            tanh_clipping=policy.tanh_clipping,
            mask_logits=policy.mask_logits,
            store_all_logp=False,
            num_starts=runtime.n_start,
        )
        td, env, _ = strategy.pre_decoder_hook(td_reset, runtime.env)
        step = 0
        while not td["done"].all():
            logits, mask = decoder(td, encoded["cached"], runtime.n_start)
            td = strategy.step(logits, mask, td)
            td = env.step(td)["next"]
            step += 1
            if step > 1_000_000:
                raise RuntimeError("cached decode did not terminate")
        _, actions, _, _ = strategy.post_decoder_hook(td, env)
    costs = -_reward_per_instance(runtime, encoded["td_reset"], actions).float().cpu().numpy()
    actions = unbatchify(actions, (runtime.n_augment, runtime.n_start))
    batch_size = encoded["td_reset"].batch_size[0] // runtime.n_augment
    flat_actions = actions.reshape(batch_size, -1, actions.shape[-1])
    cost_tensor = torch.from_numpy(costs)
    best_indices = cost_tensor.argmin(dim=-1)
    best_actions = flat_actions[
        torch.arange(batch_size, device=flat_actions.device),
        best_indices,
    ]
    return best_actions.cpu().numpy(), costs


def _actions_to_costs(problem: str, tds: list[Any], actions: np.ndarray) -> np.ndarray:
    return np.asarray(
        [radar_action_cost(problem, td, action) for td, action in zip(tds, actions, strict=True)],
        dtype=np.float32,
    )


def run_e1_to_ls_batch(
    *,
    problem: str,
    runtime: Any,
    batch: Any,
    rounds: int,
    ls: ParallelLocalSearch,
) -> dict[str, Any]:
    runner = RadarEASRunner(kind="E1", runtime=runtime, template_batch=batch)
    details = runner.run_batch_details(batch, rounds)
    trajectory = torch.stack(details["trajectory"], dim=1).numpy()
    improved = ls.improve(details["routes"].numpy())
    trajectory[:, -1] = improved.costs
    return {"trajectory": trajectory, "routes": improved.actions}


def run_s_ls_batch(
    *,
    problem: str,
    runtime: Any,
    batch: Any,
    rounds: int,
    ls: ParallelLocalSearch,
) -> dict[str, Any]:
    encoded = encode_batch_once(runtime, batch)
    best = np.full(int(batch.batch_size[0]), np.inf, dtype=np.float32)
    best_actions: list[np.ndarray | None] = [None] * int(batch.batch_size[0])
    trajectory = []
    try:
        for round_index in range(rounds):
            actions, _ = decode_cached_actions(runtime, encoded)
            improved = ls.improve(actions)
            replace = improved.costs < best
            for instance_index in np.flatnonzero(replace):
                best_actions[instance_index] = improved.actions[instance_index]
            best = np.where(replace, improved.costs, best)
            trajectory.append(best.copy())
            release_round(empty_cache=(round_index + 1) % 20 == 0)
    finally:
        del encoded
        release_round(empty_cache=True)
    route_width = max((len(action) for action in best_actions if action is not None), default=0)
    padded_routes = []
    for action in best_actions:
        if action is None:
            padded_routes.append(np.full(route_width, -1, dtype=np.int64))
        else:
            padded_routes.append(np.pad(action, (0, route_width - len(action)), constant_values=-1))
    return {
        "trajectory": np.asarray(trajectory, dtype=np.float32).T,
        "routes": np.asarray(padded_routes),
    }


def _safe_log_likelihood(
    *,
    problem: str,
    logprobs: torch.Tensor,
    actions: torch.Tensor,
) -> torch.Tensor:
    selected = logprobs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    num_nodes = int(actions.max()) + 1
    if problem == "atsp":
        node_indices = actions.long()
        node_mask = torch.ones_like(actions, dtype=torch.bool)
        node_count = num_nodes
    else:
        node_indices = actions.long() - 1
        node_mask = actions > 0
        node_count = num_nodes - 1
    steps = torch.arange(actions.shape[1], device=actions.device).expand_as(actions)
    first_step = torch.full(
        (actions.shape[0], node_count),
        actions.shape[1],
        dtype=torch.long,
        device=actions.device,
    )
    first_step.scatter_reduce_(
        1,
        node_indices.clamp(0, node_count - 1),
        steps,
        reduce="amin",
        include_self=True,
    )
    valid_length = first_step.max(dim=1).values + 1
    valid = steps < valid_length[:, None]
    valid &= node_mask | (actions == 0)
    selected = selected.masked_fill(selected <= -1000, 0.0)
    return selected.masked_fill(~valid, 0.0).sum(1)


def _els_step(
    *,
    runner: RadarEASRunner,
    state: dict[str, Any],
    problem: str,
    tds: list[Any],
    ls: ParallelLocalSearch,
    eas_lambda: float | None = None,
    k: int = 1,
    teacher_from_ls: bool = True,
    ils_iterations: int = 0,
    t09_mode: str | None = None,
    t09_weight: float | None = None,
    t09_sample_count: int = 64,
    t09_candidate_count: int = 16,
    imitation: bool = True,
    timing: dict[str, float] | None = None,
) -> np.ndarray:
    from rl4co.utils.decoding import get_log_likelihood

    td_init = state["td_init"]
    cached_embeds = state["cached_embeds"]
    optimizer = state["optimizer"]
    best_solutions = state["best_solutions"]
    teacher_solutions = state["teacher_solutions"]
    decoder = state["decoder"]
    batch_size = state["batch_size"]
    iteration = state["iteration"]

    n_aug = runner.runtime.n_augment
    n_start = runner.runtime.n_start
    group_size = n_start + 1
    best_solutions_expanded = teacher_solutions.repeat(n_aug, 1)
    if timing is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
    sampling_started = time.perf_counter()
    logprobs, actions, td_out, reward = decoder.forward_eas(
        td_init.clone(),
        cached_embeds=cached_embeds,
        best_solutions=best_solutions_expanded,
        iter_count=iteration,
        env=runner.runtime.env,
        decode_type="multistart_sampling",
        num_starts=n_start,
    )
    if timing is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
    if timing is not None:
        timing["sampling"] = timing.get("sampling", 0.0) + (
            time.perf_counter() - sampling_started
        )
    if isinstance(reward, tuple):
        reward = reward[0]
    raw_actions = actions
    if iteration == 0:
        log_likelihood = get_log_likelihood(logprobs, actions, td_out.get("mask", None))
    else:
        log_likelihood = _safe_log_likelihood(
            problem=problem,
            logprobs=logprobs,
            actions=raw_actions,
        )
    log_likelihood = unbatchify(
        log_likelihood,
        (batch_size, n_aug, group_size),
    ).reshape(batch_size, n_aug, group_size)
    reward = unbatchify(
        reward,
        (batch_size, n_aug, group_size),
    ).reshape(batch_size, n_aug, group_size)
    actions = unbatchify(
        actions,
        (batch_size, n_aug, group_size),
    ).reshape(batch_size, n_aug, group_size, -1)

    sample_reward = reward[..., :-1] if iteration > 0 else reward
    sample_actions = actions[..., :-1, :] if iteration > 0 else actions
    flat_reward = sample_reward.reshape(batch_size, -1)
    flat_actions = sample_actions.reshape(batch_size, -1, actions.shape[-1])
    k = min(k, flat_reward.shape[1])
    _, top_indices = torch.topk(flat_reward, k=k, dim=-1)
    sampled_actions = torch.gather(
        flat_actions,
        1,
        top_indices[:, :, None].expand(-1, -1, flat_actions.shape[-1]),
    ).cpu()
    candidate_costs = []
    candidate_actions = []
    ls_started = time.perf_counter()
    for rank in range(k):
        result = ls.improve(sampled_actions[:, rank].numpy())
        candidate_costs.append(result.costs)
        candidate_actions.append(result.actions)
    if timing is not None:
        timing["ls"] = timing.get("ls", 0.0) + (time.perf_counter() - ls_started)
    candidate_costs_array = np.stack(candidate_costs, axis=1)
    best_rank = candidate_costs_array.argmin(axis=1)
    improved_costs = candidate_costs_array[np.arange(batch_size), best_rank]
    selected_actions = [candidate_actions[rank][index] for index, rank in enumerate(best_rank)]
    action_width = max(len(action) for action in selected_actions)
    improved_actions = np.full((batch_size, action_width), -1, dtype=np.int64)
    for index, action in enumerate(selected_actions):
        improved_actions[index, : len(action)] = action

    current_costs = state["best_costs"]
    replace = improved_costs < current_costs
    if replace.any():
        replacement_actions = improved_actions[replace].copy()
        replacement_actions[replacement_actions < 0] = 0
        replacement = torch.as_tensor(
            replacement_actions,
            dtype=torch.long,
            device=best_solutions.device,
        )
        best_solutions[replace, : replacement.shape[1]] = replacement
    state["best_costs"] = np.where(replace, improved_costs, current_costs)
    current_costs = state["best_costs"]

    if teacher_from_ls:
        teacher_solutions.copy_(best_solutions)
    else:
        teacher_actions = sampled_actions[:, 0].numpy().copy()
        teacher_actions[teacher_actions < 0] = 0
        teacher_tensor = torch.as_tensor(
            teacher_actions,
            dtype=torch.long,
            device=teacher_solutions.device,
        )
        teacher_solutions.zero_()
        teacher_solutions[:, : teacher_tensor.shape[1]] = teacher_tensor

    if ils_iterations:
        ils_started = time.perf_counter()
        ils_result = ls.ils(
            best_solutions.cpu().numpy(),
            iterations=ils_iterations,
            seed=state["iteration"],
        )
        ils_replace = ils_result.costs < state["best_costs"]
        if ils_replace.any():
            replacement = torch.as_tensor(
                ils_result.actions[ils_replace],
                dtype=torch.long,
                device=best_solutions.device,
            )
            replacement[replacement < 0] = 0
            best_solutions[ils_replace, : replacement.shape[1]] = replacement
            state["best_costs"] = np.where(
                ils_replace,
                ils_result.costs,
                state["best_costs"],
            )
            current_costs = state["best_costs"]
            if teacher_from_ls:
                teacher_solutions.copy_(best_solutions)
        if timing is not None:
            timing["ils"] = timing.get("ils", 0.0) + (time.perf_counter() - ils_started)

    group_reward = reward[..., :-1]
    baseline = group_reward.mean(dim=-1, keepdim=True)
    advantage = group_reward - baseline
    loss_rl = -(advantage * log_likelihood[..., :-1]).mean()
    loss_il = -log_likelihood[..., -1].mean()
    lambda_value = runner.search.hparams.eas_lambda if eas_lambda is None else eas_lambda
    if not imitation:
        loss_il = torch.zeros((), device=loss_il.device)
    loss = loss_rl + lambda_value * loss_il
    if t09_mode is not None:
        from .t09_common import lookahead_loss

        look = lookahead_loss(
            problem=problem,
            tds=tds,
            teacher_actions=teacher_solutions.detach().cpu().numpy(),
            logprobs=logprobs,
            actions=raw_actions,
            batch_size=batch_size,
            n_aug=n_aug,
            n_start=n_start,
            group_size=group_size,
            mode=t09_mode,
            sample_seed=state["iteration"],
            sample_count=t09_sample_count,
            candidate_count=t09_candidate_count,
            timing=timing,
        )
        weight = lambda_value if t09_weight is None else t09_weight
        loss = loss + weight * look
    optimizer.zero_grad(set_to_none=True)
    if timing is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
    backward_started = time.perf_counter()
    loss.backward()
    optimizer.step()
    if timing is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
    if timing is not None:
        timing["loss_backward"] = timing.get("loss_backward", 0.0) + (
            time.perf_counter() - backward_started
        )

    if not np.isfinite(current_costs).all():
        raise FloatingPointError("E-LS produced non-finite cost")
    state["iteration"] = iteration + 1
    del logprobs, actions, td_out, reward, loss
    release_round(empty_cache=(iteration + 1) % 20 == 0)
    return current_costs


def run_els_batch(
    *,
    problem: str,
    runtime: Any,
    batch: Any,
    rounds: int,
    ls: ParallelLocalSearch,
    teacher_from_ls: bool = True,
    eas_lambda: float | None = None,
    k: int = 1,
    ils_iterations: int = 0,
    start: int = 0,
    t09_mode: str | None = None,
    t09_weight: float | None = None,
    t09_sample_count: int = 64,
    t09_candidate_count: int = 16,
    imitation: bool = True,
    collect_timing: bool = False,
) -> dict[str, Any]:
    runner = RadarEASRunner(kind="E1", runtime=runtime, template_batch=batch)
    state = runner.prepare_batch(batch)["state"]
    state["best_costs"] = np.full(int(batch.batch_size[0]), np.inf, dtype=np.float32)
    state["teacher_solutions"] = state["best_solutions"].clone()
    tds = [
        runtime.td[start + index].cpu()
        for index in range(int(batch.batch_size[0]))
    ]
    trajectory = []
    timings: list[dict[str, float]] = []
    try:
        for _ in range(rounds):
            round_timing: dict[str, float] | None = {} if collect_timing else None
            trajectory.append(
                _els_step(
                    runner=runner,
                    state=state,
                    problem=problem,
                    tds=tds,
                    ls=ls,
                    eas_lambda=eas_lambda,
                    k=k,
                    teacher_from_ls=teacher_from_ls,
                    ils_iterations=ils_iterations,
                    t09_mode=t09_mode,
                    t09_weight=t09_weight,
                    t09_sample_count=t09_sample_count,
                    t09_candidate_count=t09_candidate_count,
                    imitation=imitation,
                    timing=round_timing,
                )
            )
            if round_timing is not None:
                timings.append(round_timing)
        final = ls.improve(state["best_solutions"].detach().cpu().numpy())
        trajectory[-1] = final.costs
        routes = final.actions
    finally:
        runner.release(state)
        runner._reset_policy()
    result = {"trajectory": np.asarray(trajectory, dtype=np.float32).T, "routes": routes}
    if collect_timing:
        result["timings"] = timings
    return result


def time_t06_rounds(
    *,
    problem: str,
    runtime: Any,
    batch: Any,
    ls: ParallelLocalSearch,
    e1_rounds: int,
    repeats: int = 20,
) -> dict[str, Any]:
    e1 = RadarEASRunner(kind="E1", runtime=runtime, template_batch=batch)
    e1_state = e1.prepare_batch(batch)["state"]
    encoded_started = time.perf_counter()
    s_encoded = encode_batch_once(runtime, batch)
    torch.cuda.synchronize()
    encode_seconds = time.perf_counter() - encoded_started
    els = RadarEASRunner(kind="E1", runtime=runtime, template_batch=batch)
    els_state = els.prepare_batch(batch)["state"]
    els_state["best_costs"] = np.full(int(batch.batch_size[0]), np.inf, dtype=np.float32)
    els_state["teacher_solutions"] = els_state["best_solutions"].clone()
    tds = [runtime.td[index].cpu() for index in range(int(batch.batch_size[0]))]
    e1_times = []
    s_times = []
    els_times = []
    try:
        e1.step(e1_state)
        decode_cached_actions(runtime, s_encoded)
        _els_step(runner=els, state=els_state, problem=problem, tds=tds, ls=ls)
        for _ in range(repeats):
            started = time.perf_counter()
            e1.step(e1_state)
            torch.cuda.synchronize()
            e1_times.append(time.perf_counter() - started)

            started = time.perf_counter()
            actions, _ = decode_cached_actions(runtime, s_encoded)
            ls.improve(actions)
            s_times.append(time.perf_counter() - started)

            started = time.perf_counter()
            _els_step(runner=els, state=els_state, problem=problem, tds=tds, ls=ls)
            torch.cuda.synchronize()
            els_times.append(time.perf_counter() - started)
    finally:
        e1.release(e1_state)
        els.release(els_state)
        del s_encoded
        e1._reset_policy()
        els._reset_policy()
        release_round(empty_cache=True)

    e1_median = float(np.median(e1_times))
    s_decode_median = float(np.median(s_times))
    s_effective = (encode_seconds + 200.0 * s_decode_median) / 200.0
    els_median = float(np.median(els_times))
    s_rounds = max(0, int(e1_rounds * e1_median / s_effective)) if s_effective > 0 else 0
    els_rounds = max(0, int(e1_rounds * e1_median / els_median)) if els_median > 0 else 0
    return {
        "e1_raw_seconds": e1_times,
        "s_ls_raw_seconds": s_times,
        "e_ls_raw_seconds": els_times,
        "e1_median_seconds": e1_median,
        "s_ls_decode_median_seconds": s_decode_median,
        "s_ls_encoding_seconds": encode_seconds,
        "s_ls_effective_round_seconds": s_effective,
        "e_ls_median_seconds": els_median,
        "e1_rounds": e1_rounds,
        "s_ls_rounds": s_rounds,
        "e_ls_rounds": els_rounds,
    }


def time_els_variant(
    *,
    problem: str,
    runtime: Any,
    batch: Any,
    ls: ParallelLocalSearch,
    repeats: int,
    eas_lambda: float | None,
    k: int,
    teacher_from_ls: bool,
    ils_iterations: int = 0,
) -> dict[str, Any]:
    runner = RadarEASRunner(kind="E1", runtime=runtime, template_batch=batch)
    state = runner.prepare_batch(batch)["state"]
    state["best_costs"] = np.full(int(batch.batch_size[0]), np.inf, dtype=np.float32)
    state["teacher_solutions"] = state["best_solutions"].clone()
    tds = [runtime.td[index].cpu() for index in range(int(batch.batch_size[0]))]
    times = []
    try:
        _els_step(
            runner=runner,
            state=state,
            problem=problem,
            tds=tds,
            ls=ls,
            eas_lambda=eas_lambda,
            k=k,
            teacher_from_ls=teacher_from_ls,
            ils_iterations=ils_iterations,
        )
        for _ in range(repeats):
            started = time.perf_counter()
            _els_step(
                runner=runner,
                state=state,
                problem=problem,
                tds=tds,
                ls=ls,
                eas_lambda=eas_lambda,
                k=k,
                teacher_from_ls=teacher_from_ls,
                ils_iterations=ils_iterations,
            )
            torch.cuda.synchronize()
            times.append(time.perf_counter() - started)
    finally:
        runner.release(state)
        runner._reset_policy()
        release_round(empty_cache=True)
    return {"raw_seconds": times, "median_seconds": float(np.median(times))}
