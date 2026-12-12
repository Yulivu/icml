"""Follower and one-step lookahead utilities shared by T09 queues."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Iterable

import numpy as np
import torch

from .t06_ls import canonical_action, radar_action_cost, radar_action_feasible


def _clean(action: Iterable[int]) -> np.ndarray:
    values = np.asarray(list(action), dtype=np.int64)
    return values[values >= 0]


def _clean_for_problem(problem: str, action: Iterable[int]) -> np.ndarray:
    values = _clean(action)
    return canonical_action(problem, values) if problem == "atsp" else values


def _split_routes(action: Iterable[int]) -> list[list[int]]:
    values = _clean(action)
    routes: list[list[int]] = []
    for segment in np.split(values, np.flatnonzero(values == 0)):
        route = [int(node) for node in segment if node != 0]
        if route:
            routes.append(route)
    return routes


def _route_state(problem: str, td: Any, prefix: list[int]) -> tuple[int, int, float, set[int]]:
    """Return current route index, current node, load and visited customers."""
    if problem == "atsp":
        visited = {int(node) for node in prefix if int(node) != 0}
        return -1, int(prefix[-1]) if prefix else 0, 0.0, visited
    routes = _split_routes(prefix)
    visited = {node for route in routes for node in route}
    if not routes:
        return 0, 0, 0.0, visited
    if prefix and int(prefix[-1]) == 0:
        return len(routes), 0, 0.0, visited
    current_route = routes[-1]
    demand = td["demand"].detach().cpu().numpy() if problem == "rcvrp" else (
        td["demand_linehaul"].detach().cpu().numpy()
    )
    load = float(demand[np.asarray(current_route, dtype=np.int64) - 1].sum())
    return len(routes) - 1, current_route[-1], load, visited


def pfsp_makespan(order: Iterable[int], processing_times: np.ndarray) -> float:
    sequence = [int(job) - 1 for job in order if int(job) > 0]
    if not sequence:
        return 0.0
    jobs = processing_times.shape[1]
    machines = processing_times.shape[0]
    completion = np.zeros((machines, len(sequence)), dtype=np.float64)
    for column, job in enumerate(sequence):
        if job < 0 or job >= jobs:
            raise ValueError(f"invalid PFSP job {job + 1}")
        for machine in range(machines):
            previous_job = completion[machine, column - 1] if column else 0.0
            previous_machine = completion[machine - 1, column] if machine else 0.0
            completion[machine, column] = (
                max(previous_job, previous_machine) + float(processing_times[machine, job])
            )
    return float(completion[-1, -1])


@dataclass
class _VRPContext:
    routes: list[list[int]]
    demand: np.ndarray
    capacity: float
    duration: np.ndarray
    windows: np.ndarray
    service: np.ndarray


class Follower:
    """Deterministic follower H_y for a complete teacher action y."""

    def __init__(self, *, problem: str, td: Any, teacher_action: Iterable[int]) -> None:
        self.problem = problem
        self.td = td
        self.teacher = _clean_for_problem(problem, teacher_action)
        if self.teacher.size == 0:
            raise ValueError("teacher action is empty")
        self.tw_fallback_count = 0
        self._vrp: _VRPContext | None = None
        if problem in {"rcvrp", "rcvrptw"}:
            if problem == "rcvrp":
                duration = np.zeros_like(td["distance_matrix"].detach().cpu().numpy())
                windows = np.zeros((duration.shape[0], 2), dtype=np.float64)
                service = np.zeros(duration.shape[0], dtype=np.float64)
            else:
                duration = td["duration_matrix"].detach().cpu().numpy()
                windows = td["time_windows"].detach().cpu().numpy()
                service = (
                    td["service_time"].detach().cpu().numpy()
                    if "service_time" in td.keys()
                    else np.zeros(windows.shape[0])
                )
            self._vrp = _VRPContext(
                routes=_split_routes(self.teacher),
                demand=(
                    td["demand"].detach().cpu().numpy()
                    if problem == "rcvrp"
                    else td["demand_linehaul"].detach().cpu().numpy()
                ),
                capacity=float(
                    td["capacity"].item()
                    if problem == "rcvrp"
                    else td["vehicle_capacity"].reshape(-1)[0].item()
                ),
                duration=duration,
                windows=windows,
                service=service,
            )
        elif problem == "pfsp":
            if "processing_times" not in td:
                raise KeyError("PFSP td requires processing_times")
        elif problem != "atsp":
            raise ValueError(f"unsupported follower problem: {problem}")

    def _vrp_timing(self, route_prefix: list[int]) -> tuple[float, int]:
        """Return completion time and current node for the current route prefix."""
        context = self._vrp
        assert context is not None
        if not route_prefix:
            return 0.0, 0
        current_time = 0.0
        current = 0
        for node in route_prefix:
            arrival = max(current_time + float(context.duration[current, node]), float(context.windows[node, 0]))
            if arrival > float(context.windows[node, 1]) + 1e-9:
                return float("inf"), node
            current_time = arrival + float(context.service[node])
            current = int(node)
        return current_time, current

    def _fits(self, node: int, current: int, load: float, route_prefix: list[int]) -> bool:
        context = self._vrp
        assert context is not None
        if load + float(context.demand[node - 1]) > context.capacity + 1e-6:
            return False
        if self.problem == "rcvrp":
            return True
        current_time, _ = self._vrp_timing(route_prefix)
        arrival = max(current_time + float(context.duration[current, node]), float(context.windows[node, 0]))
        return arrival <= float(context.windows[node, 1]) + 1e-9

    def next_action(self, prefix: Iterable[int]) -> int:
        prefix_list = [int(node) for node in _clean(prefix)]
        if self.problem == "atsp":
            visited = set(prefix_list)
            for node in self.teacher.tolist():
                if int(node) not in visited:
                    return int(node)
            return 0
        if self.problem == "pfsp":
            visited = set(prefix_list)
            for job in self.teacher.tolist():
                if int(job) not in visited:
                    return int(job)
            return 0

        context = self._vrp
        assert context is not None
        routes = _split_routes(prefix_list)
        visited = {node for route in routes for node in route}
        current_route, current, load, _ = _route_state(self.problem, self.td, prefix_list)
        if current != 0:
            teacher_route = next(
                (route for route in context.routes if current in route),
                None,
            )
            if teacher_route is not None:
                route_prefix = routes[-1] if routes else []
                for node in teacher_route:
                    if node not in visited and self._fits(node, current, load, route_prefix):
                        return node
            return 0

        for route in context.routes:
            for node in route:
                if node not in visited and self._fits(node, 0, 0.0, []):
                    return node
        for node in range(1, len(context.demand) + 1):
            if node not in visited and self._fits(node, 0, 0.0, []):
                self.tw_fallback_count += 1 if self.problem == "rcvrptw" else 0
                return node
        return 0

    def complete(self, prefix: Iterable[int]) -> np.ndarray:
        values = list(int(node) for node in _clean(prefix))
        if self.problem != "atsp" and not values:
            values = []
        for _ in range(10_000):
            nxt = self.next_action(values)
            if self.problem in {"atsp", "pfsp"}:
                unvisited = set(self.teacher.tolist()) - set(values)
                if not unvisited:
                    return np.asarray(values, dtype=np.int64)
                values.append(nxt)
            else:
                context = self._vrp
                assert context is not None
                unvisited = set().union(*[set(route) for route in context.routes]) - set(values)
                if not unvisited:
                    if values and values[-1] != 0:
                        values.append(0)
                    return np.asarray(values, dtype=np.int64)
                if nxt == 0:
                    if not values or values[-1] != 0:
                        values.append(0)
                    continue
                values.append(nxt)
        raise RuntimeError("follower did not terminate")

    def value(self, prefix: Iterable[int]) -> float:
        action = self.complete(prefix)
        if self.problem == "pfsp":
            processing = self.td["processing_times"]
            if hasattr(processing, "detach"):
                processing = processing.detach().cpu().numpy()
            return pfsp_makespan(action, np.asarray(processing))
        return radar_action_cost(self.problem, self.td, action)

    def feasible_complete(self, prefix: Iterable[int]) -> bool:
        if self.problem == "pfsp":
            return True
        return radar_action_feasible(self.problem, self.td, self.complete(prefix))


def action_decomposition(
    *,
    problem: str,
    td: Any,
    student_action: Iterable[int],
    teacher_action: Iterable[int],
) -> tuple[list[float], int]:
    """Return per-step A values and the follower's TW fallback count."""
    follower = Follower(problem=problem, td=td, teacher_action=teacher_action)
    action = _clean_for_problem(problem, student_action)
    prefix: list[int] = []
    values: list[float] = []
    for node in action:
        before = follower.value(prefix)
        prefix.append(int(node))
        after = follower.value(prefix)
        values.append(after - before)
    return values, follower.tw_fallback_count


def closed_form_tsp_delta(
    *,
    td: Any,
    teacher_action: Iterable[int],
    prefix: Iterable[int],
    candidate: int,
) -> float:
    """Closed-form A for TSP/ATSP, assuming the teacher starts at 0."""
    return float(
        closed_form_tsp_deltas(
            td=td,
            teacher_action=teacher_action,
            prefix=prefix,
            candidates=[int(candidate)],
        )[0]
    )


def closed_form_tsp_deltas(
    *,
    td: Any,
    teacher_action: Iterable[int],
    prefix: Iterable[int],
    candidates: Iterable[int],
) -> np.ndarray:
    """Vectorized closed-form A values for a batch of TSP/ATSP candidates."""
    teacher = _clean_for_problem("atsp", teacher_action)
    prefix_values = _clean(prefix)
    candidate_values = np.asarray(list(candidates), dtype=np.int64)
    if candidate_values.size == 0:
        return np.empty(0, dtype=np.float64)
    visited = set(prefix_values.tolist())
    unvisited = np.asarray(
        [int(node) for node in teacher.tolist() if int(node) not in visited],
        dtype=np.int64,
    )
    if unvisited.size == 0:
        return np.zeros(candidate_values.shape, dtype=np.float64)
    first = int(unvisited[0])
    current = int(prefix_values[-1]) if len(prefix_values) else 0
    matrix = td["distance_matrix"]
    matrix = (
        matrix.detach().cpu().numpy()
        if hasattr(matrix, "detach")
        else np.asarray(matrix)
    )
    position_lookup = np.full(int(max(matrix.shape[0], unvisited.max() + 1)), -1, dtype=np.int64)
    position_lookup[unvisited] = np.arange(len(unvisited), dtype=np.int64)
    positions = position_lookup[candidate_values]
    valid = positions > 0
    result = np.zeros(candidate_values.shape, dtype=np.float64)
    if not valid.any():
        return result
    valid_candidates = candidate_values[valid]
    valid_positions = positions[valid]
    previous = unvisited[valid_positions - 1]
    following = np.zeros_like(valid_positions, dtype=np.int64)
    has_following = valid_positions + 1 < len(unvisited)
    following[has_following] = unvisited[valid_positions[has_following] + 1]
    result[valid] = (
        matrix[current, valid_candidates]
        + matrix[valid_candidates, first]
        - matrix[current, first]
        - (
            matrix[previous, valid_candidates]
            + matrix[valid_candidates, following]
            - matrix[previous, following]
        )
    )
    return result


def _top_candidates(logp: torch.Tensor, follower_action: int, limit: int = 16) -> list[int]:
    values = logp.detach().float().reshape(-1)
    count = min(limit, values.numel())
    candidates = torch.topk(values, k=count).indices.cpu().tolist()
    candidates = [int(value) for value in candidates if np.isfinite(values[int(value)].item())]
    if follower_action not in candidates:
        candidates.append(int(follower_action))
    return candidates


def lookahead_loss(
    *,
    problem: str,
    tds: list[Any],
    teacher_actions: np.ndarray,
    logprobs: torch.Tensor,
    actions: torch.Tensor,
    batch_size: int,
    n_aug: int,
    n_start: int,
    group_size: int,
    mode: str = "ro",
    sample_count: int = 64,
    candidate_count: int = 16,
    sample_seed: int = 0,
    timing: dict[str, float] | None = None,
) -> torch.Tensor:
    """Compute L_RO or L_SL from raw student actions/log-probabilities."""
    if mode not in {"ro", "sl"}:
        raise ValueError(mode)
    started = time.perf_counter()
    shaped_logp = logprobs.reshape(
        batch_size,
        n_aug,
        group_size,
        *logprobs.shape[1:],
    )
    shaped_actions = actions.reshape(batch_size, n_aug, group_size, -1)
    rng = np.random.default_rng(sample_seed)
    flat_size = n_aug * n_start
    selected = np.sort(
        rng.choice(
            flat_size,
            size=min(sample_count, flat_size),
            replace=False,
        )
    )
    sample_indices = torch.as_tensor(selected, dtype=torch.long, device=logprobs.device)
    sample_aug = sample_indices // n_start
    sample_rank = sample_indices % n_start
    sample_actions = shaped_actions[:, sample_aug, sample_rank].contiguous()
    sample_logp = shaped_logp[:, sample_aug, sample_rank].contiguous()

    # The tensor path uses the same teacher action and logits already produced
    # by the EAS decode.  It never invokes the decoder for a replay forward.
    from .t09_vector import (
        prepare_teacher,
        stack_instances,
        teacher_costs,
        tsp_next_actions,
        tsp_step_deltas,
        vrp_next_actions,
        vrp_step_deltas,
    )

    device = logprobs.device
    teacher = torch.as_tensor(
        np.asarray(teacher_actions, dtype=np.int64),
        dtype=torch.long,
        device=device,
    )
    num_nodes = int(tds[0]["distance_matrix"].shape[0])
    teacher, teacher_lengths = prepare_teacher(
        teacher,
        problem=problem,
        num_nodes=num_nodes,
        device=device,
    )
    if problem == "atsp":
        instances = {
            "distance": torch.stack(
                [td["distance_matrix"].detach().float() for td in tds],
                dim=0,
            ).to(device),
            "num_nodes": torch.tensor(num_nodes, dtype=torch.long, device=device),
        }
    else:
        instances = stack_instances(tds, device=device)

    repeat = len(selected)
    if repeat == 0:
        return torch.zeros((), device=logprobs.device)
    teacher_flat = teacher.repeat_interleave(repeat, dim=0)
    lengths_flat = teacher_lengths.repeat_interleave(repeat, dim=0)
    actions_flat = sample_actions.reshape(batch_size * repeat, -1)
    repeated_instances = {
        key: value.repeat_interleave(repeat, dim=0)
        if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == batch_size
        else value
        for key, value in instances.items()
    }
    if problem == "atsp":
        teacher_next = tsp_next_actions(
            teacher=teacher_flat,
            teacher_lengths=lengths_flat,
            actions=actions_flat,
            num_nodes=num_nodes,
        ).reshape(batch_size, repeat, -1)
    else:
        teacher_next = vrp_next_actions(
            instances=repeated_instances,
            teacher=teacher_flat,
            teacher_lengths=lengths_flat,
            actions=actions_flat,
        ).reshape(batch_size, repeat, -1)

    if timing is not None:
        timing["state_construction"] = timing.get("state_construction", 0.0) + (
            time.perf_counter() - started
        )

    started = time.perf_counter()
    if mode == "sl":
        target = teacher_next
        weight = (sample_actions != teacher_next).to(sample_logp.dtype)
    else:
        if candidate_count not in (8, 16):
            raise ValueError("candidate_count must be 8 or 16")
        count = min(candidate_count, sample_logp.shape[-1])
        topk = torch.topk(
            sample_logp.detach().float(),
            k=count,
            dim=-1,
        ).indices
        candidates = torch.empty(
            (*topk.shape[:-1], count + 1),
            dtype=torch.long,
            device=device,
        )
        candidates[..., :count] = topk
        candidates[..., count] = teacher_next
        candidates = candidates.reshape(batch_size * repeat, sample_actions.shape[-1], -1)
        if problem == "atsp":
            deltas = tsp_step_deltas(
                distance=instances["distance"].repeat_interleave(repeat, dim=0),
                teacher=teacher_flat,
                teacher_lengths=lengths_flat,
                actions=actions_flat,
                candidates=candidates,
            )
        else:
            deltas = vrp_step_deltas(
                instances=repeated_instances,
                teacher=teacher_flat,
                teacher_lengths=lengths_flat,
                actions=actions_flat,
                candidates=candidates,
                problem=problem,
            )
        deltas = deltas.reshape(batch_size, repeat, sample_actions.shape[-1], -1)
        candidates = candidates.reshape(batch_size, repeat, sample_actions.shape[-1], -1)

        # Match the legacy min(delta, teacher-first tie break) without moving
        # any candidate-delta computation onto the autograd graph.
        best_delta = torch.full(
            teacher_next.shape,
            float("inf"),
            dtype=deltas.dtype,
            device=device,
        )
        best_index = torch.zeros_like(teacher_next)
        for index in range(candidates.shape[-1]):
            value = deltas[..., index]
            is_better = value < best_delta
            is_teacher = candidates[..., index] == teacher_next
            is_tie_teacher = (value == best_delta) & is_teacher
            update = is_better | is_tie_teacher
            best_delta = torch.where(update, value, best_delta)
            best_index = torch.where(update, torch.full_like(best_index, index), best_index)
        target = candidates.gather(-1, best_index.unsqueeze(-1)).squeeze(-1)
        target_delta = best_delta
        if problem == "atsp":
            student_delta = tsp_step_deltas(
                distance=instances["distance"].repeat_interleave(repeat, dim=0),
                teacher=teacher_flat,
                teacher_lengths=lengths_flat,
                actions=actions_flat,
                candidates=sample_actions.reshape(batch_size * repeat, -1).unsqueeze(-1),
            ).reshape(batch_size, repeat, -1)
        else:
            student_delta = vrp_step_deltas(
                instances=repeated_instances,
                teacher=teacher_flat,
                teacher_lengths=lengths_flat,
                actions=actions_flat,
                candidates=sample_actions.reshape(batch_size * repeat, -1).unsqueeze(-1),
                problem=problem,
            ).reshape(batch_size, repeat, -1)
        customer_count = (
            (teacher > 0)
            & (
                torch.arange(teacher.shape[1], device=device).unsqueeze(0)
                < teacher_lengths.unsqueeze(1)
            )
        ).sum(dim=1)
        lbar = teacher_costs(
            instances=instances,
            teacher=teacher,
            teacher_lengths=teacher_lengths,
            problem=problem,
        ) / customer_count.clamp_min(1).to(deltas.dtype)
        weight = ((student_delta - target_delta) / lbar[:, None, None]).clamp_min(0.0)

    target_logp = sample_logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    terms = -target_logp * weight
    mask = torch.isfinite(terms) & (weight > 0)
    if timing is not None:
        timing["follower_action"] = timing.get("follower_action", 0.0) + (
            time.perf_counter() - started
        )
    if not mask.any():
        return torch.zeros((), device=logprobs.device)
    return terms[mask].mean()
