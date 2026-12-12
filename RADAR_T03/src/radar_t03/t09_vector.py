"""GPU-batched T09 follower and one-step lookahead helpers.

The legacy :class:`radar_t03.t09_common.Follower` is intentionally kept as
the reference implementation.  This module batches the expensive dimensions
over instances, participating solutions, steps, and candidates while keeping
the same deterministic route completion semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import torch


def _td_value(td: Any, key: str, *, default: Any | None = None) -> torch.Tensor:
    value = td[key] if key in td else default
    if value is None:
        raise KeyError(key)
    if not torch.is_tensor(value):
        value = torch.as_tensor(value)
    return value.detach()


def stack_instances(tds: Iterable[Any], *, device: torch.device) -> dict[str, torch.Tensor]:
    """Stack homogeneous RADAR TensorDict instances for batched followers."""
    values = list(tds)
    if not values:
        raise ValueError("at least one instance is required")

    distance = torch.stack(
        [_td_value(td, "distance_matrix").float() for td in values],
        dim=0,
    ).to(device)
    batch, num_nodes, _ = distance.shape
    demand_parts: list[torch.Tensor] = []
    duration_parts: list[torch.Tensor] = []
    window_parts: list[torch.Tensor] = []
    service_parts: list[torch.Tensor] = []
    capacities: list[torch.Tensor] = []
    for td in values:
        if "demand_linehaul" in td:
            raw_demand = _td_value(td, "demand_linehaul").float().reshape(-1)
            demand = (
                raw_demand
                if raw_demand.numel() == num_nodes
                else torch.cat((torch.zeros(1), raw_demand))
            )
            capacity = _td_value(td, "vehicle_capacity").reshape(-1)[0].float()
            duration = _td_value(td, "duration_matrix").float()
            windows = _td_value(td, "time_windows").float()
            service = (
                _td_value(td, "service_time").float()
                if "service_time" in td
                else torch.zeros(num_nodes, dtype=torch.float32)
            )
        else:
            raw_demand = _td_value(td, "demand").float()
            raw_demand = raw_demand.reshape(-1)
            if raw_demand.numel() == num_nodes:
                # The legacy rcvrp follower indexes ``demand[node - 1]``.
                # A full depot-inclusive vector therefore needs to be shifted
                # right before the zero depot slot is prepended.
                raw_demand = raw_demand[:-1]
            demand = torch.cat((torch.zeros(1), raw_demand))
            capacity = _td_value(td, "capacity").reshape(-1)[0].float()
            duration = torch.zeros_like(distance[0])
            windows = torch.stack(
                (
                    torch.zeros(num_nodes, dtype=torch.float32),
                    torch.full((num_nodes,), 1e30, dtype=torch.float32),
                ),
                dim=-1,
            )
            service = torch.zeros(num_nodes, dtype=torch.float32)
        demand_parts.append(demand)
        duration_parts.append(duration)
        window_parts.append(windows)
        service_parts.append(service)
        capacities.append(capacity)

    return {
        "distance": distance,
        "demand": torch.stack(demand_parts, dim=0).to(device),
        "capacity": torch.stack(capacities, dim=0).to(device),
        "duration": torch.stack(duration_parts, dim=0).to(device),
        "windows": torch.stack(window_parts, dim=0).to(device),
        "service": torch.stack(service_parts, dim=0).to(device),
        "num_nodes": torch.tensor(num_nodes, dtype=torch.long, device=device),
        "batch_size": torch.tensor(batch, dtype=torch.long, device=device),
    }


def _as_batched_actions(actions: torch.Tensor | np.ndarray, *, device: torch.device) -> torch.Tensor:
    tensor = torch.as_tensor(actions, dtype=torch.long, device=device)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    return tensor


def prepare_teacher(
    teacher_actions: torch.Tensor | np.ndarray,
    *,
    problem: str,
    num_nodes: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Canonicalize teacher actions and return ``[batch, horizon]`` plus lengths."""
    teacher = _as_batched_actions(teacher_actions, device=device)
    batch, horizon = teacher.shape
    if problem == "atsp":
        width = min(horizon, num_nodes)
        teacher = teacher[:, :width]
        lengths = torch.full((batch,), width, dtype=torch.long, device=device)
        return teacher, lengths

    # Customer nodes are positive.  Zero is a depot/route separator, while
    # negative values are padding in the saved W routes.
    nonzero = teacher > 0
    positions = torch.arange(horizon, device=device).unsqueeze(0)
    last = torch.where(nonzero, positions, torch.full_like(positions, -1)).amax(dim=1)
    lengths = (last + 1).clamp_min(0)
    valid = positions < lengths.unsqueeze(1)
    teacher = teacher.masked_fill(~valid, -1)
    return teacher, lengths


def _teacher_vrp_metadata(
    teacher: torch.Tensor,
    lengths: torch.Tensor,
    *,
    num_nodes: int,
) -> dict[str, torch.Tensor]:
    """Build route lookup tensors from a batched teacher action."""
    batch, horizon = teacher.shape
    device = teacher.device
    positions = torch.arange(horizon, device=device).unsqueeze(0).expand(batch, -1)
    valid = positions < lengths.unsqueeze(1)
    depot = valid & (teacher == 0)
    customer = valid & (teacher > 0)
    route_id = torch.cumsum(depot.to(torch.long), dim=1) - depot.to(torch.long)
    route_id = torch.where(valid, route_id, -1)
    route_count = (route_id.max(dim=1).values + 1).clamp_min(1)

    route_start = torch.full(
        (batch, int(route_count.max().item())),
        horizon,
        dtype=torch.long,
        device=device,
    )
    route_positions = torch.where(valid, positions, torch.full_like(positions, horizon))
    route_start.scatter_reduce_(
        1,
        route_id.clamp_min(0),
        route_positions,
        reduce="amin",
        include_self=True,
    )
    route_pos = positions - route_start.gather(1, route_id.clamp_min(0))
    route_pos = torch.where(customer, route_pos, torch.full_like(route_pos, -1))

    route_id_by_node = torch.full(
        (batch, num_nodes),
        -1,
        dtype=torch.long,
        device=device,
    )
    route_pos_by_node = torch.full_like(route_id_by_node, -1)
    global_order = torch.full(
        (batch, num_nodes),
        horizon,
        dtype=torch.long,
        device=device,
    )
    node = teacher.clamp(0, num_nodes - 1)
    route_id_by_node.scatter_(1, node, route_id)
    route_pos_by_node.scatter_(1, node, route_pos)
    global_order.scatter_(1, node, positions)
    # Depot is not a customer candidate.
    route_id_by_node[:, 0] = -1
    route_pos_by_node[:, 0] = -1
    global_order[:, 0] = horizon
    max_routes = int(route_count.max().item())
    safe_route_id = route_id.clamp_min(0)
    safe_route_pos = route_pos.clamp_min(0)
    route_lengths = torch.zeros(
        (batch, max_routes),
        dtype=torch.long,
        device=device,
    )
    route_lengths.scatter_reduce_(
        1,
        safe_route_id,
        torch.where(customer, route_pos + 1, torch.zeros_like(route_pos)),
        reduce="amax",
        include_self=True,
    )
    max_route_length = int(route_lengths.max().item())
    route_nodes = torch.zeros(
        (batch, max_routes, max_route_length),
        dtype=torch.long,
        device=device,
    )
    batch_index = torch.arange(batch, device=device)[:, None].expand(batch, horizon)
    route_nodes[batch_index, safe_route_id, safe_route_pos.clamp_max(max_route_length - 1)] += torch.where(
        customer,
        teacher,
        torch.zeros_like(teacher),
    )
    route_nodes = torch.where(
        torch.arange(max_route_length, device=device).unsqueeze(0).unsqueeze(0)
        < route_lengths.unsqueeze(-1),
        route_nodes,
        torch.full_like(route_nodes, -1),
    )
    return {
        "route_id": route_id,
        "route_pos": route_pos,
        "route_id_by_node": route_id_by_node,
        "route_pos_by_node": route_pos_by_node,
        "global_order": global_order,
        "horizon": torch.tensor(horizon, dtype=torch.long, device=device),
        "route_nodes": route_nodes,
        "route_lengths": route_lengths,
    }


def _visited_before_steps(
    actions: torch.Tensor,
    *,
    num_nodes: int,
    include_zero: bool = False,
) -> torch.Tensor:
    """Return ``[batch, steps, nodes]`` visited masks before each action."""
    batch, steps = actions.shape
    visited = torch.zeros((batch, num_nodes), dtype=torch.bool, device=actions.device)
    result = torch.empty((batch, steps, num_nodes), dtype=torch.bool, device=actions.device)
    for step in range(steps):
        result[:, step] = visited
        action = actions[:, step]
        valid = (action >= 0) & (action < num_nodes)
        if not include_zero:
            valid &= action > 0
        if valid.any():
            visited.scatter_(1, action.clamp(0, num_nodes - 1).unsqueeze(1), valid.unsqueeze(1))
    return result


def _gather_node(matrix: torch.Tensor, row: torch.Tensor, column: torch.Tensor) -> torch.Tensor:
    """Gather ``matrix[row, column]`` for arbitrary matching indices."""
    return matrix.gather(2, column.unsqueeze(-1)).squeeze(-1).gather(
        1,
        row.unsqueeze(-1),
    ).squeeze(-1)


def tsp_step_deltas(
    *,
    distance: torch.Tensor,
    teacher: torch.Tensor,
    teacher_lengths: torch.Tensor,
    actions: torch.Tensor,
    candidates: torch.Tensor,
) -> torch.Tensor:
    """Batched TSP/ATSP A values for every solution step and candidate.

    The completion is prefix + candidate + the teacher nodes still unvisited,
    in teacher order.  The expression below is the vectorized form of that
    completion; it deliberately also handles repeated/visited candidates,
    because the legacy follower accepts those states rather than silently
    replacing them.
    """
    batch, steps = actions.shape
    num_nodes = distance.shape[-1]
    horizon = teacher.shape[1]
    device = distance.device
    visited = _visited_before_steps(actions, num_nodes=num_nodes, include_zero=True)
    positions = torch.arange(horizon, device=device).unsqueeze(0)
    valid_teacher = positions < teacher_lengths.unsqueeze(1)
    safe_teacher = teacher.clamp(0, num_nodes - 1)

    visited_teacher = visited.gather(
        2,
        safe_teacher.unsqueeze(1).expand(batch, steps, -1),
    )
    remaining = valid_teacher.unsqueeze(1) & ~visited_teacher
    candidate = candidates.clamp(0, num_nodes - 1)
    candidate_valid = candidates >= 0
    candidate_visited = visited.gather(2, candidate)
    remove = (
        ~candidate_visited.unsqueeze(-1)
        & (teacher[:, None, None, :] == candidate.unsqueeze(-1))
        & valid_teacher[:, None, None, :]
    )
    remaining_after = remaining.unsqueeze(2) & ~remove

    def sequence_stats(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        leading = mask.shape[:-1]
        has = mask.any(dim=-1)
        first_index = mask.to(torch.long).argmax(dim=-1)
        reversed_mask = mask.flip(-1)
        last_index = horizon - 1 - reversed_mask.to(torch.long).argmax(dim=-1)
        teacher_expanded = safe_teacher.reshape(
            (batch,) + (1,) * (len(leading) - 1) + (horizon,)
        ).expand(*leading, horizon)
        first = teacher_expanded.gather(
            -1,
            first_index.unsqueeze(-1),
        ).squeeze(-1)
        last = teacher_expanded.gather(
            -1,
            last_index.unsqueeze(-1),
        ).squeeze(-1)
        next_index = torch.full(
            mask.shape,
            horizon,
            dtype=torch.long,
            device=device,
        )
        for index in range(horizon - 2, -1, -1):
            next_index[..., index] = torch.where(
                mask[..., index + 1],
                torch.full_like(next_index[..., index], index + 1),
                next_index[..., index + 1],
            )
        edge_mask = mask[..., :-1] & (next_index[..., :-1] < horizon)
        batch_index = torch.arange(batch, device=device)
        batch_index = batch_index.reshape(
            (batch,) + (1,) * (len(leading) - 1) + (1,)
        )
        left_node = teacher_expanded[..., :-1]
        right_node = teacher_expanded.gather(
            -1,
            next_index[..., :-1].clamp_max(horizon - 1),
        )
        internal = distance[batch_index, left_node, right_node] * edge_mask
        internal = internal.sum(dim=-1)
        return first, last, internal

    before_first, before_last, before_internal = sequence_stats(remaining)
    after_first, after_last, after_internal = sequence_stats(remaining_after)

    prefix_internal = torch.zeros((batch, steps), dtype=distance.dtype, device=device)
    for step in range(1, steps):
        prefix_internal[:, step] = prefix_internal[:, step - 1]
        if step >= 2:
            prefix_internal[:, step] += distance[
                torch.arange(batch, device=device),
                actions[:, step - 2].clamp(0, num_nodes - 1),
                actions[:, step - 1].clamp(0, num_nodes - 1),
            ]
    prefix_has = torch.arange(steps, device=device).unsqueeze(0) > 0
    prefix_first = torch.zeros((batch, steps), dtype=torch.long, device=device)
    prefix_last = torch.zeros((batch, steps), dtype=torch.long, device=device)
    if steps > 1:
        prefix_first[:, 1:] = actions[:, :1].expand(-1, steps - 1)
        prefix_last[:, 1:] = actions[:, :-1].clamp(0, num_nodes - 1)
    prefix_first = prefix_first.clamp(0, num_nodes - 1)
    prefix_last = prefix_last.clamp(0, num_nodes - 1)
    before_has = remaining.any(dim=-1)
    after_has = remaining_after.any(dim=-1)

    def edge(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        if left.ndim == 2:
            batch_index = torch.arange(batch, device=device)[:, None]
        else:
            batch_index = torch.arange(batch, device=device)[:, None, None]
        return distance[batch_index, left, right]

    before_cost = prefix_internal
    before_cost = before_cost + torch.where(
        prefix_has & before_has,
        edge(prefix_last, before_first),
        torch.zeros_like(before_cost),
    )
    before_cost = before_cost + before_internal
    before_cost = before_cost + torch.where(
        before_has,
        edge(
            before_last,
            torch.where(prefix_has, prefix_first, before_first),
        ),
        torch.where(
            prefix_has,
            edge(prefix_last, prefix_first),
            torch.zeros_like(before_cost),
        ),
    )

    candidate_expanded = candidate
    after_cost = prefix_internal.unsqueeze(-1).expand_as(candidate)
    after_cost = after_cost + torch.where(
        prefix_has.unsqueeze(-1),
        edge(prefix_last.unsqueeze(-1).expand_as(candidate), candidate_expanded),
        torch.zeros_like(after_cost),
    )
    after_cost = after_cost + torch.where(
        after_has,
        edge(candidate_expanded, after_first),
        torch.zeros_like(after_cost),
    )
    after_cost = after_cost + after_internal
    first_after = torch.where(prefix_has.unsqueeze(-1), prefix_first.unsqueeze(-1).expand_as(candidate), candidate_expanded)
    after_cost = after_cost + torch.where(
        after_has,
        edge(after_last, first_after),
        torch.where(
            prefix_has.unsqueeze(-1),
            edge(candidate_expanded, first_after),
            torch.zeros_like(after_cost),
        ),
    )
    delta = after_cost.double() - before_cost.double().unsqueeze(-1)
    return torch.where(
        candidate_valid,
        after_cost.float() - before_cost.float().unsqueeze(-1),
        torch.zeros_like(after_cost.float() - before_cost.float().unsqueeze(-1)),
    )


@dataclass
class VRPState:
    visited: torch.Tensor
    current: torch.Tensor
    load: torch.Tensor
    time: torch.Tensor
    cost: torch.Tensor


def _vrp_state_from_actions(
    *,
    actions: torch.Tensor,
    instances: dict[str, torch.Tensor],
) -> tuple[VRPState, list[VRPState]]:
    """Build before-step states and per-step prefix states."""
    batch, steps = actions.shape
    num_nodes = int(instances["num_nodes"].item())
    distance = instances["distance"]
    demand = instances["demand"]
    duration = instances["duration"]
    windows = instances["windows"]
    service = instances["service"]
    device = actions.device

    visited = torch.zeros((batch, num_nodes), dtype=torch.bool, device=device)
    current = torch.zeros((batch,), dtype=torch.long, device=device)
    load = torch.zeros((batch,), dtype=distance.dtype, device=device)
    current_time = torch.zeros((batch,), dtype=distance.dtype, device=device)
    cost = torch.zeros((batch,), dtype=distance.dtype, device=device)
    before = VRPState(
        visited=torch.empty((batch, steps, num_nodes), dtype=torch.bool, device=device),
        current=torch.empty((batch, steps), dtype=torch.long, device=device),
        load=torch.empty((batch, steps), dtype=distance.dtype, device=device),
        time=torch.empty((batch, steps), dtype=distance.dtype, device=device),
        cost=torch.empty((batch, steps), dtype=distance.dtype, device=device),
    )
    prefixes: list[VRPState] = []
    for step in range(steps):
        before.visited[:, step] = visited
        before.current[:, step] = current
        before.load[:, step] = load
        before.time[:, step] = current_time
        before.cost[:, step] = cost
        prefixes.append(
            VRPState(
                visited=visited.clone(),
                current=current.clone(),
                load=load.clone(),
                time=current_time.clone(),
                cost=cost.clone(),
            )
        )
        action = actions[:, step]
        valid = action >= 0
        customer = valid & (action > 0) & (action < num_nodes)
        depot = valid & (action == 0)
        if customer.any():
            node = action.clamp(0, num_nodes - 1)
            batch_index = torch.arange(batch, device=device)
            cost = cost + distance[batch_index, current, node] * customer
            load = load + demand.gather(1, node.unsqueeze(1)).squeeze(1) * customer
            arrival = torch.maximum(
                current_time + duration[batch_index, current, node],
                windows[batch_index, node, 0],
            )
            current_time = torch.where(
                customer,
                arrival + service.gather(1, node.unsqueeze(1)).squeeze(1),
                current_time,
            )
            current = torch.where(customer, node, current)
            visited.scatter_(1, node.unsqueeze(1), customer.unsqueeze(1))
        if depot.any():
            batch_index = torch.arange(batch, device=device)
            cost = cost + distance[batch_index, current, torch.zeros_like(current)] * depot
            current = torch.where(depot, torch.zeros_like(current), current)
            load = torch.where(depot, torch.zeros_like(load), load)
            current_time = torch.where(depot, torch.zeros_like(current_time), current_time)
    return before, prefixes


def _vrp_after_candidate(
    *,
    before: VRPState,
    candidates: torch.Tensor,
    instances: dict[str, torch.Tensor],
) -> VRPState:
    batch, steps, count = candidates.shape
    num_nodes = int(instances["num_nodes"].item())
    device = candidates.device
    valid = candidates >= 0
    node = candidates.clamp(0, num_nodes - 1)
    customer = valid & (node > 0)
    depot = valid & (node == 0)

    visited = before.visited.unsqueeze(2).expand(batch, steps, count, num_nodes).clone()
    batch_index = torch.arange(batch, device=device)[:, None, None].expand(batch, steps, count)
    step_index = torch.arange(steps, device=device)[None, :, None].expand(batch, steps, count)
    current_before = before.current[:, :, None].expand(batch, steps, count)
    load_before = before.load[:, :, None].expand(batch, steps, count)
    time_before = before.time[:, :, None].expand(batch, steps, count)
    cost_before = before.cost[:, :, None].expand(batch, steps, count)

    demand = instances["demand"][batch_index, node]
    duration = instances["duration"][batch_index, current_before, node]
    window_early = instances["windows"][batch_index, node, 0]
    service = instances["service"][batch_index, node]
    arrival = torch.maximum(time_before + duration, window_early)
    after_current = torch.where(customer, node, torch.where(depot, torch.zeros_like(node), current_before))
    after_load = torch.where(
        customer,
        load_before + demand,
        torch.where(depot, torch.zeros_like(load_before), load_before),
    )
    after_time = torch.where(
        customer,
        arrival + service,
        torch.where(depot, torch.zeros_like(time_before), time_before),
    )
    after_cost = cost_before + instances["distance"][batch_index, current_before, node] * valid
    visited.scatter_(3, node.unsqueeze(-1), customer.unsqueeze(-1))
    return VRPState(
        visited=visited,
        current=after_current,
        load=after_load,
        time=after_time,
        cost=after_cost,
    )


def _simulate_route_costs(
    *,
    route_nodes: torch.Tensor,
    visited: torch.Tensor,
    current: torch.Tensor,
    load: torch.Tensor,
    current_time: torch.Tensor,
    instances: dict[str, torch.Tensor],
    instance_index: torch.Tensor,
    stop_on_depot: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate one teacher route per row.

    The returned blocked flag marks a row that reached the depot with an
    unvisited route customer but no feasible next customer.  ACVRPTW uses that
    flag to fall back to the legacy whole-solution simulation.
    """
    num_nodes = int(instances["num_nodes"].item())
    rows = torch.arange(route_nodes.shape[0], device=route_nodes.device)
    safe_nodes = route_nodes.clamp(0, num_nodes - 1)
    valid_nodes = route_nodes >= 0
    local_visited = visited.clone()
    distance = instances["distance"][instance_index]
    demand = instances["demand"][instance_index]
    capacity = instances["capacity"][instance_index]
    duration = instances["duration"][instance_index]
    windows = instances["windows"][instance_index]
    service = instances["service"][instance_index]
    current = current.clone()
    load = load.clone()
    current_time = current_time.clone()
    cost = torch.zeros_like(current_time)
    blocked = torch.zeros_like(current_time, dtype=torch.bool)
    max_events = 2 * route_nodes.shape[1] + 4
    for _ in range(max_events):
        row = distance[rows, current]
        node_demand = demand.gather(1, safe_nodes)
        node_windows = windows.gather(
            1,
            safe_nodes.unsqueeze(-1).expand(-1, -1, 2),
        )
        node_duration = duration[
            rows[:, None],
            current[:, None],
            safe_nodes,
        ]
        cap_ok = load.unsqueeze(1) + node_demand <= capacity.unsqueeze(1) + 1e-6
        arrival = torch.maximum(
            current_time.unsqueeze(1) + node_duration,
            node_windows[:, :, 0],
        )
        tw_ok = arrival <= node_windows[:, :, 1] + 1e-9
        eligible = valid_nodes & ~local_visited.gather(1, safe_nodes) & cap_ok & tw_ok
        has_next = eligible.any(dim=1)
        next_pos = eligible.to(torch.long).argmax(dim=1)
        next_node = route_nodes.gather(1, next_pos.unsqueeze(1)).squeeze(1)
        next_node = torch.where(has_next, next_node, torch.zeros_like(next_node))
        edge = row.gather(1, next_node.unsqueeze(1)).squeeze(1)
        cost = cost + torch.where(has_next, edge, torch.zeros_like(edge))
        if has_next.any():
            customer = has_next
            customer_demand = demand.gather(1, next_node.unsqueeze(1)).squeeze(1)
            customer_duration = duration[rows, current, next_node]
            customer_arrival = torch.maximum(
                current_time + customer_duration,
                windows[rows, next_node, 0],
            )
            customer_service = service.gather(1, next_node.unsqueeze(1)).squeeze(1)
            load = torch.where(customer, load + customer_demand, load)
            current_time = torch.where(
                customer,
                customer_arrival + customer_service,
                current_time,
            )
            current = torch.where(customer, next_node, current)
            local_visited.scatter_(1, next_node.unsqueeze(1), customer.unsqueeze(1))
        no_next = ~has_next
        if no_next.any():
            remaining = valid_nodes & ~local_visited.gather(1, safe_nodes)
            at_depot = current == 0
            if stop_on_depot:
                close = no_next & ~at_depot
                cost = cost + distance[rows, current, torch.zeros_like(current)] * close
                current = torch.where(close, torch.zeros_like(current), current)
                load = torch.where(close, torch.zeros_like(load), load)
                current_time = torch.where(close, torch.zeros_like(current_time), current_time)
                blocked = blocked | (no_next & at_depot & remaining.any(dim=1))
                break
            close = no_next & ~at_depot
            cost = cost + distance[rows, current, torch.zeros_like(current)] * close
            current = torch.where(close, torch.zeros_like(current), current)
            load = torch.where(close, torch.zeros_like(load), load)
            current_time = torch.where(close, torch.zeros_like(current_time), current_time)
            blocked = blocked | (no_next & at_depot & remaining.any(dim=1))
            if (no_next & at_depot).all():
                break
    return cost, blocked


def _vrp_step_deltas_two_route(
    *,
    instances: dict[str, torch.Tensor],
    teacher_meta: dict[str, torch.Tensor],
    before: VRPState,
    after: VRPState,
    candidates: torch.Tensor,
    problem: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact two-route decomposition for CVRP/ACVRPTW A values."""
    batch, steps = before.current.shape
    count = candidates.shape[-1]
    num_nodes = int(instances["num_nodes"].item())
    route_count = teacher_meta["route_nodes"].shape[1]
    route_length = teacher_meta["route_nodes"].shape[2]
    route_nodes = teacher_meta["route_nodes"]
    route_lengths = teacher_meta["route_lengths"]
    route_id_by_node = teacher_meta["route_id_by_node"]
    device = candidates.device

    # R(r, U) for every route in the before state.
    route_batch = batch * steps * route_count
    route_instance = torch.arange(batch, device=device).view(batch, 1, 1).expand(
        batch, steps, route_count
    ).reshape(-1)
    route_nodes_before = route_nodes.unsqueeze(1).expand(
        batch, steps, route_count, route_length
    ).reshape(route_batch, route_length)
    route_visited_before = before.visited.unsqueeze(2).expand(
        batch, steps, route_count, num_nodes
    ).reshape(route_batch, num_nodes)
    zeros = torch.zeros(route_batch, dtype=before.current.dtype, device=device)
    r_before, r_before_blocked = _simulate_route_costs(
        route_nodes=route_nodes_before,
        visited=route_visited_before,
        current=torch.zeros(route_batch, dtype=torch.long, device=device),
        load=zeros,
        current_time=zeros,
        instances=instances,
        instance_index=route_instance,
        stop_on_depot=False,
    )
    r_before = r_before.reshape(batch, steps, route_count)
    r_before_blocked = r_before_blocked.reshape(batch, steps, route_count)
    r_sum = r_before.sum(dim=-1)

    # C(u, r(u)) for the before state.
    current_route = route_id_by_node.gather(1, before.current.clamp(0, num_nodes - 1)).squeeze(1)
    current_route_safe = current_route.clamp(0, route_count - 1)
    cur_nodes = route_nodes.unsqueeze(1).expand(
        batch, steps, route_count, route_length
    ).gather(
        2,
        current_route_safe[:, :, None, None].expand(batch, steps, 1, route_length),
    ).squeeze(2)
    c_before, c_before_blocked = _simulate_route_costs(
        route_nodes=cur_nodes.reshape(batch * steps, route_length),
        visited=before.visited.reshape(batch * steps, num_nodes),
        current=before.current.reshape(-1),
        load=before.load.reshape(-1),
        current_time=before.time.reshape(-1),
        instances=instances,
        instance_index=torch.arange(batch, device=device).repeat_interleave(steps),
        stop_on_depot=True,
    )
    c_before = c_before.reshape(batch, steps)
    c_before = torch.where(current_route >= 0, c_before, torch.zeros_like(c_before))

    # Candidate route, C(a, r(a)) and R(r(a), U_after).
    cand_route = route_id_by_node[:, None, :].expand(
        batch, steps, num_nodes
    ).gather(
        2,
        candidates.clamp(0, num_nodes - 1),
    )
    cand_route_safe = cand_route.clamp(0, route_count - 1)
    cand_nodes = route_nodes.unsqueeze(1).expand(
        batch, steps, route_count, route_length
    ).gather(
        2,
        cand_route_safe.unsqueeze(-1).expand(batch, steps, count, route_length),
    )
    after_batch = batch * steps * count
    c_after, c_after_blocked = _simulate_route_costs(
        route_nodes=cand_nodes.reshape(after_batch, route_length),
        visited=after.visited.reshape(after_batch, num_nodes),
        current=after.current.reshape(-1),
        load=after.load.reshape(-1),
        current_time=after.time.reshape(-1),
        instances=instances,
        instance_index=torch.arange(batch, device=device).repeat_interleave(steps * count),
        stop_on_depot=True,
    )
    r_after, r_after_blocked = _simulate_route_costs(
        route_nodes=cand_nodes.reshape(after_batch, route_length),
        visited=after.visited.reshape(after_batch, num_nodes),
        current=torch.zeros(after_batch, dtype=torch.long, device=device),
        load=torch.zeros(after_batch, dtype=after.current.dtype, device=device),
        current_time=torch.zeros(after_batch, dtype=after.current.dtype, device=device),
        instances=instances,
        instance_index=torch.arange(batch, device=device).repeat_interleave(steps * count),
        stop_on_depot=False,
    )
    c_after = c_after.reshape(batch, steps, count)
    r_after = r_after.reshape(batch, steps, count)
    candidate_customer = candidates > 0
    c_after = torch.where(candidate_customer, c_after, torch.zeros_like(c_after))

    current = before.current
    edge_to_depot = instances["distance"][
        torch.arange(batch, device=device)[:, None],
        current,
        torch.zeros_like(current),
    ]
    before_total = c_before + r_sum
    candidate_route_cost = r_before.gather(2, cand_route_safe)
    delta_customer = c_after + r_after - c_before.unsqueeze(-1) - candidate_route_cost
    delta_depot = edge_to_depot.unsqueeze(-1) + r_sum.unsqueeze(-1) - before_total.unsqueeze(-1)
    delta = torch.where(candidate_customer, delta_customer, delta_depot)
    delta = torch.where(candidates >= 0, delta, torch.zeros_like(delta))

    fallback = (
        r_before_blocked.any(dim=-1)
        | c_before_blocked.reshape(batch, steps)
        | c_after_blocked.reshape(batch, steps, count).any(dim=-1)
        | r_after_blocked.reshape(batch, steps, count).any(dim=-1)
    )
    return delta.float(), fallback


def _vrp_completion_cost_chunk(
    *,
    instances: dict[str, torch.Tensor],
    teacher_meta: dict[str, torch.Tensor],
    state: VRPState,
    state_instances: torch.Tensor,
    problem: str,
    trace_actions: bool = False,
) -> torch.Tensor:
    """Complete a chunk of VRP states and return their action costs."""
    num_nodes = int(instances["num_nodes"].item())
    distance = instances["distance"][state_instances]
    demand = instances["demand"][state_instances]
    capacity = instances["capacity"][state_instances]
    duration = instances["duration"][state_instances]
    windows = instances["windows"][state_instances]
    service = instances["service"][state_instances]
    route_id_by_node = teacher_meta["route_id_by_node"][state_instances]
    route_pos_by_node = teacher_meta["route_pos_by_node"][state_instances]
    global_order = teacher_meta["global_order"][state_instances]
    horizon = int(teacher_meta["horizon"].item())

    visited = state.visited.clone()
    current = state.current.clone()
    load = state.load.clone()
    current_time = state.time.clone()
    cost = state.cost.clone()
    rows = torch.arange(state.current.shape[0], device=current.device)
    nodes = torch.arange(num_nodes, device=current.device)
    node_mask = nodes[None, :] > 0
    done = visited[:, 1:].all(dim=1)
    trajectory = (
        torch.full(
            (state.current.shape[0], 2 * num_nodes + 4),
            -1,
            dtype=torch.long,
            device=current.device,
        )
        if trace_actions
        else None
    )
    cursor = 0

    for _ in range(2 * num_nodes + 4):
        if done.all():
            break
        row = distance[rows, current]
        cap_ok = load.unsqueeze(1) + demand <= capacity.unsqueeze(1) + 1e-6
        arrival = torch.maximum(
            current_time.unsqueeze(1) + duration[rows, current],
            windows[:, :, 0],
        )
        tw_ok = arrival <= windows[:, :, 1] + 1e-9
        eligible = ~visited & node_mask & cap_ok & tw_ok & ~done.unsqueeze(1)

        current_route = route_id_by_node.gather(1, current.unsqueeze(1)).squeeze(1)
        same_route = route_id_by_node == current_route.unsqueeze(1)
        teacher_key = torch.where(
            current.unsqueeze(1) == 0,
            global_order,
            torch.where(
                same_route,
                route_pos_by_node,
                torch.full_like(route_pos_by_node, num_nodes + 1),
            ),
        )
        fallback_key = torch.full_like(teacher_key, num_nodes + 2) + nodes.unsqueeze(0)
        teacher_valid = torch.where(
            current.unsqueeze(1) == 0,
            global_order < horizon,
            same_route & (route_pos_by_node >= 0),
        )
        teacher_candidate = eligible & teacher_valid
        fallback_candidate = eligible & (current.unsqueeze(1) == 0)
        key = torch.where(
            teacher_candidate,
            teacher_key,
            torch.where(
                fallback_candidate,
                fallback_key,
                torch.full_like(teacher_key, 10**9),
            ),
        )
        key = torch.where(eligible, key, torch.full_like(key, 10**9))
        next_node = key.argmin(dim=1)
        has_next = key.min(dim=1).values < 10**8
        if current_route is not None:
            # If no teacher route candidate remains, the legacy follower
            # emits a depot for an open route and searches again from depot.
            next_node = torch.where(has_next, next_node, torch.zeros_like(next_node))
        next_node = torch.where(done, torch.zeros_like(next_node), next_node)
        append_customer = has_next & ~done & (next_node > 0)
        append_depot = ~done & ~append_customer
        next_node = torch.where(append_depot, torch.zeros_like(next_node), next_node)
        if trajectory is not None and cursor < trajectory.shape[1]:
            trajectory[:, cursor] = torch.where(
                append_customer | append_depot,
                next_node,
                torch.full_like(next_node, -1),
            )
            cursor += 1

        edge = row.gather(1, next_node.unsqueeze(1)).squeeze(1)
        append = append_customer | append_depot
        cost = cost + torch.where(append, edge, torch.zeros_like(edge))
        if append_customer.any():
            customer = next_node
            customer_demand = demand.gather(1, customer.unsqueeze(1)).squeeze(1)
            customer_duration = duration[rows, current, customer]
            customer_arrival = torch.maximum(
                current_time + customer_duration,
                windows[rows, customer, 0],
            )
            customer_service = service.gather(1, customer.unsqueeze(1)).squeeze(1)
            load = torch.where(append_customer, load + customer_demand, load)
            current_time = torch.where(
                append_customer,
                customer_arrival + customer_service,
                current_time,
            )
            current = torch.where(append_customer, customer, current)
            visited.scatter_(1, customer.unsqueeze(1), append_customer.unsqueeze(1))
        if append_depot.any():
            current = torch.where(append_depot, torch.zeros_like(current), current)
            load = torch.where(append_depot, torch.zeros_like(load), load)
            current_time = torch.where(append_depot, torch.zeros_like(current_time), current_time)
        done = visited[:, 1:].all(dim=1)

    # The legacy complete() closes a non-empty final route at the depot.
    final_row = distance[rows, current]
    closing = final_row.gather(1, torch.zeros_like(current).unsqueeze(1)).squeeze(1)
    cost = cost + torch.where((current != 0) & done, closing, torch.zeros_like(closing))
    if trace_actions:
        assert trajectory is not None
        return cost, trajectory
    return cost


def vrp_completion_cost(
    *,
    instances: dict[str, torch.Tensor],
    teacher_meta: dict[str, torch.Tensor],
    state: VRPState,
    state_instances: torch.Tensor,
    problem: str,
    chunk_size: int = 8192,
    trace_actions: bool = False,
) -> torch.Tensor:
    """Chunked wrapper around :func:`_vrp_completion_cost_chunk`."""
    total = int(state.current.numel())
    result = torch.empty(total, dtype=instances["distance"].dtype, device=state.current.device)
    traces = [] if trace_actions else None
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        chunk = VRPState(
            visited=state.visited[start:end],
            current=state.current[start:end],
            load=state.load[start:end],
            time=state.time[start:end],
            cost=state.cost[start:end],
        )
        output = _vrp_completion_cost_chunk(
            instances=instances,
            teacher_meta=teacher_meta,
            state=chunk,
            state_instances=state_instances[start:end],
            problem=problem,
            trace_actions=trace_actions,
        )
        if trace_actions:
            chunk_cost, chunk_trace = output
            result[start:end] = chunk_cost
            traces.append(chunk_trace)
        else:
            result[start:end] = output
    if trace_actions:
        assert traces is not None
        return result, torch.cat(traces, dim=0)
    return result


def _vrp_step_deltas_full(
    *,
    instances: dict[str, torch.Tensor],
    teacher: torch.Tensor,
    teacher_lengths: torch.Tensor,
    actions: torch.Tensor,
    candidates: torch.Tensor,
    problem: str,
) -> torch.Tensor:
    """Batched VRP A values for every solution step and candidate."""
    batch, steps = actions.shape
    count = candidates.shape[-1]
    num_nodes = int(instances["num_nodes"].item())
    teacher_meta = _teacher_vrp_metadata(teacher, teacher_lengths, num_nodes=num_nodes)
    before, _ = _vrp_state_from_actions(actions=actions, instances=instances)
    after = _vrp_after_candidate(
        before=before,
        candidates=candidates,
        instances=instances,
    )

    before_flat = VRPState(
        visited=before.visited.reshape(batch * steps, num_nodes),
        current=before.current.reshape(-1),
        load=before.load.reshape(-1),
        time=before.time.reshape(-1),
        cost=before.cost.reshape(-1),
    )
    after_flat = VRPState(
        visited=after.visited.reshape(batch * steps * count, num_nodes),
        current=after.current.reshape(-1),
        load=after.load.reshape(-1),
        time=after.time.reshape(-1),
        cost=after.cost.reshape(-1),
    )
    before_instances = torch.arange(batch, device=actions.device).repeat_interleave(steps)
    after_instances = torch.arange(batch, device=actions.device).repeat_interleave(steps * count)
    before_cost = vrp_completion_cost(
        instances=instances,
        teacher_meta=teacher_meta,
        state=before_flat,
        state_instances=before_instances,
        problem=problem,
    ).reshape(batch, steps)
    after_cost = vrp_completion_cost(
        instances=instances,
        teacher_meta=teacher_meta,
        state=after_flat,
        state_instances=after_instances,
        problem=problem,
    ).reshape(batch, steps, count)
    return after_cost.float() - before_cost.float().unsqueeze(-1)


def vrp_step_deltas(
    *,
    instances: dict[str, torch.Tensor],
    teacher: torch.Tensor,
    teacher_lengths: torch.Tensor,
    actions: torch.Tensor,
    candidates: torch.Tensor,
    problem: str,
) -> torch.Tensor:
    """Use the exact two-route decomposition, with legacy fallback."""
    batch, steps = actions.shape
    count = candidates.shape[-1]
    num_nodes = int(instances["num_nodes"].item())
    teacher_meta = _teacher_vrp_metadata(teacher, teacher_lengths, num_nodes=num_nodes)
    before, _ = _vrp_state_from_actions(actions=actions, instances=instances)
    after = _vrp_after_candidate(
        before=before,
        candidates=candidates,
        instances=instances,
    )
    # The current route simulator does not yet reproduce every ACVRPTW
    # fallback path. Keep the legacy whole-solution path for this problem until
    # the fallback mask is implemented; CVRP uses the exact two-route path.
    if problem == "rcvrptw":
        return _vrp_step_deltas_full(
            instances=instances,
            teacher=teacher,
            teacher_lengths=teacher_lengths,
            actions=actions,
            candidates=candidates,
            problem=problem,
        )
    delta, fallback = _vrp_step_deltas_two_route(
        instances=instances,
        teacher_meta=teacher_meta,
        before=before,
        after=after,
        candidates=candidates,
        problem=problem,
    )
    if not bool(fallback.any()):
        return delta
    return _vrp_step_deltas_full(
        instances=instances,
        teacher=teacher,
        teacher_lengths=teacher_lengths,
        actions=actions,
        candidates=candidates,
        problem=problem,
    )


def tsp_next_actions(
    *,
    teacher: torch.Tensor,
    teacher_lengths: torch.Tensor,
    actions: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Return the deterministic teacher follower action for each state."""
    visited = _visited_before_steps(actions, num_nodes=num_nodes, include_zero=True)
    batch, steps, _ = visited.shape
    safe_teacher = teacher.clamp(0, num_nodes - 1)
    valid_teacher = torch.arange(teacher.shape[1], device=teacher.device).unsqueeze(0) < teacher_lengths.unsqueeze(1)
    visited_teacher = visited.gather(
        2,
        safe_teacher.unsqueeze(1).expand(batch, steps, -1),
    )
    unvisited = valid_teacher.unsqueeze(1) & ~visited_teacher
    first = unvisited.to(torch.long).argmax(dim=-1)
    return torch.where(
        unvisited.any(dim=-1),
        safe_teacher.gather(1, first.reshape(batch, steps)).reshape(batch, steps),
        torch.zeros((batch, steps), dtype=torch.long, device=teacher.device),
    )


def vrp_next_actions(
    *,
    instances: dict[str, torch.Tensor],
    teacher: torch.Tensor,
    teacher_lengths: torch.Tensor,
    actions: torch.Tensor,
) -> torch.Tensor:
    """Return the legacy follower's next action for batched prefix states."""
    batch, steps = actions.shape
    num_nodes = int(instances["num_nodes"].item())
    teacher_meta = _teacher_vrp_metadata(teacher, teacher_lengths, num_nodes=num_nodes)
    before, _ = _vrp_state_from_actions(actions=actions, instances=instances)
    state = VRPState(
        visited=before.visited.reshape(batch * steps, num_nodes),
        current=before.current.reshape(-1),
        load=before.load.reshape(-1),
        time=before.time.reshape(-1),
        cost=before.cost.reshape(-1),
    )
    state_instances = torch.arange(batch, device=actions.device).repeat_interleave(steps)
    distance = instances["distance"][state_instances]
    demand = instances["demand"][state_instances]
    capacity = instances["capacity"][state_instances]
    duration = instances["duration"][state_instances]
    windows = instances["windows"][state_instances]
    route_id_by_node = teacher_meta["route_id_by_node"][state_instances]
    route_pos_by_node = teacher_meta["route_pos_by_node"][state_instances]
    global_order = teacher_meta["global_order"][state_instances]
    horizon = int(teacher_meta["horizon"].item())
    rows = torch.arange(state.current.shape[0], device=actions.device)
    nodes = torch.arange(num_nodes, device=actions.device)
    cap_ok = state.load.unsqueeze(1) + demand <= capacity.unsqueeze(1) + 1e-6
    arrival = torch.maximum(
        state.time.unsqueeze(1) + duration[rows, state.current],
        windows[:, :, 0],
    )
    tw_ok = arrival <= windows[:, :, 1] + 1e-9
    eligible = ~state.visited & (nodes[None, :] > 0) & cap_ok & tw_ok
    current_route = route_id_by_node.gather(1, state.current.unsqueeze(1)).squeeze(1)
    same_route = route_id_by_node == current_route.unsqueeze(1)
    teacher_key = torch.where(
        state.current.unsqueeze(1) == 0,
        global_order,
        torch.where(
            same_route,
            route_pos_by_node,
            torch.full_like(route_pos_by_node, num_nodes + 1),
        ),
    )
    fallback_key = torch.full_like(teacher_key, num_nodes + 2) + nodes.unsqueeze(0)
    teacher_valid = torch.where(
        state.current.unsqueeze(1) == 0,
        global_order < horizon,
        same_route & (route_pos_by_node >= 0),
    )
    key = torch.where(
        eligible & teacher_valid,
        teacher_key,
        torch.where(
            eligible & (state.current.unsqueeze(1) == 0),
            fallback_key,
            torch.full_like(teacher_key, 10**9),
        ),
    )
    next_node = key.argmin(dim=1)
    has_next = key.min(dim=1).values < 10**8
    return torch.where(has_next, next_node, torch.zeros_like(next_node)).reshape(batch, steps)


def teacher_costs(
    *,
    instances: dict[str, torch.Tensor],
    teacher: torch.Tensor,
    teacher_lengths: torch.Tensor,
    problem: str,
) -> torch.Tensor:
    """Compute teacher costs in the same convention as radar_action_cost."""
    batch = teacher.shape[0]
    device = teacher.device
    num_nodes = int(instances["num_nodes"].item())
    distance = instances["distance"]
    safe = teacher.clamp(0, num_nodes - 1)
    if problem == "atsp":
        rows = torch.arange(batch, device=device)[:, None]
        cols = torch.arange(teacher.shape[1] - 1, device=device)[None, :]
        valid = cols < (teacher_lengths[:, None] - 1)
        cost = distance[rows, safe[:, :-1], safe[:, 1:]] * valid
        last = teacher_lengths - 1
        last_node = safe.gather(1, last.unsqueeze(1)).squeeze(1)
        first_node = safe[:, 0]
        cost = cost.sum(dim=1) + distance[torch.arange(batch, device=device), last_node, first_node]
        return cost

    rows = torch.arange(batch, device=device)[:, None]
    positions = torch.arange(teacher.shape[1], device=device)[None, :]
    valid = positions < teacher_lengths[:, None]
    previous = torch.cat(
        (
            torch.zeros((batch, 1), dtype=torch.long, device=device),
            safe[:, :-1],
        ),
        dim=1,
    )
    edge = distance[rows, previous, safe] * valid
    last = (teacher_lengths - 1).clamp_min(0)
    last_node = safe.gather(1, last.unsqueeze(1)).squeeze(1)
    return edge.sum(dim=1) + distance[torch.arange(batch, device=device), last_node, torch.zeros(batch, dtype=torch.long, device=device)]
