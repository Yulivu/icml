"""PyVRP local-search bridge for RADAR T06."""

from __future__ import annotations

import importlib.metadata
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from pyvrp import (
    Client,
    CostEvaluator,
    Depot,
    ProblemData,
    RandomNumberGenerator,
    Solution,
    VehicleType,
)
from pyvrp.search import (
    NODE_OPERATORS,
    ROUTE_OPERATORS,
    LocalSearch,
    NeighbourhoodParams,
    compute_neighbours,
)
from torch.utils.data import DataLoader

SCALING_FACTOR = 1000
MAX_VALUE = 1 << 32
MAX_RAW_VALUE = 1_000_000.0
LS_PENALTY = 1_000_000_000


def pyvrp_version() -> str:
    return importlib.metadata.version("pyvrp")


def _scaled_int(array: np.ndarray) -> np.ndarray:
    values = np.rint(np.asarray(array, dtype=np.float64) * SCALING_FACTOR)
    values = np.clip(values, 0, np.iinfo(np.int32).max)
    return values.astype(np.int32)


def _scaled_time_windows(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array, dtype=np.float64) * SCALING_FACTOR
    values = np.stack(
        (
            np.floor(values[:, 0]),
            np.ceil(values[:, 1]),
        ),
        axis=-1,
    )
    return np.clip(values, 0, np.iinfo(np.int32).max).astype(np.int32)


def _full_vrp_instance(problem: str, td: Any) -> dict[str, np.ndarray | float | bool | int]:
    cpu = {key: value.detach().cpu() for key, value in td.items()}
    if problem == "rcvrp":
        locs = torch.cat((cpu["depot"].reshape(1, 2), cpu["locs"]), dim=0)
        delivery = torch.cat((torch.zeros(1), cpu["demand"]))
        time_windows = torch.stack(
            (
                torch.zeros(locs.shape[0]),
                torch.full((locs.shape[0],), MAX_RAW_VALUE),
            ),
            dim=-1,
        )
        service = torch.zeros(locs.shape[0])
        capacity = float(cpu["capacity"])
        distance_matrix = cpu["distance_matrix"]
        duration_matrix = torch.zeros_like(distance_matrix)
    elif problem == "rcvrptw":
        locs = cpu["locs"]
        delivery = torch.cat((torch.zeros(1), cpu["demand_linehaul"]))
        time_windows = cpu["time_windows"]
        service = cpu["service_time"]
        capacity = float(cpu["vehicle_capacity"].reshape(-1)[0])
        distance_matrix = cpu["distance_matrix"]
        duration_matrix = cpu["duration_matrix"]
    else:
        raise ValueError(f"not a VRP instance: {problem}")

    return {
        "locs": locs.numpy(),
        "delivery": delivery.numpy(),
        "pickup": np.zeros_like(delivery.numpy()),
        "time_windows": time_windows.numpy(),
        "service": service.numpy(),
        "capacity": capacity,
        "max_distance": MAX_RAW_VALUE,
        "distance_matrix": distance_matrix.numpy(),
        "duration_matrix": duration_matrix.numpy(),
        "open_route": False,
        "backhaul_class": 0,
    }


def instance2data(problem: str, td: Any) -> ProblemData:
    """Convert one RADAR instance to PyVRP ProblemData."""

    if problem == "atsp":
        matrix = _scaled_int(td["distance_matrix"].detach().cpu().numpy())
        locs = td.get("locs", None)
        coords = (
            _scaled_int(locs.detach().cpu().numpy())
            if locs is not None
            else np.zeros((matrix.shape[0], 2), dtype=np.int32)
        )
        depots = [Depot(x=int(coords[0, 0]), y=int(coords[0, 1]))]
        clients = [Client(x=int(coords[idx, 0]), y=int(coords[idx, 1])) for idx in range(1, matrix.shape[0])]
        vehicle_types = [
            VehicleType(
                num_available=1,
                capacity=MAX_VALUE,
                max_distance=MAX_VALUE,
                name="atsp",
            )
        ]
        return ProblemData(
            clients=clients,
            depots=depots,
            vehicle_types=vehicle_types,
            distance_matrices=[matrix],
            duration_matrices=[np.zeros_like(matrix)],
        )

    instance = _full_vrp_instance(problem, td)
    coords = _scaled_int(instance["locs"])
    delivery = _scaled_int(instance["delivery"])
    pickup = _scaled_int(instance["pickup"])
    time_windows = _scaled_time_windows(instance["time_windows"])
    service = _scaled_int(instance["service"])
    capacity = max(1, int(round(float(instance["capacity"]) * SCALING_FACTOR)))
    max_distance = max(1, int(round(float(instance["max_distance"]) * SCALING_FACTOR)))
    distance_matrix = _scaled_int(instance["distance_matrix"])
    duration_matrix = _scaled_int(instance["duration_matrix"])

    depots = [Depot(x=int(coords[0, 0]), y=int(coords[0, 1]))]
    clients = [
        Client(
            x=int(coords[idx, 0]),
            y=int(coords[idx, 1]),
            tw_early=int(time_windows[idx, 0]),
            tw_late=int(time_windows[idx, 1]),
            delivery=int(delivery[idx]),
            pickup=int(pickup[idx]),
            service_duration=int(service[idx]),
        )
        for idx in range(1, coords.shape[0])
    ]
    vehicle_types = [
        VehicleType(
            num_available=max(1, coords.shape[0] - 1),
            capacity=capacity,
            max_distance=max_distance,
            tw_early=int(time_windows[0, 0]),
            tw_late=int(time_windows[0, 1]),
            start_depot=0,
            end_depot=0,
        )
    ]
    return ProblemData(
        clients=clients,
        depots=depots,
        vehicle_types=vehicle_types,
        distance_matrices=[distance_matrix],
        duration_matrices=[duration_matrix],
    )


def action_to_solution(problem: str, data: ProblemData, action: np.ndarray) -> Solution:
    action = canonical_action(problem, action)
    if problem == "atsp":
        if sorted(action.tolist()) != list(range(len(action))):
            raise ValueError("ATSP action is not a permutation")
        zero = int(np.flatnonzero(action == 0)[0])
        rotated = np.roll(action, -zero)
        return Solution(data, [rotated[1:].tolist()])

    zero_positions = np.flatnonzero(action == 0)
    routes = []
    for segment in np.split(action, zero_positions):
        route = segment[segment != 0].tolist()
        if route:
            routes.append(route)
    if not routes or any(not route for route in routes):
        raise ValueError("VRP action could not be split into non-empty routes")
    return Solution(data, routes)


def solution_to_action(problem: str, solution: Solution) -> np.ndarray:
    action: list[int] = []
    for route_index, route in enumerate(solution.routes()):
        if problem == "atsp":
            action.extend(route.visits())
        else:
            if route_index:
                action.append(0)
            action.extend(route.visits())
    if problem == "atsp":
        action = [0] + [node for node in action if node != 0]
        return np.asarray(action, dtype=np.int64)
    return np.asarray(action, dtype=np.int64)


def radar_action_cost(problem: str, td: Any, action: np.ndarray) -> float:
    matrix = td["distance_matrix"].detach().cpu().numpy()
    action = canonical_action(problem, action)
    if problem == "atsp":
        return float(matrix[action, np.roll(action, -1)].sum())
    sequence = np.concatenate(([0], action))
    return float(matrix[sequence, np.roll(sequence, -1)].sum())


def radar_action_feasible(problem: str, td: Any, action: np.ndarray) -> bool:
    values = canonical_action(problem, action)
    if problem == "atsp":
        return sorted(values.tolist()) == list(range(len(values)))

    routes = []
    for segment in np.split(values, np.flatnonzero(values == 0)):
        route = segment[segment != 0].tolist()
        if route:
            routes.append(route)
    num_clients = td["locs"].shape[0] if problem == "rcvrp" else td["locs"].shape[0] - 1
    if sorted(node for route in routes for node in route) != list(range(1, num_clients + 1)):
        return False

    if problem == "rcvrp":
        demand = td["demand"].detach().cpu().numpy()
        capacity = float(td["capacity"])
        return all(demand[np.asarray(route) - 1].sum() <= capacity + 1e-6 for route in routes)

    demand = td["demand_linehaul"].detach().cpu().numpy()
    capacity = float(td["vehicle_capacity"].reshape(-1)[0])
    duration = td["duration_matrix"].detach().cpu().numpy()
    windows = td["time_windows"].detach().cpu().numpy()
    service = td["service_time"].detach().cpu().numpy()
    for route in routes:
        if demand[np.asarray(route) - 1].sum() > capacity + 1e-6:
            return False
        current = 0
        current_time = 0.0
        for node in route:
            arrival = max(current_time + float(duration[current, node]), float(windows[node, 0]))
            if arrival > float(windows[node, 1]) + 1e-6:
                return False
            current_time = arrival + float(service[node])
            current = node
        if current_time + float(duration[current, 0]) > float(windows[0, 1]) + 1e-6:
            return False
    return True


def canonical_action(problem: str, action: np.ndarray) -> np.ndarray:
    values = np.asarray(action, dtype=np.int64)
    values = values[values >= 0]
    max_node = int(values.max()) if len(values) else 0
    lower = 0 if problem == "atsp" else 1
    expected = set(range(lower, max_node + 1))
    seen: set[int] = set()
    kept = []
    for node in values:
        kept.append(int(node))
        if node in expected:
            seen.add(int(node))
        if seen == expected:
            break
    values = np.asarray(kept, dtype=np.int64) if kept else values[:1]
    return values


def pyvrp_cost(solution: Solution) -> float:
    return float(solution.distance()) / SCALING_FACTOR


def build_search(data: ProblemData, seed: int) -> tuple[LocalSearch, CostEvaluator]:
    rng = RandomNumberGenerator(seed)
    neighbours = compute_neighbours(data, NeighbourhoodParams())
    search = LocalSearch(data, rng, neighbours)
    for operator in NODE_OPERATORS:
        search.add_node_operator(operator(data))
    for operator in ROUTE_OPERATORS:
        search.add_route_operator(operator(data))
    evaluator = CostEvaluator(
        load_penalty=LS_PENALTY,
        tw_penalty=LS_PENALTY,
        dist_penalty=LS_PENALTY,
    )
    return search, evaluator


@dataclass
class LSResult:
    action: np.ndarray
    radar_cost: float
    original_cost: float
    pyvrp_cost: float
    feasible: bool
    accepted: bool
    reason: str
    seconds: float


class RADARLocalSearch:
    """Reusable local search context for one instance."""

    def __init__(self, problem: str, td: Any, seed: int = 0) -> None:
        self.problem = problem
        self.td = td
        self.data = instance2data(problem, td)
        self.search, self.evaluator = build_search(self.data, seed)

    def improve(self, action: np.ndarray, *, allow_initial_infeasible: bool = False) -> LSResult:
        started = time.perf_counter()
        original_cost = radar_action_cost(self.problem, self.td, action)
        try:
            solution = action_to_solution(self.problem, self.data, action)
            if not solution.is_feasible() and not allow_initial_infeasible:
                return LSResult(
                    action=np.asarray(action, dtype=np.int64),
                    radar_cost=original_cost,
                    original_cost=original_cost,
                    pyvrp_cost=pyvrp_cost(solution),
                    feasible=False,
                    accepted=False,
                    reason="initial_infeasible",
                    seconds=time.perf_counter() - started,
                )
            improved = self.search(solution, self.evaluator)
            candidate = solution_to_action(self.problem, improved)
            candidate_cost = radar_action_cost(self.problem, self.td, candidate)
            feasible = improved.is_feasible()
            radar_feasible = radar_action_feasible(self.problem, self.td, candidate)
            accepted = feasible and candidate_cost <= original_cost
            reason = "accepted"
            if not feasible:
                reason = "improved_infeasible"
            elif not radar_feasible:
                reason = "radar_infeasible"
            elif candidate_cost > original_cost:
                reason = "radar_cost_worse"
            accepted = accepted and radar_feasible
            return LSResult(
                action=candidate if accepted else np.asarray(action, dtype=np.int64),
                radar_cost=candidate_cost if accepted else original_cost,
                original_cost=original_cost,
                pyvrp_cost=pyvrp_cost(improved),
                feasible=feasible,
                accepted=accepted,
                reason=reason,
                seconds=time.perf_counter() - started,
            )
        except Exception:
            return LSResult(
                action=np.asarray(action, dtype=np.int64),
                radar_cost=original_cost,
                original_cost=original_cost,
                pyvrp_cost=math.inf,
                feasible=False,
                accepted=False,
                reason="exception",
                seconds=time.perf_counter() - started,
            )


def make_vrp_loader(td: Any, batch_size: int, start: int, count: int) -> DataLoader:
    from rl4co.data.dataset import TensorDictDataset

    subset = td[start : start + count].clone()
    return DataLoader(
        TensorDictDataset(subset),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=TensorDictDataset.collate_fn,
    )


def generate_g_routes(
    *,
    runtime: Any,
    start: int,
    count: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    from .bias_experiment import biased_greedy_batch

    loader = make_vrp_loader(runtime.td, batch_size, start, count)
    all_costs = []
    all_routes = []
    for batch in loader:
        distance = batch["distance_matrix"].detach().cpu().numpy()
        zeros = np.zeros_like(distance, dtype=np.float32)
        scales = distance.mean(axis=(1, 2)).astype(np.float32)
        result = biased_greedy_batch(
            runtime,
            batch,
            beta=0.0,
            reduced_cost=zeros,
            reduced_scale=scales,
        )
        all_costs.append(result["costs"].numpy())
        all_routes.append(result["routes"].numpy())
    width = max(route.shape[1] for route in all_routes)
    padded_routes = []
    for route in all_routes:
        padded = np.full((route.shape[0], width), -1, dtype=np.int32)
        padded[:, : route.shape[1]] = route
        padded_routes.append(padded)
    return np.concatenate(all_costs), np.concatenate(padded_routes)
