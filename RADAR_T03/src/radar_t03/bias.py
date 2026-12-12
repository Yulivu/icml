"""Reduced-cost potentials and decoder logit bias for T04."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
from rl4co.utils.ops import batchify


def hungarian_duals(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return row and column duals for a square assignment problem.

    This is the shortest augmenting-path Hungarian algorithm with potentials.
    The matrix is modified on a copy: its diagonal is made prohibitively
    expensive, as required by the T04 taskbook.
    """

    costs = np.asarray(cost_matrix, dtype=np.float64)
    if costs.ndim != 2 or costs.shape[0] != costs.shape[1]:
        raise ValueError(f"expected a square matrix, got {costs.shape}")
    if not np.isfinite(costs).all():
        raise ValueError("cost matrix contains non-finite values")

    costs = costs.copy()
    diagonal_penalty = max(float(np.max(np.abs(costs))) * 1_000_000.0, 1.0)
    np.fill_diagonal(costs, diagonal_penalty)

    n = costs.shape[0]
    row_dual = [0.0] * (n + 1)
    col_dual = [0.0] * (n + 1)
    row_for_col = [0] * (n + 1)
    previous_col = [0] * (n + 1)
    infinity = float("inf")

    for row in range(1, n + 1):
        row_for_col[0] = row
        current_col = 0
        minimum = [infinity] * (n + 1)
        used = [False] * (n + 1)

        while True:
            used[current_col] = True
            current_row = row_for_col[current_col]
            delta = infinity
            next_col = 0
            for col in range(1, n + 1):
                if used[col]:
                    continue
                reduced = float(costs[current_row - 1, col - 1]) - row_dual[current_row] - col_dual[col]
                if reduced < minimum[col]:
                    minimum[col] = reduced
                    previous_col[col] = current_col
                if minimum[col] < delta:
                    delta = minimum[col]
                    next_col = col

            for col in range(n + 1):
                if used[col]:
                    row_dual[row_for_col[col]] += delta
                    col_dual[col] -= delta
                else:
                    minimum[col] -= delta

            current_col = next_col
            if row_for_col[current_col] == 0:
                break

        while True:
            next_col = previous_col[current_col]
            row_for_col[current_col] = row_for_col[next_col]
            current_col = next_col
            if current_col == 0:
                break

    return np.asarray(row_dual[1:]), np.asarray(col_dual[1:])


def reduced_costs(cost_matrix: np.ndarray) -> tuple[np.ndarray, int, float]:
    """Return non-negative reduced costs and diagnostics before clipping."""

    original = np.asarray(cost_matrix, dtype=np.float64)
    row_dual, col_dual = hungarian_duals(original)
    raw = original - row_dual[:, None] - col_dual[None, :]
    tolerance = 1e-7 * max(1.0, float(np.max(np.abs(original))))
    negative_mask = raw < -tolerance
    negative_count = int(negative_mask.sum())
    max_negative = float((-raw[negative_mask]).max()) if negative_count else 0.0
    return np.maximum(raw, 0.0).astype(np.float32), negative_count, max_negative


def reduced_cost_batch(
    distance_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute reduced costs for a batch of square distance matrices."""

    distances = np.asarray(distance_matrix, dtype=np.float64)
    if distances.ndim != 3 or distances.shape[1] != distances.shape[2]:
        raise ValueError(f"expected [batch, n, n] distances, got {distances.shape}")

    reduced = np.empty(distances.shape, dtype=np.float32)
    negative_counts = np.zeros(distances.shape[0], dtype=np.int64)
    max_negatives = np.zeros(distances.shape[0], dtype=np.float64)
    for index, matrix in enumerate(distances):
        reduced[index], negative_counts[index], max_negatives[index] = reduced_costs(matrix)
    scale = distances.mean(axis=(1, 2)).astype(np.float32)
    if np.any(scale <= 0):
        raise ValueError("distance matrix has non-positive mean edge cost")
    return reduced, negative_counts, max_negatives


def attach_reduced_cost(
    td: Any,
    reduced: np.ndarray | torch.Tensor,
    scale: np.ndarray | torch.Tensor,
) -> Any:
    """Attach reduced-cost tensors to a TensorDict before decoding."""

    device = td.device
    reduced_tensor = torch.as_tensor(reduced, dtype=torch.float32, device=device)
    scale_tensor = torch.as_tensor(scale, dtype=torch.float32, device=device)
    target_batch = int(td.batch_size[0])
    source_batch = int(reduced_tensor.shape[0])
    if target_batch != source_batch:
        if target_batch % source_batch != 0:
            raise ValueError(f"incompatible batch sizes: td={target_batch}, reduced={source_batch}")
        repeats = target_batch // source_batch
        reduced_tensor = batchify(reduced_tensor, repeats)
        scale_tensor = batchify(scale_tensor, repeats)
    td.set("reduced_cost", reduced_tensor)
    td.set("reduced_cost_scale", scale_tensor)
    return td


def gather_current_reduced_cost(td: Any) -> torch.Tensor:
    """Select the reduced-cost row for every current decoding state."""

    reduced = td["reduced_cost"]
    current = td["current_node"].long()
    if current.ndim == reduced.ndim - 2:
        current = current.unsqueeze(-1)
    if current.shape[:-1] != reduced.shape[:-2]:
        raise ValueError(
            f"current-node shape {tuple(current.shape)} does not match "
            f"reduced-cost shape {tuple(reduced.shape)}"
        )
    index = current.unsqueeze(-1).expand(*current.shape, reduced.shape[-1])
    return torch.gather(reduced, -2, index).squeeze(-2)


@contextmanager
def decoder_logit_bias(decoder: Any, beta: float) -> Iterator[None]:
    """Add ``-beta * reduced_cost / mean_edge_cost`` to decoder logits."""

    if beta < 0:
        raise ValueError("beta must be non-negative")
    if beta == 0:
        yield
        return

    original_forward = decoder.forward

    def biased_forward(td: Any, cached: Any, num_starts: int = 0):
        logits, mask = original_forward(td, cached, num_starts)
        row_reduced = gather_current_reduced_cost(td)
        scale = td["reduced_cost_scale"]
        while scale.ndim < row_reduced.ndim:
            scale = scale.unsqueeze(-1)
        logits = logits + (-beta) * row_reduced / scale
        return logits, mask

    decoder.forward = biased_forward
    try:
        yield
    finally:
        decoder.forward = original_forward
