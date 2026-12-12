from __future__ import annotations

import numpy as np
import torch

from radar_t03.bias import (
    attach_reduced_cost,
    decoder_logit_bias,
    gather_current_reduced_cost,
    reduced_cost_batch,
    reduced_costs,
)
from radar_t03.bias_experiment import _concatenate_routes


def test_reduced_costs_are_nonnegative() -> None:
    costs = np.array(
        [
            [4.0, 1.0, 3.0],
            [2.0, 0.0, 5.0],
            [3.0, 2.0, 2.0],
        ]
    )
    reduced, negative_count, max_negative = reduced_costs(costs)
    assert reduced.shape == costs.shape
    assert np.isfinite(reduced).all()
    assert reduced.min() >= 0.0
    assert negative_count >= 0
    assert max_negative >= 0.0


def test_reduced_cost_batch_shape_and_scale() -> None:
    distances = np.stack(
        [
            np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]]),
            np.array([[0.0, 2.0, 3.0], [2.0, 0.0, 2.0], [3.0, 2.0, 0.0]]),
        ]
    )
    reduced, negative_counts, max_negatives = reduced_cost_batch(distances)
    assert reduced.shape == distances.shape
    assert negative_counts.shape == (2,)
    assert max_negatives.shape == (2,)


def test_gather_current_reduced_cost_for_flat_batch() -> None:
    reduced = torch.arange(18, dtype=torch.float32).reshape(2, 3, 3)
    td = {"reduced_cost": reduced, "current_node": torch.tensor([1, 2])}
    gathered = gather_current_reduced_cost(td)
    assert torch.equal(gathered, reduced[torch.arange(2), torch.tensor([1, 2])])


def test_decoder_bias_adds_requested_amount() -> None:
    class Decoder:
        def forward(self, td, cached, num_starts=0):
            del cached, num_starts
            return torch.zeros(2, 3), torch.ones(2, 3, dtype=torch.bool)

    td = {
        "reduced_cost": torch.tensor(
            [
                [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],
                [[0.0, 2.0, 4.0], [6.0, 8.0, 10.0], [12.0, 14.0, 16.0]],
            ]
        ),
        "current_node": torch.tensor([1, 2]),
        "reduced_cost_scale": torch.tensor([2.0, 4.0]),
    }
    decoder = Decoder()
    with decoder_logit_bias(decoder, beta=2.0):
        logits, _ = decoder.forward(td, None)
    expected = torch.tensor(
        [
            [-3.0, -4.0, -5.0],
            [-6.0, -7.0, -8.0],
        ]
    )
    assert torch.allclose(logits, expected)
    assert decoder.forward.__func__ is Decoder.forward


def test_attach_reduced_cost_matches_augmented_batch() -> None:
    from tensordict import TensorDict

    td = TensorDict({"distance_matrix": torch.zeros(4, 3, 3)}, batch_size=[4])
    reduced = np.arange(18, dtype=np.float32).reshape(2, 3, 3)
    attach_reduced_cost(td, reduced, np.array([1.0, 2.0], dtype=np.float32))
    assert td.batch_size == torch.Size([4])
    assert td["reduced_cost"].shape == (4, 3, 3)
    assert td["reduced_cost_scale"].shape == (4,)


def test_variable_route_lengths_are_padded_with_minus_one() -> None:
    routes = [
        np.array([[0, 1, 2], [0, 2, 1]], dtype=np.int32),
        np.array([[0, 1, 2, 3]], dtype=np.int32),
    ]
    concatenated = _concatenate_routes(routes)
    assert concatenated.shape == (3, 4)
    assert concatenated[0, -1] == -1
    assert concatenated[2, -1] == 3
