"""Official greedy and multistart-sampling searches."""

from __future__ import annotations

import gc
import statistics
import time
from typing import Any

import torch
from rl4co.utils.ops import batchify, unbatchify
from rrnco.models.decoding import get_decoding_strategy

from .data import ProblemRuntime

ROUNDS_PER_CACHE_CLEAR = 20
TIMING_ROUNDS_PER_SAMPLE = 5


def release_round(*, collect: bool = True, empty_cache: bool = False) -> None:
    """Break the per-round TensorDict reference cycles.

    Each decode leaves a small cycle of tensordict/output objects alive; without
    an explicit collection they accumulate roughly 3 GiB of device memory per
    round until the card fills up.
    """
    if collect:
        gc.collect()
    if empty_cache:
        # Settle the device before returning blocks to the allocator.
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _as_device(batch: Any, device: torch.device):
    return batch.to(device)


def _reward_per_instance(
    runtime: ProblemRuntime,
    td_reset: Any,
    actions: torch.Tensor,
) -> torch.Tensor:
    td_expanded = batchify(td_reset, runtime.n_start)
    if runtime.env.normalize:
        reward, _ = runtime.env.get_reward(td_expanded, actions)
    else:
        reward = runtime.env.get_reward(td_expanded, actions)
    shaped = unbatchify(reward, (runtime.n_augment, runtime.n_start))
    return shaped.max(dim=-1)[0].max(dim=-1)[0]


@torch.inference_mode()
def official_greedy(runtime: ProblemRuntime, batch_size: int) -> dict[str, Any]:
    device = next(runtime.policy.parameters()).device
    costs = []
    batch_costs = []
    total_seconds = 0.0
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for batch in runtime.loader:
            batch = _as_device(batch, device)
            td_aug = runtime.augmentation(batch.clone())
            td_reset = runtime.env.reset(td_aug)
            started = time.perf_counter()
            out = runtime.policy(
                td_reset,
                runtime.env,
                return_actions=True,
                phase="val",
                calc_reward=False,
                num_starts=runtime.n_start,
                decode_type="multistart_greedy",
            )
            reward = _reward_per_instance(runtime, td_reset, out["actions"])
            seconds = time.perf_counter() - started
            total_seconds += seconds
            negative_cost = reward.float()
            costs.append(negative_cost.cpu())
            batch_costs.append(
                {
                    "batch_size": int(reward.numel()),
                    "mean_cost": float(-negative_cost.mean().item()),
                    "seconds": seconds,
                }
            )
    cost = torch.cat(costs)
    if not torch.isfinite(cost).all():
        raise FloatingPointError("Greedy produced NaN or infinite cost")
    return {
        "mean_cost": float(-cost.mean().item()),
        "seconds": total_seconds,
        "batch_size": batch_size,
        "batches": batch_costs,
    }


@torch.inference_mode()
def sampling_rounds(
    runtime: ProblemRuntime,
    batch: Any,
    rounds: int,
) -> list[torch.Tensor]:
    """Run S on one batch and return per-instance best costs after every round."""
    device = next(runtime.policy.parameters()).device
    batch = _as_device(batch, device)
    best = torch.full((batch.batch_size[0],), -float("inf"), device=device)
    trajectory = []
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for round_index in range(rounds):
            td_aug = runtime.augmentation(batch.clone())
            td_reset = runtime.env.reset(td_aug)
            out = runtime.policy(
                td_reset,
                runtime.env,
                return_actions=True,
                phase="val",
                calc_reward=False,
                num_starts=runtime.n_start,
                decode_type="multistart_sampling",
            )
            current = _reward_per_instance(runtime, td_reset, out["actions"])
            best = torch.maximum(best, current)
            if not torch.isfinite(best).all():
                raise FloatingPointError("Sampling produced NaN or infinite cost")
            trajectory.append(-best.float().cpu())
            del out, td_reset, td_aug
            release_round(
                empty_cache=(round_index + 1) % ROUNDS_PER_CACHE_CLEAR == 0,
            )
    return trajectory


@torch.inference_mode()
def sampling_round_time(runtime: ProblemRuntime, batch: Any) -> float:
    """Time one S round, mirroring the release cadence of the real loop.

    The real loop collects every round and empties the cache every
    ROUNDS_PER_CACHE_CLEAR rounds, so timing a batch of rounds and dividing is
    the only way the measured round matches what the search actually pays.
    """
    rounds = TIMING_ROUNDS_PER_SAMPLE
    device = next(runtime.policy.parameters()).device
    batch = _as_device(batch, device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    try:
        trajectory = sampling_rounds(runtime, batch, rounds)
        del trajectory
        torch.cuda.synchronize(device)
        return (time.perf_counter() - started) / rounds
    finally:
        release_round(empty_cache=True)


@torch.inference_mode()
def encode_batch_once(runtime: ProblemRuntime, batch: Any) -> dict[str, Any]:
    """Augment, reset and encode a batch once, returning the reusable decoder cache.

    This mirrors what EAS does per batch: the encoder is paid a single time and
    every later round only re-decodes. Kept separate from the decode loop so the
    encoding cost can be measured and charged to the round budget.
    """
    device = next(runtime.policy.parameters()).device
    batch = _as_device(batch, device)
    td_aug = runtime.augmentation(batch.clone())
    td_reset = runtime.env.reset(td_aug)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        embeddings = runtime.policy.encoder(td_reset, phase="val")
        cached = runtime.policy.decoder._precompute_cache(embeddings)
    return {"td_reset": td_reset, "cached": cached}


@torch.inference_mode()
def decode_with_shared_cache(
    runtime: ProblemRuntime,
    encoded: dict[str, Any],
) -> torch.Tensor:
    """One multistart-sampling decode round that reuses an existing encoder cache.

    Mirrors RRNetPolicy.forward but feeds the precomputed decoder cache instead
    of re-running the encoder, then scores the returned actions.
    """
    policy = runtime.policy
    decoder = policy.decoder
    td_reset = encoded["td_reset"].clone()
    device = next(policy.parameters()).device
    # The cache was produced under autocast, so decoding must use the same
    # precision context or the projections hit a dtype mismatch.
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        strategy = get_decoding_strategy(
            "multistart_sampling",
            temperature=policy.temperature,
            tanh_clipping=policy.tanh_clipping,
            mask_logits=policy.mask_logits,
            store_all_logp=False,
            num_starts=runtime.n_start,
        )
        td, env, num_starts = strategy.pre_decoder_hook(td_reset, runtime.env)
        step = 0
        while not td["done"].all():
            logits, mask = decoder(td, encoded["cached"], num_starts)
            td = strategy.step(logits, mask, td)
            td = env.step(td)["next"]
            step += 1
            if step > 1_000_000:
                raise RuntimeError("cached decode did not terminate")
        _, actions, _, _ = strategy.post_decoder_hook(td, env)
        return _reward_per_instance(runtime, encoded["td_reset"], actions)


@torch.inference_mode()
def sampling_rounds_cached(
    runtime: ProblemRuntime,
    batch: Any,
    rounds: int,
) -> list[torch.Tensor]:
    """S with one encoding per batch, then only decode+sample on every round."""
    device = next(runtime.policy.parameters()).device
    encoded = encode_batch_once(runtime, batch)
    # td_reset is already augmented, so its batch is instances * n_augment;
    # the per-instance score is unbatchified back to the original batch size.
    instances = encoded["td_reset"].batch_size[0] // runtime.n_augment
    best = torch.full((instances,), -float("inf"), device=device)
    trajectory: list[torch.Tensor] = []
    for round_index in range(rounds):
        current = decode_with_shared_cache(runtime, encoded)
        best = torch.maximum(best, current)
        if not torch.isfinite(best).all():
            raise FloatingPointError("Cached sampling produced NaN or infinite cost")
        trajectory.append(-best.float().cpu())
        release_round(empty_cache=(round_index + 1) % ROUNDS_PER_CACHE_CLEAR == 0)
    del encoded
    release_round(empty_cache=True)
    return trajectory


@torch.inference_mode()
def cached_round_times(
    runtime: ProblemRuntime,
    batch: Any,
    repeats: int,
) -> dict[str, Any]:
    """Time cached-S: one encoding, then per-round decode only."""
    device = next(runtime.policy.parameters()).device
    epochs: list[float] = []
    iterations: list[float] = []
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    encoded = encode_batch_once(runtime, batch)
    torch.cuda.synchronize(device)
    epochs.append(time.perf_counter() - started)
    try:
        decode_with_shared_cache(runtime, encoded)
        torch.cuda.synchronize(device)
        for _ in range(repeats):
            round_started = time.perf_counter()
            decode_with_shared_cache(runtime, encoded)
            torch.cuda.synchronize(device)
            iterations.append(time.perf_counter() - round_started)
    finally:
        del encoded
        release_round(empty_cache=True)
    return {
        "round_seconds": iterations,
        "median_round_seconds": statistics.median(iterations),
        "encoding_seconds": epochs[0],
    }
