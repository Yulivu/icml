"""Thin bridge from RL4CO EAS to the RADAR RRNet encoder/decoder interface."""

from __future__ import annotations

import copy
import gc
import math
import statistics
import time
from functools import partial
from typing import Any

import torch
from rl4co.data.dataset import TensorDictDataset
from rl4co.models.zoo.eas import EASEmb, EASLay
from rl4co.models.zoo.eas.decoder import forward_eas
from rl4co.models.zoo.eas.nn import EASLayerNet
from rl4co.utils.decoding import get_log_likelihood
from rl4co.utils.ops import gather_by_index, unbatchify

from .bias import attach_reduced_cost
from .data import ProblemRuntime
from .search import ROUNDS_PER_CACHE_CLEAR, release_round


class EASDiverged(RuntimeError):
    """EAS adapted parameters went non-finite before the round budget ran out.

    This is a property of EAS itself, not of the harness: continuing to optimize
    one batch's adapted weights drives them unbounded. The incumbent solutions
    found so far stay valid, so the caller keeps them and records where the
    search stopped instead of discarding the batch.
    """

    def __init__(self, iteration: int, kept: list[torch.Tensor]) -> None:
        super().__init__(f"EAS diverged at iteration {iteration}")
        self.iteration = iteration
        self.kept = kept


def forward_pointer_attn_eas_lay_rrnet(
    self,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    logit_key: torch.Tensor,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    """Apply EAS-Lay at the same pointer-attention point as RRNet."""
    heads = self._inner_mha(query, key, value, mask)
    eas_layer = getattr(self, "eas_layer", None)
    if eas_layer is not None:
        heads = heads + eas_layer(heads)
    glimpse = heads + query
    glimpse = self.ffn(glimpse) + glimpse
    logits = torch.bmm(glimpse, logit_key.squeeze(-2).transpose(-2, -1)).squeeze(-2) / math.sqrt(
        glimpse.size(-1)
    )
    if self.check_nan:
        assert not torch.isnan(logits).any(), "Logits contain NaNs"
    return logits


class RadarEASRunner:
    """Run official EASEmb/EASLay around RADAR's RRNet cache layout."""

    def __init__(
        self,
        *,
        kind: str,
        runtime: ProblemRuntime,
        template_batch: Any | None = None,
        reduced_cost: Any | None = None,
        reduced_scale: Any | None = None,
    ) -> None:
        if kind not in {"E1", "E2"}:
            raise ValueError(kind)
        if (reduced_cost is None) != (reduced_scale is None):
            raise ValueError("reduced_cost and reduced_scale must be provided together")
        self.kind = kind
        self.runtime = runtime
        self.reduced_cost = reduced_cost
        self.reduced_scale = reduced_scale
        self.search_cls = EASEmb if kind == "E1" else EASLay
        if template_batch is None:
            template_batch = next(iter(runtime.loader))
        dataset = TensorDictDataset(template_batch[:1].clone())
        self.search = self.search_cls(
            env=runtime.env,
            policy=runtime.policy,
            dataset=dataset,
            batch_size=int(template_batch.batch_size[0]),
            max_iters=1,
            augment_size=runtime.n_augment,
            augment_dihedral=True,
            num_parallel_runs=1,
            baseline="multistart",
        )
        self.original_policy_state = copy.deepcopy(runtime.policy.state_dict())

    def _reset_policy(self) -> None:
        self.runtime.policy.load_state_dict(self.original_policy_state)
        for parameter in self.runtime.policy.parameters():
            parameter.requires_grad_(False)
        self.runtime.policy.eval()

    def prepare_batch(self, batch: Any) -> dict[str, Any]:
        """Encode the batch once and build the adapted parameters and optimizer."""
        self._reset_policy()
        device = next(self.runtime.policy.parameters()).device
        batch = batch.to(device)
        batch_size = int(batch.batch_size[0])
        td_aug = self.runtime.augmentation(batch.clone())
        td_init = self.runtime.env.reset(td_aug)
        if self.reduced_cost is not None:
            attach_reduced_cost(td_init, self.reduced_cost, self.reduced_scale)
        encoder = self.runtime.policy.encoder
        decoder = self.runtime.policy.decoder
        embeddings = encoder(td_init, phase="val")
        cached_embeds = decoder._precompute_cache(embeddings)

        pointer = decoder.pointer
        original_pointer_forward = pointer.forward
        optimizer_parameters: list[torch.nn.Parameter] = []
        if self.kind == "E2":
            eas_layer = EASLayerNet(int(td_init.batch_size[0]), decoder.embed_dim).to(device)
            pointer.eas_layer = partial(eas_layer, pointer)
            pointer.forward = partial(forward_pointer_attn_eas_lay_rrnet, pointer)
            optimizer_parameters.extend(eas_layer.parameters())
        else:
            dtype = next(self.runtime.policy.parameters()).dtype
            for key in self.search.hparams.eas_emb_cache_keys:
                embedding = torch.nn.Parameter(getattr(cached_embeds, key).to(dtype))
                setattr(cached_embeds, key, embedding)
                optimizer_parameters.append(embedding)

        decoder.forward_eas = partial(forward_eas, decoder)
        for attr in ("temperature", "tanh_clipping", "mask_logits"):
            if hasattr(self.runtime.policy, attr):
                setattr(decoder, attr, getattr(self.runtime.policy, attr))

        optimizer_kwargs = dict(self.search.hparams.optimizer_kwargs)
        optimizer = torch.optim.Adam(optimizer_parameters, **optimizer_kwargs)
        best_solutions = torch.zeros(
            batch_size,
            self.runtime.env.reset(batch[:1].clone())["action_mask"].shape[-1] * 2,
            dtype=torch.long,
            device=device,
        )
        return {
            "state": {
                "td_init": td_init,
                "cached_embeds": cached_embeds,
                "optimizer": optimizer,
                "best_solutions": best_solutions,
                "pointer": pointer,
                "decoder": decoder,
                "original_pointer_forward": original_pointer_forward,
                "batch_size": batch_size,
                "iteration": 0,
            }
        }

    def step(self, state: dict[str, Any]) -> torch.Tensor:
        """Run one EAS iteration and return the best per-instance cost so far."""
        td_init = state["td_init"]
        cached_embeds = state["cached_embeds"]
        optimizer = state["optimizer"]
        best_solutions = state["best_solutions"]
        decoder = state["decoder"]
        batch_size = state["batch_size"]
        iteration = state["iteration"]

        n_aug = self.runtime.n_augment
        n_start = self.runtime.n_start
        n_runs = 1
        group_size = n_start + 1

        best_solutions_expanded = best_solutions.repeat(n_aug, 1).repeat(n_runs, 1)
        logprobs, actions, td_out, reward = decoder.forward_eas(
            td_init.clone(),
            cached_embeds=cached_embeds,
            best_solutions=best_solutions_expanded,
            iter_count=iteration,
            env=self.runtime.env,
            decode_type="multistart_sampling",
            num_starts=n_start,
        )
        if isinstance(reward, tuple):
            reward = reward[0]
        log_likelihood = get_log_likelihood(logprobs, actions, td_out.get("mask", None))
        log_likelihood = unbatchify(
            log_likelihood,
            (n_runs * batch_size, n_aug, group_size),
        ).reshape(batch_size, n_aug, group_size)
        reward = unbatchify(
            reward,
            (n_runs * batch_size, n_aug, group_size),
        ).reshape(batch_size, n_aug, group_size)
        actions = unbatchify(
            actions,
            (n_runs * batch_size, n_aug, group_size),
        ).reshape(batch_size, n_aug, group_size, -1)

        group_reward = reward[..., :-1]
        baseline = group_reward.mean(dim=-1, keepdim=True)
        advantage = group_reward - baseline
        loss_rl = -(advantage * log_likelihood[..., :-1]).mean()
        loss_il = -log_likelihood[..., -1].mean()
        loss = loss_rl + self.search.hparams.eas_lambda * loss_il
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        max_reward = reward.max(dim=2)[0].max(dim=1)[0]
        reward_group = reward.reshape(batch_size, -1)
        _, top_indices = torch.topk(reward_group, k=1, dim=1)
        solutions = actions.reshape(batch_size, n_aug * group_size, -1)
        best_solutions_iter = gather_by_index(solutions, top_indices, dim=1)
        best_solutions[:, : best_solutions_iter.shape[1]] = best_solutions_iter
        if not torch.isfinite(max_reward).all():
            raise FloatingPointError("EAS produced NaN or infinite reward")
        state["iteration"] = iteration + 1
        del logprobs, actions, td_out, reward, loss
        release_round(
            empty_cache=(iteration + 1) % ROUNDS_PER_CACHE_CLEAR == 0,
        )
        return -max_reward.float().cpu()

    @staticmethod
    def release(state: dict[str, Any]) -> None:
        pointer = state.get("pointer")
        decoder = state.get("decoder")
        original_forward = state.get("original_pointer_forward")
        if pointer is not None and original_forward is not None:
            pointer.forward = original_forward
        if pointer is not None and hasattr(pointer, "eas_layer"):
            delattr(pointer, "eas_layer")
        if decoder is not None and hasattr(decoder, "forward_eas"):
            delattr(decoder, "forward_eas")

    def run_batch_details(self, batch: Any, rounds: int) -> dict[str, Any]:
        """Run one batch and retain the final incumbent routes."""

        if rounds < 1:
            raise ValueError("EAS rounds must be positive")
        state = self.prepare_batch(batch)["state"]
        trajectory: list[torch.Tensor] = []
        try:
            for iteration in range(rounds):
                try:
                    trajectory.append(self.step(state))
                except (AssertionError, FloatingPointError) as exc:
                    raise EASDiverged(iteration, trajectory) from exc
            return {
                "trajectory": trajectory,
                "routes": state["best_solutions"].detach().long().cpu(),
            }
        finally:
            self.release(state)
            self._reset_policy()

    def run_batch(self, batch: Any, rounds: int) -> list[torch.Tensor]:
        return self.run_batch_details(batch, rounds)["trajectory"]


def eas_iteration_times(
    *,
    kind: str,
    runtime: ProblemRuntime,
    batch: Any,
    repeats: int,
) -> dict[str, Any]:
    """Time EAS iterations with the one-off encoding excluded.

    Encoding and augmentation are paid once per batch in the real search and then
    amortized over ~200 iterations, so charging them to every timed iteration
    would understate the number of iterations this group can afford.
    """
    device = next(runtime.policy.parameters()).device
    runner = RadarEASRunner(kind=kind, runtime=runtime, template_batch=batch)
    encoder_started = time.perf_counter()
    state = runner.prepare_batch(batch)["state"]
    torch.cuda.synchronize(device)
    encoder_seconds = time.perf_counter() - encoder_started
    iterations: list[float] = []
    try:
        runner.step(state)
        torch.cuda.synchronize(device)
        for _ in range(repeats):
            started = time.perf_counter()
            runner.step(state)
            torch.cuda.synchronize(device)
            iterations.append(time.perf_counter() - started)
    finally:
        runner.release(state)
        del state
        gc.collect()
        torch.cuda.empty_cache()
    return {
        "iteration_seconds": iterations,
        "median_iteration_seconds": statistics.median(iterations),
        "encoding_seconds": encoder_seconds,
    }
