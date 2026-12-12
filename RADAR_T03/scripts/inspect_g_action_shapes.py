#!/usr/bin/env python3
"""Print policy action shapes for route export development."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from rl4co.utils.ops import unbatchify

from radar_t03.data import load_runtime, problem_specs
from radar_t03.search import _reward_per_instance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--problem", default="atsp")
    args = parser.parse_args()

    torch.cuda.set_device(0)
    spec = problem_specs(args.data_root)[args.problem]
    runtime = load_runtime(spec, batch_size=4, device=torch.device("cuda"))
    batch = next(iter(runtime.loader)).to("cuda")
    td_aug = runtime.augmentation(batch.clone())
    td_reset = runtime.env.reset(td_aug)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = runtime.policy(
            td_reset,
            runtime.env,
            return_actions=True,
            phase="val",
            calc_reward=False,
            num_starts=runtime.n_start,
            decode_type="multistart_greedy",
        )
    print("input_batch", tuple(batch.batch_size))
    print("augmented_batch", tuple(td_aug.batch_size))
    print("reset_batch", tuple(td_reset.batch_size))
    print("actions", tuple(out["actions"].shape))
    print("n_augment", runtime.n_augment, "n_start", runtime.n_start)
    shaped_actions = unbatchify(
        out["actions"],
        (runtime.n_augment, runtime.n_start),
    )
    print("unbatchified_actions", tuple(shaped_actions.shape))
    print("costs", tuple(_reward_per_instance(runtime, td_reset, out["actions"]).shape))


if __name__ == "__main__":
    main()
