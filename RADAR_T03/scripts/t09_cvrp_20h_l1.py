#!/usr/bin/env python3
"""Run the old CVRP L1 settings while retaining all checkpoints."""

from __future__ import annotations

import t09_grpo_cvrp_l1 as old_l1


original_config = old_l1.GRPOConfig


def retained_checkpoints_config(*args, **kwargs):
    kwargs["save_total_limit"] = None
    kwargs["temperature"] = 0.9
    return original_config(*args, **kwargs)


old_l1.GRPOConfig = retained_checkpoints_config


if __name__ == "__main__":
    old_l1.main()
