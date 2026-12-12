"""Problem loading and model construction for RADAR T03."""

from __future__ import annotations

# ruff: noqa: E402, I001

from dataclasses import dataclass
from pathlib import Path

from .runtime import RRNCO, patch_runtime

patch_runtime()

import torch
from rl4co.data.dataset import TensorDictDataset
from rl4co.data.utils import load_npz_to_tensordict
from torch.utils.data import DataLoader

from rrnco.envs.atsp import ATSPEnv
from rrnco.envs.rcvrp import RCVRPEnv
from rrnco.envs.rmtvrp import RMTVRPEnv
from rrnco.models import RRNet
from rrnco.models.utils.transforms import StateAugmentation


@dataclass(frozen=True)
class ProblemSpec:
    name: str
    reference_cost: float
    expected_gap_percent: float
    checkpoint: Path
    data_path: Path


@dataclass
class ProblemRuntime:
    spec: ProblemSpec
    td: object
    loader: DataLoader
    env: object
    policy: object
    augmentation: StateAugmentation
    n_augment: int
    n_start: int


def problem_specs(data_root: Path) -> dict[str, ProblemSpec]:
    checkpoint_root = RRNCO / "checkpoints" / "radar"
    return {
        "atsp": ProblemSpec(
            name="atsp",
            reference_cost=38.387,
            expected_gap_percent=0.74,
            checkpoint=checkpoint_root / "atsp" / "epoch_199.ckpt",
            data_path=data_root / "test_data" / "atsp" / "atsp_n100_seed3333_in_distribution.npz",
        ),
        "rcvrp": ProblemSpec(
            name="rcvrp",
            reference_cost=69.739,
            expected_gap_percent=2.61,
            checkpoint=checkpoint_root / "rcvrp" / "epoch_199.ckpt",
            data_path=data_root / "test_data" / "rcvrp" / "rcvrp_n100_seed3333_in_distribution.npz",
        ),
        "rcvrptw": ProblemSpec(
            name="rcvrptw",
            reference_cost=118.056,
            expected_gap_percent=2.71,
            checkpoint=checkpoint_root / "rcvrptw" / "epoch_199.ckpt",
            data_path=data_root / "test_data" / "rcvrptw" / "rcvrptw_n100_seed3333_in_distribution.npz",
        ),
    }


def make_env(problem: str) -> object:
    generator_params = {"num_loc": 100}
    if problem == "atsp":
        return ATSPEnv(check_solution=False, generator_params=generator_params)
    if problem == "rcvrp":
        return RCVRPEnv(check_solution=False, generator_params=generator_params)
    if problem == "rcvrptw":
        return RMTVRPEnv(check_solution=False, generator_params=generator_params)
    raise ValueError(f"Unsupported problem: {problem}")


def load_runtime(spec: ProblemSpec, *, batch_size: int, device: torch.device) -> ProblemRuntime:
    if not spec.data_path.exists():
        raise FileNotFoundError(spec.data_path)
    if not spec.checkpoint.exists():
        raise FileNotFoundError(spec.checkpoint)

    td = load_npz_to_tensordict(str(spec.data_path))
    if spec.name == "rcvrp":
        td["demand"] = td["demand"] / td["capacity"].unsqueeze(-1)
        td["capacity"] = torch.ones_like(td["capacity"])

    env = make_env(spec.name)
    dataset = TensorDictDataset(td.clone())
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=TensorDictDataset.collate_fn,
    )
    model = RRNet.load_from_checkpoint(
        str(spec.checkpoint),
        map_location="cpu",
        strict=False,
        load_baseline=False,
        weights_only=False,
    )
    policy = model.policy.to(device).eval()
    augmentation = StateAugmentation(
        num_augment=8,
        augment_fn="dihedral8",
        no_aug_coords=False,
    )
    num_starts = 101 if spec.name == "rcvrp" else 100
    return ProblemRuntime(
        spec=spec,
        td=td,
        loader=loader,
        env=env,
        policy=policy,
        augmentation=augmentation,
        n_augment=8,
        n_start=num_starts,
    )
