#!/usr/bin/env python3
"""T05 preflight, gated execution, provenance, and finalization."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

from radar_t03.t05 import (
    finalize_t05,
    run_t05b,
    run_t05c,
    run_t05d,
    run_t05e,
)

RELEASE_TAG = "radar-t04-20261204-v1"
RELEASE_ASSET = "RADAR_T04_final_20261204.tar.gz"
RELEASE_SIZE = 18_096_118
RELEASE_COMMIT = "df42199ef7f3a53f9c40521da319cdeaf53a9adf"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def require_gpu1() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("GPU stages require CUDA_VISIBLE_DEVICES=1")


def run_preflight(
    *,
    data_root: Path,
    run_dir: Path,
    allow_no_cuda: bool,
) -> dict[str, Any]:
    import torch

    from radar_t03.data import problem_specs
    from radar_t03.runtime import RRNCO

    checks: dict[str, Any] = {}
    failures = []
    expected_versions = {
        "torch": "2.7.0+cu128",
        "rl4co": "0.6.0",
        "torchrl": "0.8.0",
        "tensordict": "0.8.1",
        "lightning": "2.6.6",
        "lap": "0.5.12",
    }
    for package, expected in expected_versions.items():
        observed = _package_version(package)
        ok = observed == expected
        checks[package] = {"expected": expected, "observed": observed, "ok": ok}
        if not ok:
            failures.append(f"package mismatch: {package}")

    cuda_ok = torch.cuda.is_available()
    checks["cuda"] = {
        "available": cuda_ok,
        "runtime": torch.version.cuda,
        "device_count": torch.cuda.device_count() if cuda_ok else 0,
    }
    if not cuda_ok and not allow_no_cuda:
        failures.append("CUDA is not available")

    specs = {}
    for problem, spec in problem_specs(data_root).items():
        data_ok = spec.data_path.is_file()
        checkpoint_ok = spec.checkpoint.is_file()
        specs[problem] = {
            "data": str(spec.data_path),
            "data_ok": data_ok,
            "checkpoint": str(spec.checkpoint),
            "checkpoint_ok": checkpoint_ok,
        }
        if not data_ok:
            failures.append(f"missing data: {problem}")
        if not checkpoint_ok:
            failures.append(f"missing checkpoint: {problem}")
    checks["problems"] = specs

    try:
        commit = subprocess.check_output(
            ["git", "-C", str(RRNCO.parent), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    checks["radar_commit"] = {
        "expected": "a259579cd1cb34c786942defd24a36004aa301a6",
        "observed": commit,
        "ok": commit == "a259579cd1cb34c786942defd24a36004aa301a6",
    }
    if not checks["radar_commit"]["ok"]:
        failures.append("RADAR vendor commit mismatch")

    payload = {
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "checks": checks,
    }
    _write_json(run_dir / "t05_preflight.json", payload)
    return payload


def run_provenance(*, run_dir: Path) -> dict[str, Any]:
    def fetch(url: str) -> Any:
        request = urllib.request.Request(url, headers={"User-Agent": "radar-t05-audit"})
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)

    release = fetch(f"https://api.github.com/repos/Yulivu/icml/releases/tags/{RELEASE_TAG}")
    commit = fetch(f"https://api.github.com/repos/Yulivu/icml/commits/{RELEASE_COMMIT}")
    asset = next((item for item in release["assets"] if item["name"] == RELEASE_ASSET), None)
    verification = commit["commit"]["verification"]
    checks = {
        "release_not_draft": not release["draft"],
        "release_not_prerelease": not release["prerelease"],
        "asset_present": asset is not None,
        "asset_uploaded": bool(asset and asset["state"] == "uploaded"),
        "asset_size_matches": bool(asset and asset["size"] == RELEASE_SIZE),
        "commit_signature_present": bool(verification.get("signature")),
        "commit_verified": bool(verification.get("verified")),
    }
    payload = {
        "status": "pass" if all(checks.values()) else "pending",
        "release_tag": RELEASE_TAG,
        "release_commit": RELEASE_COMMIT,
        "asset": {
            "name": asset["name"] if asset else RELEASE_ASSET,
            "state": asset["state"] if asset else None,
            "size": asset["size"] if asset else None,
            "digest": asset.get("digest") if asset else None,
            "download_url": asset["browser_download_url"] if asset else None,
        },
        "verification": verification,
        "checks": checks,
    }
    _write_json(run_dir / "t05a_results.json", payload)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    preflight = subparsers.add_parser("preflight")
    preflight.add_argument("--data-root", type=Path, required=True)
    preflight.add_argument("--run-dir", type=Path, required=True)
    preflight.add_argument("--allow-no-cuda", action="store_true")

    provenance = subparsers.add_parser("provenance")
    provenance.add_argument("--run-dir", type=Path, required=True)

    t05b = subparsers.add_parser("t05b")
    t05b.add_argument("--t04-ood-root", type=Path, required=True)
    t05b.add_argument("--run-dir", type=Path, required=True)

    for stage in ("t05c", "t05d", "t05e"):
        command = subparsers.add_parser(stage)
        command.add_argument("--data-root", type=Path, required=True)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--device-index", type=int, default=0)
        command.add_argument("--seed", type=int, default=1)
        if stage != "t05c":
            command.add_argument("--problems", nargs="+")

    finalize = subparsers.add_parser("finalize")
    finalize.add_argument("--run-dir", type=Path, required=True)

    all_parser = subparsers.add_parser("all")
    all_parser.add_argument("--data-root", type=Path, required=True)
    all_parser.add_argument("--run-dir", type=Path, required=True)
    all_parser.add_argument("--t04-ood-root", type=Path, required=True)
    all_parser.add_argument("--device-index", type=int, default=0)
    all_parser.add_argument("--seed", type=int, default=1)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "preflight":
        payload = run_preflight(
            data_root=args.data_root,
            run_dir=args.run_dir,
            allow_no_cuda=args.allow_no_cuda,
        )
    elif args.command == "provenance":
        payload = run_provenance(run_dir=args.run_dir)
    elif args.command == "t05b":
        payload = run_t05b(t04_ood_root=args.t04_ood_root, output=args.run_dir)
    elif args.command == "t05c":
        require_gpu1()
        payload = run_t05c(
            data_root=args.data_root,
            run_dir=args.run_dir,
            device_index=args.device_index,
            seed=args.seed,
        )
    elif args.command == "t05d":
        require_gpu1()
        payload = run_t05d(
            data_root=args.data_root,
            run_dir=args.run_dir,
            device_index=args.device_index,
            seed=args.seed,
            problems=tuple(args.problems) if args.problems else None,
        )
    elif args.command == "t05e":
        require_gpu1()
        payload = run_t05e(
            data_root=args.data_root,
            run_dir=args.run_dir,
            device_index=args.device_index,
            seed=args.seed,
            problems=tuple(args.problems) if args.problems else None,
        )
    elif args.command == "finalize":
        payload = finalize_t05(args.run_dir)
    else:
        require_gpu1()
        provenance_path = args.run_dir / "t05a_results.json"
        if not provenance_path.exists():
            raise RuntimeError("run T05A provenance before the full sequence")
        provenance = json.loads(provenance_path.read_text())
        if provenance.get("status") != "pass":
            raise RuntimeError("T05A provenance is not verified")
        run_t05b(t04_ood_root=args.t04_ood_root, output=args.run_dir)
        run_t05c(
            data_root=args.data_root,
            run_dir=args.run_dir,
            device_index=args.device_index,
            seed=args.seed,
        )
        run_t05d(
            data_root=args.data_root,
            run_dir=args.run_dir,
            device_index=args.device_index,
            seed=args.seed,
        )
        run_t05e(
            data_root=args.data_root,
            run_dir=args.run_dir,
            device_index=args.device_index,
            seed=args.seed,
        )
        payload = finalize_t05(args.run_dir)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload.get("status", "pass") != "fail" else 1


if __name__ == "__main__":
    raise SystemExit(main())
