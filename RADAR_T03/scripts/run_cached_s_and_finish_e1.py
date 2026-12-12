#!/usr/bin/env python3
"""Run the encoding-amortized S, finish E1, then finalize.

S now encodes each batch once and re-decodes, matching EAS. Its cached run is
written to `raw/<problem>/S_cached/` so the earlier re-encoding run in
`raw/<problem>/S/` stays intact for the report. E1 batches already produced
under a longer horizon are kept and truncated at reporting time.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from radar_t03.aggregate import REFERENCES, eas_rounds_for
from radar_t03.finalize import finalize


def _batch_count(run_dir: Path, problem: str, folder: str) -> int:
    return len(list((run_dir / "raw" / problem / folder).glob("batch_*.npz")))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--visibility", default="1")
    parser.add_argument("--device-index", type=int, default=0)
    args = parser.parse_args()

    timing_path = args.run_dir / "timing_cacheds.json"
    if not timing_path.exists():
        raise SystemExit("timing_cacheds.json missing; run `timing_cacheds` first")
    timing = json.loads(timing_path.read_text())["timing"]
    for problem, item in timing.items():
        print(
            f"{problem}: S cached {item['median_seconds']['S_cached_effective']:.3f}s/round "
            f"vs E1 {item['median_seconds']['E1']:.3f}s -> E1 rounds "
            f"{eas_rounds_for(item, 'E1')}",
            flush=True,
        )

    repo = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "CUDA_VISIBLE_DEVICES": args.visibility,
            "PYTHONPATH": str(repo / "src"),
        }
    )

    def run_group(group: str, s_mode: str) -> int:
        stamp = time.strftime("%H%M%S")
        log = args.run_dir / f"run_group_{group}_{s_mode}_{stamp}.log"
        with log.open("w") as handle:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "scripts/run_t03.py",
                    "--data-root",
                    str(args.data_root),
                    "--run-dir",
                    str(args.run_dir),
                    "--device-index",
                    str(args.device_index),
                    "group",
                    "--group",
                    group,
                    "--s-mode",
                    s_mode,
                ],
                cwd=repo,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
            print(f"started {group} ({s_mode}) pid={process.pid}", flush=True)
            process.wait()
        print(f"{group} ({s_mode}) exited {process.returncode}", flush=True)
        return process.returncode

    # S first: it is cheap (decode-only) and is the reference the E1 budget is
    # measured against. Then finish E1's remaining batches at its new horizon.
    run_group("S", "cached")
    run_group("E1", "recache")

    summary = {
        group: {problem: _batch_count(args.run_dir, problem, group) for problem in REFERENCES}
        for group in ("S", "S_cached", "E1", "E2")
    }
    print(f"batches: {json.dumps(summary)}", flush=True)
    finalize(args.run_dir, reason="cached-S rerun plus E1 completion")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
