#!/usr/bin/env python3
"""Keep the approved T09 queue moving without depending on an SSH session."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import math
import os
import re
import signal
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np


GROUPS = {"L1": "L1", "L3": "L3_retry1", "L4": "L4"}
PHASES = (0.10, 0.25, 0.50, 1.0)
NAN_LOSS = re.compile(r"['\"](?:loss|grad_norm|aux/loss|aux/grpo_loss)['\"]\s*:\s*[-+]?(?:nan|inf)\b", re.I)


class InvalidBatch(ValueError):
    """An existing batch contains demonstrably invalid numerical results."""


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def alive(pid: int, *needles: str) -> bool:
    try:
        proc = Path("/proc") / str(pid)
        if (proc / "stat").read_text().split(") ", 1)[1][0] == "Z":
            return False
        cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        return all(part in cmd for part in needles)
    except (OSError, IndexError):
        return False


def complete_checkpoint(path: Path, step: int) -> bool:
    try:
        return (
            all((path / x).is_file() for x in ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json"))
            and int(json.loads((path / "trainer_state.json").read_text())["global_step"]) == step
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def validate_batch(path: Path, dataset: tuple[np.ndarray, np.ndarray, np.ndarray], number: int) -> int:
    demand, capacity, distance = dataset
    with np.load(path, allow_pickle=False) as payload:
        trajectory = payload["trajectory"]
        costs, routes, indices = payload["costs"], payload["routes"], payload["instance_indices"]
        if not all(np.isfinite(x).all() for x in (trajectory, costs, routes, indices)):
            raise InvalidBatch("non-finite batch data")
        if trajectory.shape != (len(indices), 16) or routes.shape[0] != len(indices) or costs.shape != (len(indices),):
            raise InvalidBatch("unexpected formal batch shape")
        if not np.array_equal(indices, np.arange(number * 16, (number + 1) * 16)):
            raise InvalidBatch("unexpected batch indices")
        if not np.allclose(costs, trajectory[:, -1], rtol=1e-6, atol=1e-6):
            raise InvalidBatch("final trajectory and cost disagree")
        for idx, route, cost in zip(indices, routes, costs, strict=True):
            idx = int(idx)
            if idx < 0 or idx >= len(capacity) or np.any(route < -1):
                raise InvalidBatch(f"invalid index or padding: {idx}")
            seq = [int(v) for v in route if v >= 0]
            customers = [v for v in seq if v > 0]
            if sorted(customers) != list(range(1, demand.shape[1] + 1)):
                raise InvalidBatch(f"invalid coverage: {idx}")
            load = 0.0
            for node in seq:
                if node == 0:
                    load = 0.0
                else:
                    load += float(demand[idx, node - 1])
                    if load > float(capacity[idx]) + 1e-5:
                        raise InvalidBatch(f"capacity exceeded: {idx}")
            closed = [0, *seq] + ([] if seq and seq[-1] == 0 else [0])
            actual = sum(float(distance[idx, a, b]) for a, b in zip(closed, closed[1:]))
            if abs(actual - float(cost)) > 1e-4 * max(1.0, abs(float(cost))):
                raise InvalidBatch(f"saved cost differs from route: {idx}")
    return len(indices)


class Queue:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.root = args.root
        self.state = self.root / "l/diagnosis/overnight_queue"
        self.state.mkdir(parents=True, exist_ok=True)
        self.events = self.state / "events.jsonl"
        self.report = self.root / "RESULT.md"
        self.known = set()
        if self.events.exists():
            for line in self.events.read_text().splitlines():
                try:
                    self.known.add(json.loads(line)["key"])
                except (ValueError, KeyError):
                    continue
        self.children: dict[int, subprocess.Popen] = {}
        self.dataset = None

    def event(self, key: str, message: str) -> None:
        if key in self.known:
            return
        with self.events.open("a") as handle:
            handle.write(json.dumps({"time_utc": utc(), "key": key, "message": message}) + "\n")
            handle.flush()
        self.known.add(key)
        print(utc(), key, message, flush=True)

    def report_once(self, key: str, text: str) -> None:
        marker = f"<!-- overnight:{key} -->"
        with (self.state / "report.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if marker not in self.report.read_text(errors="replace"):
                with self.report.open("a") as handle:
                    handle.write(f"\n{marker}\n### Overnight {key}\n\n{text}\n")
        self.event("reported:" + key, text)

    def pid(self, name: str) -> int | None:
        try:
            return int((self.root / "l/diagnosis" / f"cvrp_20h_{name}.pid").read_text().strip())
        except (OSError, ValueError):
            return None

    def monitor_training(self) -> None:
        for group, run in GROUPS.items():
            pid = self.pid(run)
            log = self.root / "logs" / f"cvrp_20h_{run}.log"
            text = log.read_text(errors="replace") if log.exists() else ""
            match = NAN_LOSS.search(text)
            is_running = bool(pid and alive(pid, "t09_cvrp_20h_", f"/grpo_20h/{run}"))
            if match and is_running:
                os.kill(pid, signal.SIGTERM)
                self.report_once(f"{group}-nan", f"Stopped exact PID {pid} after non-finite training metric: `{match.group(0)}`. Log and checkpoints retained.")
            elif not is_running and not complete_checkpoint(self.root / "l/grpo_20h" / run / "checkpoint-100", 100):
                self.event(f"training-stopped:{group}", f"PID {pid} stopped before a complete checkpoint-100; inspect {log}; no blind restart.")

    def data(self):
        if self.dataset is None:
            with np.load(self.args.n_data, allow_pickle=False) as source:
                self.dataset = tuple(source[key].copy() for key in ("demand", "capacity", "distance_matrix"))
        return self.dataset

    def monitor_n(self) -> None:
        base = self.root / "n/W+RO/rcvrp"
        status = base / "status.json"
        pid_path = self.root / "n/timing/acvrp_20h_formal_WRO.pid"
        pid = int(pid_path.read_text().strip())
        running = alive(pid, "scripts/run_t09_n.py", "W+RO", "--problem rcvrp")
        if not status.exists():
            if not running:
                self.event("n-stopped", f"PID {pid} stopped before a completed batch; inspect logs; no blind restart.")
            return
        state = json.loads(status.read_text())
        if not running and len(state.get("completed_batches", [])) < 16:
            self.event("n-stopped", f"PID {pid} stopped before all batches completed; inspect logs; no blind restart.")
        for number in state.get("completed_batches", []):
            path = base / f"batch_{int(number):03d}.npz"
            key = f"n-validated:{number}"
            if key in self.known:
                continue
            try:
                count = validate_batch(path, self.data(), int(number))
            except InvalidBatch as error:
                if alive(pid, "scripts/run_t09_n.py", "W+RO", "--problem rcvrp"):
                    os.kill(pid, signal.SIGTERM)
                self.report_once("ACVRP-invalid", f"Stopped Queue N on invalid batch `{path}`: {error!r}. Raw evidence retained.")
                return
            self.event(key, f"{path}: {count} routes validated")
        if "reported:ACVRP-invalid" in self.known:
            return
        if all(f"n-validated:{i}" in self.known for i in range(16)):
            self.summarize_n()

    def summarize_n(self) -> None:
        output = self.root / "n/summary_20h_acvrp.json"
        if output.exists():
            summary = json.loads(output.read_text())
        else:
            trajectories = {}
            for group in ("W", "W+RO"):
                parts = []
                for path in sorted((self.root / "n" / group / "rcvrp").glob("batch_*.npz")):
                    with np.load(path, allow_pickle=False) as f:
                        parts.append((f["instance_indices"].copy(), f["trajectory"].copy()))
                indices = np.concatenate([x[0] for x in parts])
                order = np.argsort(indices)
                if not np.array_equal(indices[order], np.arange(256)):
                    raise ValueError(f"{group} indices do not match tuning set")
                trajectories[group] = np.concatenate([x[1] for x in parts])[order]
            with np.load(self.args.reference, allow_pickle=False) as f:
                refs = f["costs"][:256].astype(float)
                if not np.array_equal(f["instance_indices"][:256], np.arange(256)) or not f["feasible"][:256].all():
                    raise ValueError("invalid reference indices or feasibility")
            if len(refs) != 256 or not np.isfinite(refs).all() or (refs <= 0).any():
                raise ValueError("invalid reference costs")
            rng = np.random.default_rng(20261209)
            rows = []
            for fraction in PHASES:
                w = trajectories["W"][:, max(1, math.floor(436 * fraction)) - 1]
                ro = trajectories["W+RO"][:, max(1, math.floor(16 * fraction)) - 1]
                delta = ro - w
                draws = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
                rows.append({"fraction": fraction, "W_mean": float(w.mean()), "W_gap_percent": float(((w-refs)/refs*100).mean()), "WRO_mean": float(ro.mean()), "WRO_gap_percent": float(((ro-refs)/refs*100).mean()), "paired_difference": float(delta.mean()), "ci95": [float(x) for x in np.quantile(draws, [0.025, 0.975])]})
            summary = {"instances": 256, "W_rounds": 436, "WRO_rounds": 16, "comparisons": rows, "bootstrap_draws": 10000, "seed": 20261209}
            with output.open("x") as handle:
                json.dump(summary, handle, indent=2, sort_keys=True)
                handle.write("\n")
        row = summary["comparisons"][-1]
        log = self.root / "logs/acvrp_20h_formal_WRO.log"
        plan = self.root / "n/timing/acvrp_20h_formal_WRO_plan.json"
        elapsed = (log.stat().st_mtime - plan.stat().st_mtime) / 3600
        self.report_once("ACVRP-formal", f"256 paired instances; final W {row['W_mean']:.6f}, W+RO {row['WRO_mean']:.6f}, difference {row['paired_difference']:+.6f}, bootstrap 95% CI {row['ci95']}. W+RO approximate elapsed {elapsed:.2f}h; rounds matched using concurrent timing, not a direct equal-wall-time measurement. All four budget fractions and reference gaps: `{output}`.")

    def evaluation_running(self) -> bool:
        for child in self.children.values():
            child.poll()
        for path in self.state.glob("eval_*.json"):
            try:
                item = json.loads(path.read_text())
                if alive(int(item["pid"]), "t09_cvrp_20h_eval.py", item["label"]):
                    return True
            except (OSError, ValueError, KeyError):
                continue
        return False

    def evaluation(self) -> None:
        out = self.root / "l/eval_20h"
        for group in GROUPS:
            for step in (50, 100):
                for size in (20, 50):
                    for summary_path in sorted(out.glob(f"{group}_{step}_try*_n{size}.json")):
                        summary = json.loads(summary_path.read_text())
                        self.report_once(f"{group}-{step}-n{size}", f"{summary['feasible']}/{summary['instances']} feasible ({summary['feasibility_rate']:.2%}); feasible-only mean gap {summary['gap_percent_mean']}%; evaluation {summary['seconds']:.1f}s. Raw summary: `{summary_path}`. Training data include sizes above n=50.")
        if self.evaluation_running():
            return
        for step in (50, 100):
            for group, run in GROUPS.items():
                ck = self.root / "l/grpo_20h" / run / f"checkpoint-{step}"
                if not complete_checkpoint(ck, step):
                    continue
                if step == 100 and not all(f"reported:{group}-50-n{n}" in self.known for n in (20, 50)):
                    continue
                if all(f"reported:{group}-{step}-n{n}" in self.known for n in (20, 50)):
                    continue
                for attempt in range(3):
                    label = f"{group}_{step}_try{attempt}"
                    log = self.root / "logs" / f"cvrp_20h_eval_{label}.log"
                    info = self.state / f"eval_{label}.json"
                    if log.exists() or info.exists():
                        text = log.read_text(errors="replace") if log.exists() else ""
                        if "out of memory" in text.lower() and attempt < 2:
                            self.event(f"eval-oom:{label}", "Retaining failure; next attempt halves batch size.")
                            continue
                        self.event(f"eval-failed:{label}", f"Needs inspection; no blind retry: {log}")
                        break
                    gpu = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
                    if int(gpu.stdout.strip()) < 55000:
                        return
                    batch = 8 // (2 ** attempt)
                    args = [str(self.args.llm_python), str(self.args.code / "scripts/t09_cvrp_20h_eval.py"), "--base-model", str(self.args.base_model), "--sft-adapter", str(self.args.sft), "--rl-adapter", str(ck), "--data-root", str(self.args.cvrp_data), "--answer-limit", str(self.root / "l/diagnosis/cvrp_20h_answer_limit_v2.json"), "--output-dir", str(out), "--label", label, "--batch-size", str(batch), "--limit", "200"]
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4")
                    with log.open("x") as handle:
                        proc = subprocess.Popen(args, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
                    self.children[proc.pid] = proc
                    with info.open("x") as handle:
                        json.dump({"pid": proc.pid, "label": label, "batch": batch, "checkpoint": str(ck), "launched_utc": utc()}, handle)
                    self.event(f"eval-launch:{label}", f"PID {proc.pid}, batch {batch}, {ck}")
                    return

    def run(self) -> None:
        while dt.datetime.now(dt.timezone.utc) < self.args.until:
            for action in (self.monitor_training, self.monitor_n, self.evaluation):
                try:
                    action()
                except Exception:
                    print(utc(), action.__name__, "exception", traceback.format_exc(), flush=True)
            time.sleep(self.args.interval)
        self.event("supervisor-horizon", "Queue supervisor reached its plan horizon; existing jobs were not stopped.")


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("root", "code", "llm-python", "base-model", "sft", "cvrp-data", "n-data", "reference"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--until", type=dt.datetime.fromisoformat, required=True)
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()
    if args.until.tzinfo is None or args.interval < 10:
        raise ValueError("until must include a timezone; interval must be >=10 seconds")
    state = args.root / "l/diagnosis/overnight_queue"
    state.mkdir(parents=True, exist_ok=True)
    with (state / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Queue(args).run()


if __name__ == "__main__":
    main()
