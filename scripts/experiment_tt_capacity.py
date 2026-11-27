"""Compare persistent TT capacities on identical playouts in isolated processes.

Run: python -B scripts/experiment_tt_capacity.py --output results/tt_capacity
The production agent is frozen before running and is never edited by this script.
"""

import argparse
import gc
import hashlib
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
import types
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import constants  # noqa: E402
import helpers  # noqa: E402
from scripts.benchmark_cache import make_positions  # noqa: E402


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rss_mib():
    # Linux resident pages, including shared libraries; not just TT allocation.
    return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20


def worker(args):
    output = args.output
    manifest = json.loads((output / "manifest.json").read_text())
    constants.configure_rules(allow_moves=True, win_length=4)
    source = (output / "student_agent_snapshot.py").read_text()
    source = source.replace(
        '@register_agent("student_agent")', '@register_agent("tt_capacity_snapshot")'
    )
    marker = "            best_move = candidate\n"
    assert source.count(marker) == 1
    # Two assignments per completed root iteration, with no per-node wrapper.
    source = source.replace(
        marker,
        marker + "            self.completed_depth = depth_limit\n"
        "            self.completed_score = score\n",
    )
    module = types.ModuleType("tt_capacity_snapshot")
    sys.modules[module.__name__] = module
    exec(compile(source, str(output / "student_agent_snapshot.py"), "exec"), module.__dict__)
    agent = module.StudentAgent()
    agent.TT_CACHE_CAP = args.capacity
    agent.cutoff = manifest["seconds"]
    data = np.load(output / "positions.npz")
    gc.collect()
    baseline_rss = rss_mib()
    filename = output / f"seed{args.seed}_repeat{args.repeat}_cap{args.capacity}.jsonl"
    with filename.open("w") as stream:
        for step, ply in enumerate(data[f"plies_{args.seed}"]):
            board = data[f"boards_{args.seed}"][step].copy()
            reserves = data[f"reserves_{args.seed}"][step].copy()
            before = asdict(agent.tt_stats)
            gc_start = gc_seconds = gc_max = 0.0
            gc_count = 0

            def track_gc(phase, info):
                nonlocal gc_start, gc_seconds, gc_max, gc_count
                if phase == "start":
                    gc_start = time.perf_counter()
                else:
                    elapsed = time.perf_counter() - gc_start
                    gc_seconds += elapsed
                    gc_max = max(gc_max, elapsed)
                    gc_count += 1

            agent.completed_depth = 0
            agent.completed_score = None
            tt_start = len(agent.tt)
            gc.callbacks.append(track_gc)
            try:
                start = time.perf_counter()
                move = agent.step(board, reserves, 1, 2)
                elapsed = time.perf_counter() - start
            finally:
                gc.callbacks.remove(track_gc)
            if move not in helpers.get_valid_moves(board, reserves, 1):
                raise RuntimeError(f"illegal move at seed {args.seed}, step {step}")
            after = asdict(agent.tt_stats)
            row = {
                "seed": args.seed,
                "repeat": args.repeat,
                "capacity": args.capacity,
                "step": step,
                "ply": int(ply),
                "seconds": elapsed,
                "completed_depth": agent.completed_depth,
                "score": agent.completed_score,
                "move": asdict(move),
                "evals": agent.eval_cnt,
                "tt_start": tt_start,
                "tt_size": len(agent.tt),
                "tt_stats": {key: after[key] - before[key] for key in after},
                "gc_seconds": gc_seconds,
                "gc_count": gc_count,
                "gc_max_seconds": gc_max,
                "rss_mib": rss_mib(),
                "baseline_rss_mib": baseline_rss,
                "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                "load_average": os.getloadavg(),
            }
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            print(
                f"seed={args.seed} repeat={args.repeat} cap={args.capacity} "
                f"turn={step + 1} depth={agent.completed_depth} "
                f"TT={len(agent.tt)} seconds={elapsed:.4f}",
                flush=True,
            )


def summarize(output):
    manifest = json.loads((output / "manifest.json").read_text())
    rows = [
        json.loads(line)
        for path in sorted(output.glob("seed*_repeat*_cap*.jsonl"))
        for line in path.read_text().splitlines()
    ]
    reference = max(manifest["capacities"])
    indexed = {(r["seed"], r["repeat"], r["step"], r["capacity"]): r for r in rows}
    summary = {"turns": len(rows), "capacities": {}}
    for capacity in manifest["capacities"]:
        group = [r for r in rows if r["capacity"] == capacity]
        seconds = sum(r["seconds"] for r in group)
        lookups = sum(r["tt_stats"]["lookups"] for r in group)
        full = [r for r in group if r["seconds"] >= 0.9 * manifest["seconds"]]
        paired = [
            (r, indexed[(r["seed"], r["repeat"], r["step"], reference)])
            for r in full
            if (r["seed"], r["repeat"], r["step"], reference) in indexed
        ]
        paired = [(a, b) for a, b in paired if b["seconds"] >= 0.9 * manifest["seconds"]]
        rates = {}
        for field in ("hits", "depth_hits", "returns"):
            rates[field] = sum(r["tt_stats"][field] for r in group) / lookups if lookups else 0
        summary["capacities"][capacity] = {
            "turns": len(group),
            "full_budget_turns": len(full),
            "mean_full_budget_depth": statistics.mean(r["completed_depth"] for r in full)
            if full
            else None,
            "max_seconds": max(r["seconds"] for r in group),
            "turns_over_soft_limit": sum(r["seconds"] > constants.STEP_TIME_LIMIT for r in group),
            "peak_rss_mib": max(r["peak_rss_mib"] for r in group),
            "median_end_rss_mib": statistics.median(
                r["rss_mib"] for r in group if r["step"] == manifest["steps"] - 1
            ),
            "evals_per_second": sum(r["evals"] for r in group) / seconds,
            "gc_time_fraction": sum(r["gc_seconds"] for r in group) / seconds,
            "max_gc_pause_ms": max(r["gc_max_seconds"] for r in group) * 1000,
            "evicting_turns": sum(r["tt_stats"]["evictions"] > 0 for r in group),
            "evictions": sum(r["tt_stats"]["evictions"] for r in group),
            "cache_rates": rates,
            "paired_full_budget_vs_largest": {
                "pairs": len(paired),
                "deeper": sum(a["completed_depth"] > b["completed_depth"] for a, b in paired),
                "equal": sum(a["completed_depth"] == b["completed_depth"] for a, b in paired),
                "shallower": sum(a["completed_depth"] < b["completed_depth"] for a, b in paired),
                "mean_depth_difference": statistics.mean(
                    a["completed_depth"] - b["completed_depth"] for a, b in paired
                )
                if paired
                else None,
                "median_throughput_difference_pct": statistics.median(
                    100 * ((a["evals"] / a["seconds"]) / (b["evals"] / b["seconds"]) - 1)
                    for a, b in paired
                    if b["evals"]
                )
                if paired
                else None,
            },
            "runs": [
                {
                    "seed": seed,
                    "repeat": repeat,
                    "evictions": sum(
                        r["tt_stats"]["evictions"]
                        for r in group
                        if r["seed"] == seed and r["repeat"] == repeat
                    ),
                    "last_tt_size": next(
                        r["tt_size"]
                        for r in reversed(group)
                        if r["seed"] == seed and r["repeat"] == repeat
                    ),
                }
                for seed in manifest["seeds"]
                for repeat in range(manifest["repeats"])
                if any(r["seed"] == seed and r["repeat"] == repeat for r in group)
            ],
        }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capacities", type=int, nargs="+", default=[65_536, 262_144, 655_360])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 3, 5])
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=0.95 * constants.STEP_TIME_LIMIT)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--repeat", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--capacity", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.worker:
        worker(args)
        return
    if args.summarize:
        summarize(args.output)
        return
    if args.steps < 1 or args.repeats < 1 or not 0 < args.seconds < constants.STEP_TIME_LIMIT:
        parser.error("steps/repeats must be positive; seconds must be below the soft limit")
    if min(args.capacities) < 1 or len(set(args.capacities)) != len(args.capacities):
        parser.error("capacities must be distinct positive integers")
    if args.output.exists():
        parser.error("output directory already exists; use a new path to avoid mixing runs")
    constants.configure_rules(allow_moves=True, win_length=4)
    datasets = {}
    setups = []
    for seed in args.seeds:
        positions = make_positions(seed, args.steps)
        if len(positions) != args.steps:
            parser.error(f"seed {seed} has only {len(positions)} positions")
        datasets[f"plies_{seed}"] = np.array([p[0] for p in positions])
        datasets[f"boards_{seed}"] = np.array([p[1] for p in positions])
        datasets[f"reserves_{seed}"] = np.array([p[2] for p in positions])
        _, reserves, obstacle, _ = helpers.new_game(seed)
        setups.append({"seed": seed, "obstacle": obstacle, "reserves": reserves[1].tolist()})
    args.output.mkdir(parents=True)
    snapshot = args.output / "student_agent_snapshot.py"
    snapshot.write_bytes((ROOT / "agents/student_agent.py").read_bytes())
    np.savez(args.output / "positions.npz", **datasets)
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONHASHSEED="0"
    )
    jobs = []
    for repeat in range(args.repeats):
        for seed_index, seed in enumerate(args.seeds):
            offset = (repeat + seed_index) % len(args.capacities)
            order = args.capacities[offset:] + args.capacities[:offset]
            jobs.extend({"seed": seed, "repeat": repeat, "capacity": cap} for cap in order)
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "capacities": args.capacities,
        "seeds": args.seeds,
        "setups": setups,
        "steps": args.steps,
        "repeats": args.repeats,
        "seconds": args.seconds,
        "rules": constants.current_rules(),
        "jobs": jobs,
        "python": sys.version,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "gc_thresholds": gc.get_threshold(),
        "logical_cpus": os.cpu_count(),
        "hashes": {
            str(p): digest(ROOT / p)
            for p in (
                Path("agents/student_agent.py"),
                Path("constants.py"),
                Path("helpers.py"),
                Path("scripts/benchmark_cache.py"),
                Path("scripts/experiment_tt_capacity.py"),
            )
        },
        "positions_sha256": digest(args.output / "positions.npz"),
        "protocol": "serial fresh processes; persistent TT; root player 1; seeded random legal playouts; capacity order rotated by seed and repeat",
        "instrumentation": "snapshot registered under a separate name; in-memory step instrumentation records depth and score after completed root iterations; GC callbacks; no per-node hooks",
        "limitations": "performance replay, not playing strength; repeats share setups; process RSS includes runtime and allocator; no game sandbox",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for index, job in enumerate(jobs, 1):
        command = [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "--worker",
            "--output",
            str(args.output),
            "--seed",
            str(job["seed"]),
            "--repeat",
            str(job["repeat"]),
            "--capacity",
            str(job["capacity"]),
        ]
        print(f"Job {index}/{len(jobs)}: {job}", flush=True)
        subprocess.run(command, env=env, cwd=ROOT, check=True)
    assert digest(ROOT / "agents/student_agent.py") == digest(snapshot), (
        "production agent changed during run"
    )
    summarize(args.output)


if __name__ == "__main__":
    main()
