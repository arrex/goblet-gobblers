"""Measure search throughput, cache evictions and GC as one agent's caches fill.

Examples:
    python scripts/benchmark_cache.py
    python scripts/benchmark_cache.py --tt-cap 10000 --seconds 0.2
    python scripts/benchmark_cache.py --fresh --output results/cache_fresh.json

Positions follow a seeded random legal playout. Only player 1 is measured, so the
agent keeps the same perspective and obstacle throughout. The agent's chosen moves
do not affect later positions. This measures search performance, not playing strength.
"""

import argparse
import cProfile
import gc
import json
import pstats
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import constants  # noqa: E402
import helpers  # noqa: E402
from runners import load_agent_class  # noqa: E402


def make_positions(seed, steps):
    board, reserves, _, _ = helpers.new_game(seed)
    rng = np.random.default_rng(seed ^ 0xBEEF)
    positions = []
    for ply in range(constants.MAX_PLIES):
        player = 1 + ply % 2
        if helpers.check_endgame(board, reserves, player, ply)[0]:
            break
        if player == 1:
            positions.append((ply, board.copy(), reserves.copy()))
            if len(positions) == steps:
                break
        moves = helpers.get_valid_moves(board, reserves, player)
        helpers.execute_move(board, reserves, player, moves[int(rng.integers(len(moves)))])
    return positions


def measure_step(agent, board, reserves):
    """Keep GC enabled and time its pauses during the actual step call."""
    gc_start = 0.0
    gc_seconds = 0.0
    gc_count = 0

    def track_gc(phase, info):
        nonlocal gc_start, gc_seconds, gc_count
        if phase == "start":
            gc_start = time.perf_counter()
        else:
            gc_seconds += time.perf_counter() - gc_start
            gc_count += 1

    before = asdict(agent.tt_stats)
    gc.callbacks.append(track_gc)
    try:
        start = time.perf_counter()
        move = agent.step(board, reserves, 1, 2)
        elapsed = time.perf_counter() - start
    finally:
        gc.callbacks.remove(track_gc)
    if move not in helpers.get_valid_moves(board, reserves, 1):
        raise RuntimeError(f"Agent returned an illegal move: {move}")

    row: dict = {
        "seconds": elapsed,
        "evals": agent.eval_cnt,
        "evals_per_second": agent.eval_cnt / elapsed,
        "gc_seconds": gc_seconds,
        "gc_count": gc_count,
        "tt_size": len(agent.tt),
    }
    after = asdict(agent.tt_stats)
    row["tt_stats"] = {key: value - before[key] for key, value in after.items()}
    return row


def hit_rate(stats, field="hits"):
    return 100 * stats.get(field, 0) / stats["lookups"] if stats["lookups"] else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", default="student_agent")
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--seconds", type=float, default=0.99 * constants.STEP_TIME_LIMIT)
    parser.add_argument("--tt-cap", type=int, help="override the agent's TT capacity")
    parser.add_argument("--fresh", action="store_true", help="clear the TT before each step")
    parser.add_argument("--profile", action="store_true", help="also profile cache storage costs")
    parser.add_argument("--output", type=Path, help="save settings and per-step data as JSON")
    args = parser.parse_args()
    if args.seed < 0 or args.steps < 1 or not 0 < args.seconds < float("inf"):
        parser.error("seed must be nonnegative; steps and seconds must be positive and finite")
    if args.tt_cap is not None and args.tt_cap < 1:
        parser.error("cache capacity must be positive")

    constants.configure_rules(allow_moves=True, win_length=4)
    agent = load_agent_class(args.agent)()
    agent.cutoff = args.seconds
    if args.tt_cap is not None:
        agent.TT_CACHE_CAP = args.tt_cap
    positions = make_positions(args.seed, args.steps)
    settings = {
        "agent": args.agent,
        "seed": args.seed,
        "requested_steps": args.steps,
        "seconds": args.seconds,
        "tt_cap": agent.TT_CACHE_CAP,
        "fresh": args.fresh,
        "profile": args.profile,
        "rules": constants.current_rules(),
    }
    print(json.dumps(settings), flush=True)
    print("step ply  state       seconds   evals/s     TT size hit% depth%   evict  GC ms clear ms")
    gc.collect()  # Setup cleanup is outside the measured calls.
    profiler = cProfile.Profile() if args.profile else None
    rows = []
    for step, (ply, board, reserves) in enumerate(positions, 1):
        clear_seconds = 0.0
        if args.fresh:
            start = time.perf_counter()
            agent.tt.clear()
            clear_seconds = time.perf_counter() - start
        tt_start = len(agent.tt)
        if profiler is None:
            row = measure_step(agent, board, reserves)
        else:
            row = profiler.runcall(measure_step, agent, board, reserves)
        row.update(
            step=step,
            ply=ply,
            tt_start=tt_start,
            clear_seconds=clear_seconds,
        )
        tt = row["tt_stats"]
        row["state"] = "evicting" if tt["evictions"] else "growing"
        rows.append(row)
        print(
            f"{step:4} {ply:3}  {row['state']:9} {row['seconds']:8.4f} "
            f"{row['evals_per_second']:9.0f} {row['tt_size']:9} {hit_rate(tt):4.0f} "
            f"{hit_rate(tt, 'depth_hits'):6.0f} {tt['evictions']:7} "
            f"{row['gc_seconds'] * 1000:6.1f} "
            f"{clear_seconds * 1000:8.1f}",
            flush=True,
        )

    print(
        "\nTotals by cache activity (different positions; not a controlled eviction-cost comparison):"
    )
    for state in ("growing", "evicting"):
        group = [row for row in rows if row["state"] == state]
        if group:
            seconds = sum(row["seconds"] for row in group)
            evals = sum(row["evals"] for row in group)
            gc_seconds = sum(row["gc_seconds"] for row in group)
            print(
                f"  {state}: {len(group)} calls, {evals / seconds:.0f} evals/s, "
                f"{100 * gc_seconds / seconds:.1f}% of step time in GC"
            )
    if not any(row["state"] == "evicting" for row in rows):
        print("No evictions observed. Try more steps or a smaller --tt-cap.")
    if len(rows) < args.steps:
        print(f"Playout ended after {len(rows)} measured positions; try another --seed for more.")
    print(
        "Early wins may return before the time budget. Use --fresh for a separate fresh-cache run."
    )
    print("hit% counts positions found; depth% counts hits at the requested remaining depth.")
    print("clear ms is outside step time; GC ms is included in step time.")
    if profiler is not None:
        print("\nProfiling adds overhead; use this run to locate costs, not compare throughput.")
        pstats.Stats(profiler, stream=sys.stdout).strip_dirs().sort_stats("cumulative").print_stats(
            r"store_tt_entry|popitem"
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"settings": settings, "steps": rows}, indent=2) + "\n")
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
