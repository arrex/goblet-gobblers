"""Print evaluation timings on identical seeded positions."""

import argparse
import inspect
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import constants  # noqa: E402
import helpers  # noqa: E402
from runners import load_agent_class  # noqa: E402


def make_positions():
    """Sample opening, middle and late nonterminal states from fixed legal playouts."""
    positions = []

    for seed in range(16):
        board, reserves, _, _ = helpers.new_game(seed)
        rng = np.random.default_rng(seed ^ 0xBEEF)
        states = []
        player = 1

        for ply in range(constants.MAX_PLIES):
            if helpers.check_endgame(board, reserves, player, ply)[0]:
                break

            states.append((board.copy(), reserves.copy(), player))
            moves = helpers.get_valid_moves(board, reserves, player)
            move = moves[int(rng.integers(len(moves)))]
            helpers.execute_move(board, reserves, player, move)
            player = 3 - player

        for phase, index in (("opening", 0), ("middle", len(states) // 2), ("late", -1)):
            positions.append((phase, *states[index]))

    return positions


def benchmark_eval(cls, positions):
    times = defaultdict(list)
    agent = cls()
    evaluate = agent.eval
    parameter_count = len(inspect.signature(evaluate).parameters)

    for phase, board, reserves, player in positions:
        # Reuse expensive position-independent tables, but rebuild obstacle-specific
        # evaluation data during the untimed warmup for each position.
        if hasattr(agent, "board_scanned"):
            agent.board_scanned = False

        # Prepare each agent's input format outside the measured section.
        args = (board.copy(), reserves.copy(), player, 3 - player)
        if parameter_count == 1:
            serde = sys.modules[cls.__module__].BitBoardCodec
            args = (serde.serialize(*args),)
        elif parameter_count == 3:
            args = (args[0], player, 3 - player)
        evaluate(*args)  # Warmup and construction are outside the measured section.

        for _ in range(100):
            start = time.perf_counter_ns()
            evaluate(*args)
            times[phase].append(time.perf_counter_ns() - start)

    return times


def print_times(times):
    overall = [elapsed for values in times.values() for elapsed in values]

    for phase, values in {"overall": overall, **times}.items():
        values = sorted(values)
        p95 = values[(95 * len(values) + 99) // 100 - 1]

        line = (
            f"  {phase:8} n={len(values):<5} median {median(values) / 1e6:.4f} ms  "
            f"p95 {p95 / 1e6:.4f} ms  max {max(values) / 1e6:.4f} ms"
            f"  {len(values) * 1e9 / sum(values):.0f} evals/s"
        )
        print(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", default="student_agent")
    args = parser.parse_args()

    constants.configure_rules(allow_moves=True, win_length=4)  # Before loading agents.
    positions = make_positions()
    cls = load_agent_class(args.agent)

    print(f"Agent: {args.agent} | {len(positions)} positions | seeds 0..15")
    print("Rules: movement enabled, win length 4. Phases are relative to playout length.")

    print("Evaluation: 100 repetitions per position, after warmup", flush=True)
    print_times(benchmark_eval(cls, positions))
