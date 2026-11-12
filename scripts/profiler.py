import argparse
import cProfile
import pstats
import secrets
import sys
from pathlib import Path

# Support running this file directly from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import helpers  # noqa: E402
from agents.student_agent import StudentAgent  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=25, help="Rows per timing table")
    parser.add_argument("--output", type=Path, help="Optional .prof file for later inspection")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    seed = secrets.randbits(32)
    board, reserves, _, _ = helpers.new_game(seed)
    agent = StudentAgent()
    profiler = cProfile.Profile()
    move = profiler.runcall(agent.step, board, reserves, 1, 2)

    print(f"Opening position, seed {seed}; returned move: {move}")
    print("Profiling adds overhead: use these results to locate costs, not verify deadlines.")
    stats = pstats.Stats(profiler).strip_dirs()
    print("\nCumulative time: functions including their callees (rows overlap).")
    stats.sort_stats(pstats.SortKey.CUMULATIVE).print_stats(
        r"^student_agent\.py:\d+\([A-Za-z_]\w*\)$", args.limit
    )
    print("\nSelf time: work inside each function, excluding its callees.")
    stats.sort_stats(pstats.SortKey.TIME).print_stats(
        r"^student_agent\.py:\d+\([A-Za-z_]\w*\)$", args.limit
    )

    if args.output:
        profiler.dump_stats(str(args.output))
        print(f"Saved profile to {args.output}")


if __name__ == "__main__":
    main()
