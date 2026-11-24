"""tuning/compare.py: head-to-head match between two agent files.

Run from the project root, e.g.
    python tuning/compare.py --a agents/student_agent.py --b candidates/v2.py --seeds 8 --workers 2
    python tuning/compare.py --a agents/student_agent.py --b candidates/v2.py --seeds 48 --workers 4
"""
import argparse

from harness import Spec, setup_seeds, match, fmt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True, help="path to the first agent (your current one)")
    p.add_argument("--b", required=True, help="path to the second agent (the old version)")
    p.add_argument("--seeds", type=int, default=48, help="number of setups; games = 2 * seeds")
    p.add_argument("--start", type=int, default=0, help="first seed to scan; change it for a held-out set")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--win_length", type=int, choices=[3, 4], default=4)
    p.add_argument("--allow_moves", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    rules = {"allow_moves": args.allow_moves, "win_length": args.win_length}
    seeds = setup_seeds(args.start)[: args.seeds]
    a = Spec(args.a, {}, "A:" + args.a)
    b = Spec(args.b, {}, "B:" + args.b)

    print(f"{len(seeds)} seeds -> {2 * len(seeds)} games, rules {rules}, workers {args.workers}")
    res = match(a, b, seeds, rules, workers=args.workers)
    print(a.label, ":", fmt(res["a"]))
    print(b.label, ":", fmt(res["b"]))
    print(f"as P1: {100 * res['a']['as_p1']:.0f}%   as P2: {100 * res['a']['as_p2']:.0f}%   (A's score by seat)")


if __name__ == "__main__":
    main()