"""tuning/compare.py: head-to-head match between two agents, fully configurable from the command line.

Run from the project root. Examples:
    python tuning/compare.py --a agents/student_agent.py --b candidates/v2.py --seeds 8 --workers 2
    python tuning/compare.py --a agents/student_agent.py --b candidates/baseline.py --a_kw fixed_depth=2 --unlimited_time
    python tuning/compare.py --a agents/student_agent.py --b agents/student_agent.py --a_kw threes_weight=300 --a_kw fixed_depth=3 --b_kw fixed_depth=3 --unlimited_time

--a_kw / --b_kw (repeatable) pass key=value constructor arguments to that agent.
--unlimited_time removes the 2 s soft limit (use it for fixed-depth runs).
"""
import argparse
import ast
import json
import math
import os

from harness import Spec, setup_seeds, match, fmt


def parse_kw(items):
    """['fixed_depth=3', 'threes_weight=300'] -> {'fixed_depth': 3, 'threes_weight': 300}"""
    kw = {}
    for item in items or []:
        key, _, value = item.partition("=")
        try:
            kw[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            kw[key] = value
    return kw


def label(path, kw):
    return path + (" " + json.dumps(kw, sort_keys=True) if kw else "")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True, help="path or registry name of agent A (your current one)")
    p.add_argument("--b", required=True, help="path or registry name of agent B")
    p.add_argument("--a_kw", action="append", default=[], help="key=value constructor arg for A (repeatable)")
    p.add_argument("--b_kw", action="append", default=[], help="key=value constructor arg for B (repeatable)")
    p.add_argument("--seeds", type=int, default=48, help="number of setups; games = 2 * seeds")
    p.add_argument("--start", type=int, default=0, help="first seed to scan; change it for a held-out set")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--win_length", type=int, choices=[3, 4], default=4)
    p.add_argument("--allow_moves", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--unlimited_time", action="store_true", help="no soft time limit (fixed-depth runs)")
    p.add_argument("--quiet", action="store_true", help="no progress line")
    p.add_argument("--out", default=None, help="append the result as one JSON line to this file")
    p.add_argument("--game_logs", default=None, metavar="DIR",
                   help="write one text file per seed (both games, every move and board) into DIR")
    args = p.parse_args()

    rules = {"allow_moves": args.allow_moves, "win_length": args.win_length}
    seeds = setup_seeds(args.start)[: args.seeds]
    a_kw, b_kw = parse_kw(args.a_kw), parse_kw(args.b_kw)
    a = Spec(args.a, a_kw, "A: " + label(args.a, a_kw))
    b = Spec(args.b, b_kw, "B: " + label(args.b, b_kw))
    soft = math.inf if args.unlimited_time else 2.0

    print(f"{len(seeds)} seeds -> {2 * len(seeds)} games, rules {rules}, workers {args.workers}, soft_limit {soft}")
    res = match(a, b, seeds, rules, workers=args.workers, soft_limit=soft,
                progress=not args.quiet, log_dir=args.game_logs)
    print(a.label, ":", fmt(res["a"]))
    print(b.label, ":", fmt(res["b"]))
    print(f"A's score as P1: {100 * res['a']['as_p1']:.0f}%   as P2: {100 * res['a']['as_p2']:.0f}%")
    if args.game_logs:
        print(f"game logs in {args.game_logs}/  (file names show A's result in each game)")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "a") as f:
            f.write(json.dumps({"a": a.label, "b": b.label, "rules": rules, "seeds": len(seeds),
                                "start": args.start, "result": res}) + "\n")


if __name__ == "__main__":
    main()
