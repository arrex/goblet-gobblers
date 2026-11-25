"""tuning/exp_depth.py: experiment 1, fixed depth vs iterative deepening (IDS).

Run from the project root. Examples:
    python tuning/exp_depth.py --opponents random_agent greedy_agent --depths 1 2 3 --seeds 12 --workers 3
    python tuning/exp_depth.py --opponents candidates/v2.py --depths 2 3 4 --seeds 48 --workers 4 --h2h

For each variant (fixed depth d, plus IDS) it plays a gauntlet against the opponents and reports the mean
score and the slowest move. Fixed-depth runs have no time limit, so their t_max shows whether that depth
would fit in 2 s: a depth whose t_max is above --time_budget is marked NOT FEASIBLE.
With --h2h, every fixed depth also plays IDS head-to-head under the REAL 2 s limit (slow, but the
truest comparison, because a fixed depth that is too slow gets strikes and random moves).
Needs the fixed_depth argument in student_agent.py.
"""
import argparse
import csv
import math
import os

from harness import Spec, setup_seeds, gauntlet, match, make_pool, fmt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", default="agents/student_agent.py")
    p.add_argument("--opponents", nargs="+", default=["random_agent", "greedy_agent"],
                   help="paths or registry names")
    p.add_argument("--depths", nargs="+", type=int, default=[1, 2, 3, 4])
    p.add_argument("--no_ids", action="store_true", help="skip the iterative-deepening variant")
    p.add_argument("--h2h", action="store_true", help="also play each fixed depth vs IDS under the real limit")
    p.add_argument("--seeds", type=int, default=24)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--win_length", type=int, choices=[3, 4], default=4)
    p.add_argument("--time_budget", type=float, default=1.9, help="max acceptable seconds per move")
    p.add_argument("--out", default="results/depth.csv")
    args = p.parse_args()

    rules = {"allow_moves": True, "win_length": args.win_length}
    seeds = setup_seeds(args.start)[: args.seeds]
    opps = [Spec(o, {}, o) for o in args.opponents]
    ids = Spec(args.agent, {}, "ids")
    variants = [(Spec(args.agent, {"fixed_depth": d}, f"depth{d}"), math.inf) for d in args.depths]
    if not args.no_ids:
        variants.append((ids, 2.0))

    pool = make_pool(rules, args.workers)
    rows = []
    try:
        for spec, soft in variants:
            print(f"\n=== {spec.label} (soft_limit {soft}) ===")
            res = gauntlet(spec, opps, seeds, rules, args.workers, soft, pool=pool)
            for o in opps:
                print(f"  vs {o.label:<28} {fmt(res[o.label])}")
            t_max = max(res[o.label]["t_max"] for o in opps)
            t_mean = sum(res[o.label]["t_mean"] for o in opps) / len(opps)
            feasible = t_max <= args.time_budget
            rows.append({"variant": spec.label, "mean_score": round(res["_mean_score"], 4),
                         "t_max": round(t_max, 3), "t_mean": round(t_mean, 4),
                         "feasible": feasible,
                         "soft_timeouts": sum(res[o.label]["soft_timeouts"] for o in opps)})
            print(f"  -> mean score {100 * res['_mean_score']:.1f}%  t_max {t_max:.2f}s  "
                  f"{'ok' if feasible else 'NOT FEASIBLE (too slow for the time limit)'}")

        if args.h2h and not args.no_ids:
            print("\n=== head-to-head vs IDS, real 2 s limit ===")
            for d in args.depths:
                spec = Spec(args.agent, {"fixed_depth": d}, f"depth{d}")
                r = match(spec, ids, seeds, rules, args.workers, 2.0, pool=pool)["a"]
                print(f"  depth{d} vs ids: {fmt(r)}")
                rows.append({"variant": f"depth{d}_vs_ids", "mean_score": round(r["score"], 4),
                             "t_max": round(r["t_max"], 3), "t_mean": round(r["t_mean"], 4),
                             "feasible": r["soft_timeouts"] == 0, "soft_timeouts": r["soft_timeouts"]})
    finally:
        pool.close()
        pool.join()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\n=== summary ===")
    print(f"{'variant':<18}{'score':>8}{'t_max':>8}{'t_mean':>9}  feasible")
    for r in rows:
        print(f"{r['variant']:<18}{100 * r['mean_score']:>7.1f}%{r['t_max']:>7.2f}s{r['t_mean']:>8.3f}s  {r['feasible']}")
    print(f"\nsaved to {args.out}")


if __name__ == "__main__":
    main()