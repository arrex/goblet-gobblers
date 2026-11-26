"""tuning/round_robin.py: round robin between your current agent and every agent in backtest/.

Every pair plays once, on the same seeds, in seat-swapped pairs (games per match = 2 * seeds).
Prints a standings table ranked by score, a head-to-head matrix, and saves everything to results/.

Run from the project root. Examples:
    python tuning/round_robin.py --seeds 12 --workers 7                 # quick pass
    python tuning/round_robin.py --seeds 24 --workers 7                 # real run
    python tuning/round_robin.py --dir backtest --no_me                 # backtest agents only
    python tuning/round_robin.py --agents agents/student_agent.py backtest/v1.py backtest/v2.py
    python tuning/round_robin.py --agents agents/student_agent.py@fixed_depth=3 backtest/v1.py --unlimited_time

An --agents entry may carry constructor arguments after '@', as key=value pairs separated by commas.
score % = (W + 0.5 D) / games;  win % = W / games.
"""
import argparse
import ast
import csv
import glob
import itertools
import math
import os
import time

from harness import Spec, setup_seeds, match, make_pool, fmt


def parse_agent(arg: str) -> tuple[str, dict]:
    """'agents/student_agent.py@fixed_depth=3,threes_weight=300' -> (path, kwargs)"""
    path, _, kw = arg.partition("@")
    kwargs = {}
    for item in filter(None, kw.split(",")):
        key, _, value = item.partition("=")
        try:
            kwargs[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            kwargs[key] = value
    return path, kwargs


def make_specs(entries: list[str]) -> list[Spec]:
    parsed = [parse_agent(e) for e in entries]
    stems = [os.path.splitext(os.path.basename(p))[0] for p, _ in parsed]
    specs = []
    for (path, kwargs), stem in zip(parsed, stems):
        label = stem
        if stems.count(stem) > 1:                       # same file name in two folders
            label = os.path.basename(os.path.dirname(os.path.abspath(path))) + "/" + stem
        if kwargs:
            label += "@" + ",".join(f"{k}={v}" for k, v in kwargs.items())
        specs.append(Spec(path, kwargs, label))
    labels = [s.label for s in specs]
    if len(set(labels)) != len(labels):
        raise SystemExit("error: two agents have the same label; rename a file or pass different arguments")
    return specs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="backtest", help="folder with the previous agents (*.py)")
    p.add_argument("--me", default="agents/student_agent.py", help="your current agent")
    p.add_argument("--no_me", action="store_true", help="leave out your current agent")
    p.add_argument("--agents", nargs="+", default=None,
                   help="explicit list of agents (replaces --dir and --me); path[@key=val,...]")
    p.add_argument("--seeds", type=int, default=24, help="setups per match; games per match = 2 * seeds")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--win_length", type=int, choices=[3, 4], default=4)
    p.add_argument("--unlimited_time", action="store_true", help="no soft time limit (fixed-depth agents)")
    p.add_argument("--out", default=None, help="output prefix (default results/roundrobin_<timestamp>)")
    p.add_argument("--tune_param", default=None,
                   help="constructor argument of your agent to tune, e.g. threes_weight")
    p.add_argument("--tune_values", nargs="+", default=None,
                   help="values to try for --tune_param, e.g. 100 200 300 (no commas inside a value)")
    args = p.parse_args()

    if args.agents:
        entries = args.agents
    else:
        entries = sorted(f for f in glob.glob(os.path.join(args.dir, "*.py"))
                         if not os.path.basename(f).startswith("_"))
        if not args.no_me:
            entries = [args.me] + [e for e in entries if os.path.abspath(e) != os.path.abspath(args.me)]
    for e in entries:
        path = parse_agent(e)[0]
        if not os.path.isfile(path):
            raise SystemExit(f"error: agent file not found: {path}")
    n_variants = 0
    if bool(args.tune_param) != bool(args.tune_values):
        raise SystemExit("error: --tune_param and --tune_values must be used together")
    if args.tune_param:
        if args.no_me and not args.agents:
            raise SystemExit("error: tuning needs your agent; drop --no_me")
        base = entries[0]                      # --me by default, or the first entry of --agents
        sep = "," if "@" in base else "@"      # keep any arguments the entry already has
        variants = [f"{base}{sep}{args.tune_param}={v}" for v in args.tune_values]
        entries = variants + entries[1:]
        n_variants = len(variants)
    if len(entries) < 2:
        raise SystemExit("error: need at least two agents")

    specs = make_specs(entries)
    rules = {"allow_moves": True, "win_length": args.win_length}
    seeds = setup_seeds(args.start)[: args.seeds]
    soft = math.inf if args.unlimited_time else 2.0
    pairs = list(itertools.combinations(range(len(specs)), 2))
    if n_variants:
        pairs = [(i, j) for i, j in pairs if i < n_variants <= j]

    stamp = time.strftime("%Y%m%d_%H%M%S")
    prefix = args.out or f"results/roundrobin_{stamp}"
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    txt = open(prefix + ".txt", "w", encoding="utf-8")

    def emit(line: str = "") -> None:
        print(line)
        txt.write(line + "\n")
        txt.flush()

    emit(f"round robin | {len(specs)} agents | {len(pairs)} matches | {2 * len(seeds)} games each | "
         f"rules {rules} | workers {args.workers} | soft_limit {soft}")
    for i, s in enumerate(specs, 1):
        emit(f"  {i:2d}. {s.label}   ({s.file})")
    emit("")

    tot = {s.label: {"W": 0, "D": 0, "L": 0, "games": 0, "t_max": 0.0, "soft": 0, "illegal": 0,
                     "exc": 0, "forfeits": 0} for s in specs}
    h2h = {}                                   # (i, j) -> A's score against j
    t_all = time.perf_counter()
    pool = make_pool(rules, args.workers)

    def add(label, st):
        t = tot[label]
        t["W"] += st["W"]; t["D"] += st["D"]; t["L"] += st["L"]; t["games"] += st["games"]
        t["t_max"] = max(t["t_max"], st["t_max"])
        t["soft"] += st["soft_timeouts"]; t["illegal"] += st["illegal"]
        t["exc"] += st["exceptions"]; t["forfeits"] += st["forfeits"]

    done = 0
    try:
        for i, j in pairs:
            done += 1
            a, b = specs[i], specs[j]
            emit(f"[{done}/{len(pairs)}] {a.label}  vs  {b.label}")
            res = match(a, b, seeds, rules, args.workers, soft, progress=True, pool=pool)
            add(a.label, res["a"]); add(b.label, res["b"])
            h2h[(i, j)], h2h[(j, i)] = res["a"]["score"], res["b"]["score"]
            ra = res["a"]
            emit(f"    {a.label}: {100 * ra['score']:5.1f}%  W{ra['W']} D{ra['D']} L{ra['L']}   "
                 f"({(time.perf_counter() - t_all) / 60:.1f} min elapsed)")
    except KeyboardInterrupt:
        pool.terminate()
        emit("\ninterrupted: standings below cover the matches that finished")
    else:
        pool.close()
    finally:
        pool.join()

    # ------------------------------------------------------------ standings
    rows = []
    for s in specs:
        t = tot[s.label]
        g = t["games"]
        rows.append({"agent": s.label, "games": g, "W": t["W"], "D": t["D"], "L": t["L"],
                     "score": (t["W"] + 0.5 * t["D"]) / g if g else 0.0,
                     "win": t["W"] / g if g else 0.0,
                     "t_max": t["t_max"], "soft": t["soft"], "illegal": t["illegal"],
                     "exc": t["exc"], "forfeits": t["forfeits"]})
    rows.sort(key=lambda r: (-r["score"], -r["win"]))

    emit("\n=== standings (ranked by score) ===")
    width = max(len(r["agent"]) for r in rows)
    emit(f"{'#':>2}  {'agent':<{width}}  {'games':>5}  {'W':>4} {'D':>4} {'L':>4}  {'score%':>7}  {'win%':>6}  "
         f"{'t_max':>6}  strikes(soft/illegal/exc)  forfeits")
    for rank, r in enumerate(rows, 1):
        emit(f"{rank:>2}  {r['agent']:<{width}}  {r['games']:>5}  {r['W']:>4} {r['D']:>4} {r['L']:>4}  "
             f"{100 * r['score']:>6.1f}%  {100 * r['win']:>5.1f}%  {r['t_max']:>5.2f}s  "
             f"{r['soft']}/{r['illegal']}/{r['exc']}{'':<16}{r['forfeits']}")

    emit("\n=== head-to-head: row agent's score % against column agent ===")
    emit("    " + "".join(f"{j + 1:>6}" for j in range(len(specs))))
    for i in range(len(specs)):
        cells = "".join(f"{100 * h2h[(i, j)]:>6.0f}" if (i, j) in h2h else f"{'-':>6}" for j in range(len(specs)))
        emit(f"{i + 1:>3} {cells}   {specs[i].label}")

    emit(f"\ntotal time: {(time.perf_counter() - t_all) / 60:.1f} min")
    emit("score% = (W + 0.5 D) / games, win% = W / games. With many draws the score sits near 50%,\n"
         "so a few points of difference between neighbours is within noise; compare W and L too.")
    txt.close()

    with open(prefix + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved {prefix}.txt and {prefix}.csv")


if __name__ == "__main__":
    main()