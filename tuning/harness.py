"""tuning/harness.py: paired, seat-swapped matches between parameterized agent variants.

Run from the project root (next to constants.py, world.py, ...), e.g.
    python -m tuning.harness            # smoke test
or import it from exp_depth.py / exp_weights.py.

Rules are set in each worker BEFORE any agent module is imported, because student_agent.py does
`from constants import WIN_LENGTH` at import time. Use one Pool per (allow_moves, win_length).
"""
from __future__ import annotations

import math
import os
import sys
import time
import multiprocessing as mp
from dataclasses import dataclass, field

# One BLAS thread per process; must be set before numpy is imported.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

import constants
from helpers import new_game
from runners import InProcessRunner, AgentLoadError, AgentInitTimeout, load_agent_class
from world import World

DEFAULT_RULES = {"allow_moves": True, "win_length": 4}
FORFEIT_REASONS = {"hard_timeout", "crash", "too_many_strikes", "init_failed", "init_timeout"}


# ------------------------------------------------------------------ agent specs and runner

@dataclass(frozen=True)
class Spec:
    """One competitor.

    file   - path to a .py file (e.g. "candidates/v2.py") or a registry name ("random_agent")
    kwargs - passed to the agent's constructor, e.g. {"fixed_depth": 3} or {"threes_weight": 300}
    label  - name used in results
    """
    file: str
    kwargs: dict = field(default_factory=dict)
    label: str = ""

    def __post_init__(self):
        if not self.label:
            object.__setattr__(self, "label", self.file)

    def __hash__(self):
        return hash((self.file, tuple(sorted(self.kwargs.items())), self.label))


class VariantRunner(InProcessRunner):
    """InProcessRunner that builds the agent with constructor kwargs. step/stop/stats are inherited."""

    def __init__(self, spec: Spec):
        super().__init__(spec.file)
        self.spec = spec
        self.name = spec.label

    def start(self, seat: int, rules: dict) -> None:
        if rules != constants.current_rules():
            raise ValueError(f"rules {rules} != constants {constants.current_rules()}")
        t0 = time.perf_counter()
        try:
            cls = load_agent_class(self.spec.file, self.registry_name)
            try:
                self.agent = cls(**self.spec.kwargs)
            except BaseException as exc:
                raise AgentLoadError(f"{self.name}: __init__ raised: {exc!r}") from exc
        finally:
            self.init_time = time.perf_counter() - t0
        self.interactive = False


# ------------------------------------------------------------------ seeds

def setup_seeds(start: int = 0, per_setup: int = 1) -> list[int]:
    """Return seeds covering every (obstacle, removed size) setup `per_setup` times each.

    There are 16 obstacle cells x 3 removed sizes = 48 setups. Use a different `start` for a
    held-out validation set.
    """
    found: dict[tuple, list[int]] = {}
    seed = start
    while len(found) < 48 or any(len(v) < per_setup for v in found.values()):
        _, _, obs, rem = new_game(seed)
        bucket = found.setdefault((tuple(obs), rem), [])
        if len(bucket) < per_setup:
            bucket.append(seed)
        seed += 1
        if seed - start > 100_000:
            raise RuntimeError("could not cover every setup")
    return sorted(s for v in found.values() for s in v)


# ------------------------------------------------------------------ playing games

def play_game(seed: int, p1: Spec, p2: Spec, rules: dict, soft_limit: float, max_plies: int):
    """Play one game in this process and return its GameRecord. Raises if an agent fails to load."""
    rec = World(seed, VariantRunner(p1), VariantRunner(p2),
                allow_moves=rules["allow_moves"], win_length=rules["win_length"],
                soft_limit=soft_limit, max_plies=max_plies).play()
    if rec.load_error:
        raise RuntimeError(f"agent failed to load (seed {seed}): {rec.load_error}")
    return rec


def _summarize(rec, seat: int) -> dict:
    """Result of one game from the point of view of the agent in `seat`."""
    if rec.winner == 0:
        pts = 0.5
    else:
        pts = 1.0 if rec.winner == seat else 0.0
    times = [m["agent_time"] for m in rec.moves if m.get("player") == seat and "agent_time" in m]
    flags = [f for m in rec.moves if m.get("player") == seat and "agent_time" in m for f in m["flags"]]
    return {
        "points": pts, "seat": seat, "reason": rec.reason, "plies": rec.plies,
        "forfeited": pts == 0.0 and rec.reason in FORFEIT_REASONS,
        "t_max": max(times) if times else 0.0, "t_sum": sum(times), "t_n": len(times),
        "soft_timeouts": flags.count("soft_timeout"),
        "illegal": flags.count("illegal_move") + flags.count("move_not_allowed"),
        "exceptions": flags.count("exception"),
    }


def _init_worker(rules: dict) -> None:
    """Pool initializer: set the rule flags first, then import the agents."""
    constants.configure_rules(**rules)
    import agents  # noqa: F401  (registers random_agent, greedy_agent, ...)


def _play_pair(task):
    """Worker: one seed, both seat assignments. Returns (seed, A's two summaries, B's two summaries)."""
    seed, a, b, rules, soft_limit, max_plies = task
    rec1 = play_game(seed, a, b, rules, soft_limit, max_plies)    # A is player 1
    rec2 = play_game(seed, b, a, rules, soft_limit, max_plies)    # A is player 2
    return seed, [_summarize(rec1, 1), _summarize(rec2, 2)], [_summarize(rec1, 2), _summarize(rec2, 1)]


# ------------------------------------------------------------------ statistics

def wilson_ci(score: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval for a score in [0, 1] over n games (draws count 0.5, a slight approximation)."""
    if n == 0:
        return (0.0, 1.0)
    p = score
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _aggregate(rows: list[dict]) -> dict:
    n = len(rows)
    pts = sum(r["points"] for r in rows)
    wins = sum(r["points"] == 1.0 for r in rows)
    draws = sum(r["points"] == 0.5 for r in rows)
    t_n = sum(r["t_n"] for r in rows)
    score = pts / n if n else 0.0
    return {
        "games": n, "W": wins, "D": draws, "L": n - wins - draws,
        "score": score, "ci": wilson_ci(score, n),
        "as_p1": sum(r["points"] for r in rows if r["seat"] == 1) / max(1, sum(r["seat"] == 1 for r in rows)),
        "as_p2": sum(r["points"] for r in rows if r["seat"] == 2) / max(1, sum(r["seat"] == 2 for r in rows)),
        "t_max": max((r["t_max"] for r in rows), default=0.0),
        "t_mean": sum(r["t_sum"] for r in rows) / t_n if t_n else 0.0,
        "soft_timeouts": sum(r["soft_timeouts"] for r in rows),
        "illegal": sum(r["illegal"] for r in rows),
        "exceptions": sum(r["exceptions"] for r in rows),
        "forfeits": sum(r["forfeited"] for r in rows),
    }


# ------------------------------------------------------------------ matches

def match(a: Spec, b: Spec, seeds: list[int], rules: dict | None = None, workers: int = 4,
          soft_limit: float = constants.STEP_TIME_LIMIT, max_plies: int = constants.MAX_PLIES,
          progress: bool = True, pool=None) -> dict:
    """Play A vs B on every seed, both seat assignments (2 * len(seeds) games).

    soft_limit: use math.inf for fixed-depth runs so slow moves are never replaced by random ones.
    pool: reuse an existing Pool (from make_pool) to avoid respawn cost across many matches.
    Returns {"a": stats for A, "b": stats for B} where stats has score, ci, W/D/L, timing, strikes.
    """
    rules = rules or DEFAULT_RULES
    tasks = [(s, a, b, rules, soft_limit, max_plies) for s in seeds]
    active = pool if pool is not None else make_pool(rules, workers)
    out, t0 = [], time.perf_counter()
    try:
        for done, res in enumerate(active.imap_unordered(_play_pair, tasks), 1):
            out.append(res)
            if progress:
                games = 2 * done
                pts = sum(r["points"] for _, ra, _ in out for r in ra)
                elapsed = time.perf_counter() - t0
                eta = elapsed / done * (len(tasks) - done)
                print(f"\r  {games}/{2 * len(tasks)} games | A {100 * pts / games:5.1f}% | "
                      f"elapsed {elapsed / 60:4.1f}m | eta {eta / 60:4.1f}m   ", end="", flush=True)
    finally:
        if pool is None:
            active.close(); active.join()
    if progress:
        print()
    rows_a = [r for _, ra, _ in out for r in ra]
    rows_b = [r for _, _, rb in out for r in rb]
    return {"a": _aggregate(rows_a), "b": _aggregate(rows_b)}


def make_pool(rules: dict | None = None, workers: int = 4):
    """A spawn Pool whose workers have the rule flags set before importing any agent."""
    rules = rules or DEFAULT_RULES
    return mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(rules,))


def gauntlet(spec: Spec, opponents: list[Spec], seeds: list[int], rules: dict | None = None,
             workers: int = 4, soft_limit: float = constants.STEP_TIME_LIMIT, pool=None) -> dict:
    """Play `spec` against each opponent; return {opponent label: stats for spec} and the mean score."""
    rules = rules or DEFAULT_RULES
    active = pool if pool is not None else make_pool(rules, workers)
    try:
        results = {o.label: match(spec, o, seeds, rules, workers, soft_limit, pool=active)["a"] for o in opponents}
    finally:
        if pool is None:
            active.close(); active.join()
    results["_mean_score"] = sum(r["score"] for r in results.values()) / max(1, len(results))
    return results


def round_robin(specs: list[Spec], seeds: list[int], rules: dict | None = None, workers: int = 4,
                soft_limit: float = constants.STEP_TIME_LIMIT) -> dict:
    """Every pair of specs plays once. Returns {(label_i, label_j): stats for i} plus per-spec average score."""
    rules = rules or DEFAULT_RULES
    pool = make_pool(rules, workers)
    table, totals = {}, {s.label: [] for s in specs}
    try:
        for i in range(len(specs)):
            for j in range(i + 1, len(specs)):
                r = match(specs[i], specs[j], seeds, rules, workers, soft_limit, pool=pool)
                table[(specs[i].label, specs[j].label)] = r["a"]
                totals[specs[i].label].append(r["a"]["score"])
                totals[specs[j].label].append(r["b"]["score"])
    finally:
        pool.close(); pool.join()
    table["_avg"] = {k: sum(v) / len(v) for k, v in totals.items() if v}
    return table


def fmt(stats: dict) -> str:
    lo, hi = stats["ci"]
    return (f"{100 * stats['score']:5.1f}% [{100 * lo:4.1f}, {100 * hi:4.1f}]  "
            f"W{stats['W']} D{stats['D']} L{stats['L']}  "
            f"t_max {stats['t_max']:.2f}s mean {stats['t_mean']:.3f}s  "
            f"soft {stats['soft_timeouts']} illegal {stats['illegal']} exc {stats['exceptions']} forfeits {stats['forfeits']}")


# ------------------------------------------------------------------ smoke test

if __name__ == "__main__":
    rules = DEFAULT_RULES
    seeds = setup_seeds(0)[:8]                       # small run: 16 games
    me = Spec("agents/student_agent.py", {}, "ids")
    rnd = Spec("random_agent", {}, "random")
    print(f"{len(seeds)} seeds, rules {rules}")
    res = match(me, rnd, seeds, rules, workers=2)
    print("ids    :", fmt(res["a"]))
    print("random :", fmt(res["b"]))