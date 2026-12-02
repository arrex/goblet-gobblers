"""Resumable joint weight tuning; run from the project root with Python 3.11.

    python scripts/tune_weights.py --run results/weights --mode plan
    python scripts/tune_weights.py --run results/weights --hours 8
    python scripts/tune_weights.py --run results/weights --mode finalize --hours 8
    python scripts/tune_weights.py --run results/weights --mode status

Repeat a command to resume. Finalization permanently closes the training search.
See README.md for the protocol, budgets, interpretation, and output files.
"""

from __future__ import annotations

import argparse
import ast
import fcntl
import hashlib
import importlib.metadata
import json
import math
import multiprocessing as mp
import os
import pickle
import platform
import random
import shutil
import signal
import sqlite3
import sys
import time
from pathlib import Path

# Each worker runs one sequential game pair, not a multithreaded search.
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = (
    "threes_weight",
    "twos_weight",
    "ones_weight",
    "control_weight",
    "larges_weight",
    "mediums_weight",
    "smalls_weight",
    "vulnerable_threes_weight",
    "vulnerable_twos_weight",
)
RULES = {"allow_moves": True, "win_length": 4}
SCHEMA = 1
CREATION_OPTIONS = (
    "seed",
    "population",
    "sigma",
    "range_factor",
    "screen_setups",
    "promote",
    "finalists",
    "search_seconds",
    "budgets",
    "max_plies",
    "repeats",
    "validation_setups",
    "test_setups",
    "initial_weights",
    "opponents",
    "test_opponents",
)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def atomic_write(path, data):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def write_json(path, value):
    atomic_write(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def save_state(run, state):
    atomic_write(run / "checkpoint.pkl", pickle.dumps(state))


def default_weights(source):
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "StudentAgent")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    defaults = dict(
        zip(
            [a.arg for a in init.args.args][-len(init.args.defaults) :],
            [ast.literal_eval(v) for v in init.args.defaults],
        )
    )
    return {name: float(defaults[name]) for name in WEIGHTS}


def split_setups(seed, validation_count, test_count, snapshot):
    # Split actual (obstacle cell, removed size) categories, not seed ranges.
    sys.path.insert(0, str(snapshot))
    from helpers import new_game

    found = {}
    index = 0
    while len(found) < 48:
        _, _, obstacle, removed = new_game(index)
        found.setdefault((tuple(obstacle), removed), index)
        index += 1
    rng = random.Random(seed)
    groups = []
    for removed in range(3):
        group = [s for (_, size), s in sorted(found.items()) if size == removed]
        rng.shuffle(group)
        groups.append(group)
    # Interleaving gives every split equal numbers of each removed piece size.
    ordered = [s for group in zip(*groups) for s in group]
    return dict(
        validation=ordered[:validation_count],
        test=ordered[validation_count : validation_count + test_count],
        train=ordered[validation_count + test_count :],
    )


def make_optimizer(config, center=None, restart=0):
    import cma

    baseline = np.array([config["baseline"][name] for name in WEIGHTS])
    scale = np.maximum(np.abs(baseline), 1.0)
    initial = baseline / scale if center is None else np.array(center) / scale
    # A private RNG is pickled with the optimizer, including across partial batches.
    rng = np.random.RandomState(config["seed"] + restart + 1)
    return cma.CMAEvolutionStrategy(
        initial,
        config["sigma"],
        {
            "popsize": config["population"],
            "bounds": [-config["range_factor"], config["range_factor"]],
            "randn": rng.randn,
            "seed": config["seed"] + restart + 1,
            "verbose": -9,
            "verb_log": 0,
            "tolflatfitness": 10,
        },
    )


def initialize(run, args):
    if any(run.iterdir()):
        # The lock file is created before initialization.
        if set(p.name for p in run.iterdir()) != {"run.lock"}:
            raise ValueError("run directory is nonempty but has no checkpoint; use a new directory")
    snapshot = run / "snapshot"
    sources = sorted((ROOT / "agents").glob("*.py")) + [
        ROOT / name
        for name in (
            "constants.py",
            "helpers.py",
            "store.py",
            "runners.py",
            "world.py",
            "allowed_imports.py",
            "tuning/harness.py",
            "scripts/tune_weights.py",
        )
    ]
    originals = []
    for path in sources:
        destination = snapshot / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    baseline = default_weights((snapshot / "agents/student_agent.py").read_text())
    if args.initial_weights:
        supplied = json.loads(args.initial_weights.read_text())
        if set(supplied) != set(WEIGHTS):
            raise ValueError(
                "initial weights must be a JSON object containing all nine weight names"
            )
        baseline = {name: float(supplied[name]) for name in WEIGHTS}
    if not all(math.isfinite(v) for v in baseline.values()):
        raise ValueError("weights must be finite")
    opponents = [dict(file="agents/student_agent.py", kwargs=baseline, label="baseline")]
    heldout = []
    seen = {(ROOT / "agents/student_agent.py").resolve()}
    for category, entries, output in (
        ("opponents", args.opponents, opponents),
        ("test_opponents", args.test_opponents, heldout),
    ):
        for index, entry in enumerate(entries):
            path = Path(entry).resolve()
            if path in seen:
                raise ValueError(f"duplicate opponent: {path}")
            seen.add(path)
            destination = snapshot / category / f"{index}_{path.name}"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
            output.append(
                dict(
                    file=str(destination.relative_to(snapshot)),
                    kwargs={},
                    label=f"{category}/{path.stem}",
                )
            )
            originals.append(str(path))
    config = dict(
        schema=SCHEMA,
        baseline=baseline,
        opponents=opponents,
        test_opponents=heldout,
        seed=args.seed,
        population=args.population,
        sigma=args.sigma,
        range_factor=args.range_factor,
        screen_setups=args.screen_setups,
        promote=args.promote,
        finalists=args.finalists,
        search_seconds=args.search_seconds,
        budgets=args.budgets,
        max_plies=args.max_plies,
        repeats=args.repeats,
        splits=split_setups(args.seed, args.validation_setups, args.test_setups, snapshot),
    )
    if args.screen_setups > len(config["splits"]["train"]):
        raise ValueError("screen setups exceeds the training split")
    manifest = dict(
        config=config,
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        python=sys.version,
        numpy=np.__version__,
        cma=importlib.metadata.version("cma"),
        platform=platform.platform(),
        hostname=platform.node(),
        original_opponents=originals,
        creation_options={
            name: str(getattr(args, name))
            if isinstance(getattr(args, name), Path)
            else getattr(args, name)
            for name in CREATION_OPTIONS
        },
        hashes={
            str(p.relative_to(snapshot)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in snapshot.rglob("*.py")
        },
    )
    write_json(run / "manifest.json", manifest)
    baseline_id = digest(baseline)
    state = dict(
        schema=SCHEMA,
        phase="search",
        generation=0,
        restart=0,
        optimizer=None,
        batch=None,
        shortlist=None,
        winner=None,
        candidates={baseline_id: baseline},
        confirmed={},
        baseline_id=baseline_id,
        champion=baseline_id,
    )
    save_state(run, state)
    return state, manifest


def check_environment(manifest=None):
    if sys.version_info[:2] != (3, 11) or np.__version__.split(".")[:2] != ["1", "26"]:
        raise ValueError("use tournament-compatible Python 3.11 and NumPy 1.26")
    if manifest:
        if manifest["numpy"] != np.__version__ or manifest["cma"] != importlib.metadata.version(
            "cma"
        ):
            raise ValueError("resume requires the same NumPy and cma versions as the original run")


def verify_snapshot(run, manifest):
    for name, expected in manifest["hashes"].items():
        if hashlib.sha256((run / "snapshot" / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"snapshot was modified: {name}")
    expected = manifest["hashes"]["scripts/tune_weights.py"]
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != expected:
        raise ValueError(
            "tuner code changed; resume with the frozen snapshot/scripts/tune_weights.py"
        )


def worker_init(snapshot):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    sys.path.insert(0, snapshot)
    sys.path.insert(0, str(Path(snapshot) / "tuning"))
    os.chdir(snapshot)
    import constants

    constants.configure_rules(**RULES)


def play_pair(job):
    """Each task runs two complete games; budgets apply equally to both agents."""
    import harness

    seed = job["seed"]
    os.environ["BASELINE_SEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    class BudgetRunner(harness.VariantRunner):
        def start(self, seat, rules):
            super().start(seat, rules)
            module = sys.modules[type(self.agent).__module__]
            if hasattr(self.agent, "cutoff"):
                self.agent.cutoff = job["budget"]
            elif hasattr(module, "TIME_CAP"):
                module.TIME_CAP = job["budget"]
            elif self.spec.label == "candidate":
                raise ValueError("candidate agent must support a cutoff attribute")
            rng = getattr(self.agent, "rng", None)
            if isinstance(rng, np.random.Generator):
                self.agent.rng = np.random.default_rng(seed * 2 + seat)
            elif isinstance(rng, random.Random):
                rng.seed(seed * 2 + seat)

    a = harness.Spec(job["candidate_file"], job["weights"], "candidate")
    opponent = job["opponent"]
    b = harness.Spec(opponent["file"], opponent["kwargs"], opponent["label"])
    start = time.perf_counter()
    rows_a, rows_b = [], []
    for first, second, seat_a in ((a, b, 1), (b, a, 2)):
        rec = harness.World(
            seed,
            BudgetRunner(first),
            BudgetRunner(second),
            **RULES,
            soft_limit=2.0,
            max_plies=job["max_plies"],
        ).play()
        if rec.load_error:
            raise RuntimeError(f"agent failed to load: {rec.load_error}")
        rows_a.append(harness._summarize(rec, seat_a))
        rows_b.append(harness._summarize(rec, 3 - seat_a))
    return dict(a=rows_a, b=rows_b, seconds=time.perf_counter() - start)


class BudgetExpired(Exception):
    pass


class Evaluator:
    def __init__(self, run, config, deadline, workers):
        self.run, self.config, self.deadline, self.workers = run, config, deadline, workers
        self.db = sqlite3.connect(run / "games.sqlite3")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS pairs (key TEXT PRIMARY KEY, job TEXT, result TEXT)"
        )
        self.pool = None

    def close(self):
        if self.pool:
            self.pool.terminate()
            self.pool.join()
            self.pool = None
        self.db.close()

    def jobs(self, stage, candidates, seeds, budgets, opponents):
        jobs = []
        for candidate_id, weights in candidates.items():
            for budget in budgets:
                for opponent in opponents:
                    spec = dict(opponent)
                    for seed in seeds:
                        for repeat in range(self.config["repeats"]):
                            jobs.append(
                                dict(
                                    stage=stage,
                                    candidate_id=candidate_id,
                                    weights=weights,
                                    candidate_file="agents/student_agent.py",
                                    opponent=spec,
                                    seed=seed,
                                    budget=budget,
                                    repeat=repeat,
                                    max_plies=self.config["max_plies"],
                                )
                            )
        # Interleave candidates to reduce correlation with host load and temperature.
        random.Random(self.config["seed"] + sum(stage.encode())).shuffle(jobs)
        return jobs

    def evaluate(self, stage, candidates, seeds, budgets, opponents):
        jobs = self.jobs(stage, candidates, seeds, budgets, opponents)
        results = {}
        missing = []
        for job in jobs:
            key = digest(job)
            row = self.db.execute("SELECT result FROM pairs WHERE key=?", (key,)).fetchone()
            if row:
                results[key] = json.loads(row[0])
            else:
                missing.append((key, job))
        print(
            f"{stage}: {len(results)}/{len(jobs)} pairs saved; {self.workers} workers", flush=True
        )
        active = {}
        completed = len(results)
        last_report = time.monotonic()
        while missing or active:
            expired = time.monotonic() >= self.deadline
            # Save ready pairs before honoring the deadline or submitting more work.
            for key, (future, job) in list(active.items()):
                if future.ready():
                    result = future.get()
                    self.db.execute(
                        "INSERT INTO pairs VALUES (?,?,?)", (key, canonical(job), canonical(result))
                    )
                    self.db.commit()
                    results[key] = result
                    del active[key]
                    completed += 1
            if expired or time.monotonic() >= self.deadline:
                raise BudgetExpired
            while missing and len(active) < self.workers:
                if self.pool is None:
                    self.pool = mp.get_context("spawn").Pool(
                        self.workers,
                        initializer=worker_init,
                        initargs=(str(self.run / "snapshot"),),
                        maxtasksperchild=8,
                    )
                key, job = missing.pop()
                active[key] = (self.pool.apply_async(play_pair, (job,)), job)
            if time.monotonic() - last_report >= 20:
                elapsed = sum(result["seconds"] for result in results.values())
                average = elapsed / max(1, completed)
                eta = average * (len(jobs) - completed) / self.workers
                print(
                    f"  {completed}/{len(jobs)} pairs; estimated remaining {eta / 60:.1f} min",
                    flush=True,
                )
                last_report = time.monotonic()
            if active:
                time.sleep(0.1)
        return {
            candidate_id: summarize(
                [(job, results[digest(job)]) for job in jobs if job["candidate_id"] == candidate_id]
            )
            for candidate_id in candidates
        }


def summarize(pairs):
    rows = [row for _, result in pairs for row in result["a"]]
    games = len(rows)
    score = sum(row["points"] for row in rows) / games
    problems = {
        name: sum(row[name] for row in rows)
        for name in ("soft_timeouts", "illegal", "exceptions", "forfeited")
    }
    penalty = min(1.0, sum(problems.values()) / games)
    # Equal opponent/budget schedules give the aggregate equal weighting per stratum.
    by_setup = {}
    strata = {}
    opponent_problems = 0
    for job, result in pairs:
        points = [row["points"] for row in result["a"]]
        by_setup.setdefault(str(job["seed"]), []).extend(points)
        label = f"{job['opponent']['label']} @ {job['budget']}s"
        strata.setdefault(label, []).extend(points)
        opponent_problems += sum(row[name] for row in result["b"] for name in problems)
    return dict(
        games=games,
        score=score,
        loss=1 - score + penalty,
        W=sum(row["points"] == 1 for row in rows),
        D=sum(row["points"] == 0.5 for row in rows),
        L=sum(row["points"] == 0 for row in rows),
        problems=problems,
        opponent_problems=opponent_problems,
        setup_scores={seed: float(np.mean(points)) for seed, points in by_setup.items()},
        strata={label: float(np.mean(points)) for label, points in strata.items()},
    )


def ranking(scores, baseline_id):
    # Prefer the baseline on exact ties; its settings require no change.
    return sorted(scores, key=lambda key: (scores[key]["loss"], key != baseline_id, key))


def export_leaderboard(run, state):
    ordered = ranking(state["confirmed"], state["baseline_id"])
    write_json(
        run / "leaderboard.json",
        [
            dict(candidate_id=key, weights=state["candidates"][key], **state["confirmed"][key])
            for key in ordered
        ],
    )
    write_json(run / "best_training_weights.json", state["candidates"][state["champion"]])


def search(run, state, config, evaluator, max_generations):
    if state["phase"] != "search":
        raise ValueError("finalization has frozen this run; search cannot resume")
    baseline_id = state["baseline_id"]
    if baseline_id not in state["confirmed"]:
        scores = evaluator.evaluate(
            "confirm",
            {baseline_id: config["baseline"]},
            config["splits"]["train"],
            [config["search_seconds"]],
            config["opponents"],
        )
        state["confirmed"].update(scores)
        save_state(run, state)
        export_leaderboard(run, state)
    while state["generation"] < max_generations:
        if time.monotonic() >= evaluator.deadline:
            raise BudgetExpired
        if state["batch"] is None:
            optimizer = (
                pickle.loads(state["optimizer"]) if state["optimizer"] else make_optimizer(config)
            )
            if optimizer.stop():
                # Flat scores are common in games. Restart instead of claiming convergence.
                state["restart"] += 1
                center = [state["candidates"][state["champion"]][name] for name in WEIGHTS]
                optimizer = make_optimizer(config, center, state["restart"])
            vectors = [list(map(float, vector)) for vector in optimizer.ask()]
            scale = np.maximum(np.abs([config["baseline"][name] for name in WEIGHTS]), 1.0)
            ids = []
            for vector in vectors:
                weights = dict(zip(WEIGHTS, map(float, np.array(vector) * scale)))
                key = digest(weights)
                state["candidates"][key] = weights
                ids.append(key)
            seeds = list(config["splits"]["train"])
            random.Random(config["seed"] + state["generation"]).shuffle(seeds)
            state["batch"] = dict(vectors=vectors, ids=ids, seeds=seeds[: config["screen_setups"]])
            state["optimizer"] = optimizer.pickle_dumps()
            save_state(run, state)
        batch = state["batch"]
        candidates = {key: state["candidates"][key] for key in batch["ids"]}
        candidates[state["champion"]] = state["candidates"][state["champion"]]
        scores = evaluator.evaluate(
            f"screen:{state['generation']}",
            candidates,
            batch["seeds"],
            [config["search_seconds"]],
            config["opponents"],
        )
        promoted = ranking({key: scores[key] for key in batch["ids"]}, baseline_id)[
            : config["promote"]
        ]
        confirmed = evaluator.evaluate(
            "confirm",
            {key: state["candidates"][key] for key in promoted},
            config["splits"]["train"],
            [config["search_seconds"]],
            config["opponents"],
        )
        state["confirmed"].update(confirmed)
        optimizer = pickle.loads(state["optimizer"])
        optimizer.tell(batch["vectors"], [scores[key]["loss"] for key in batch["ids"]])
        state["optimizer"] = optimizer.pickle_dumps()
        state["champion"] = ranking(state["confirmed"], baseline_id)[0]
        state["generation"] += 1
        state["batch"] = None
        save_state(run, state)
        export_leaderboard(run, state)
        champion = state["confirmed"][state["champion"]]
        print(
            f"Generation {state['generation']}: best training score {champion['score']:.1%}; "
            f"{champion['games']} games; not yet validated",
            flush=True,
        )


def paired_report(scores, winner, baseline, seed):
    a, b = scores[winner], scores[baseline]
    setups = sorted(a["setup_scores"])
    differences = np.array([a["setup_scores"][s] - b["setup_scores"][s] for s in setups])
    rng = np.random.default_rng(seed)
    bootstraps = rng.choice(differences, size=(10000, len(differences))).mean(axis=1)
    interval = list(map(float, np.quantile(bootstraps, [0.025, 0.975])))
    clean = not any(a["problems"].values()) and not a["opponent_problems"]
    return dict(
        score_difference=float(differences.mean()),
        bootstrap_95_interval=interval,
        setup_clusters=len(setups),
        selected_is_baseline=winner == baseline,
        improvement_supported=winner != baseline and interval[0] > 0 and clean,
        interpretation="Paired bootstrap over setup categories, not independent games. "
        "Small samples and symmetric boards limit certainty; "
        "this does not prove global optimality or tournament strength.",
    )


def finalize(run, state, config, evaluator):
    baseline = state["baseline_id"]
    if state["phase"] == "search":
        if not state["confirmed"] or state["generation"] == 0:
            raise ValueError("complete at least one generation before finalizing")
        top = [key for key in ranking(state["confirmed"], baseline) if key != baseline]
        state["shortlist"] = [baseline] + top[: config["finalists"]]
        state["phase"] = "validation"
        save_state(run, state)
    if state["phase"] == "validation":
        scores = evaluator.evaluate(
            "validation",
            {key: state["candidates"][key] for key in state["shortlist"]},
            config["splits"]["validation"],
            config["budgets"],
            config["opponents"],
        )
        state["winner"] = ranking(scores, baseline)[0]
        state["validation"] = scores
        state["phase"] = "test"
        save_state(run, state)
        write_json(run / "validation.json", scores)
    if state["phase"] == "test":
        candidates = {key: state["candidates"][key] for key in (baseline, state["winner"])}
        scores = evaluator.evaluate(
            "test",
            candidates,
            config["splits"]["test"],
            config["budgets"],
            config["opponents"] + config["test_opponents"],
        )
        report = dict(
            selected_weights=state["candidates"][state["winner"]],
            selected_id=state["winner"],
            baseline_id=baseline,
            results=scores,
            comparison=paired_report(scores, state["winner"], baseline, config["seed"]),
        )
        write_json(run / "selected_weights.json", report["selected_weights"])
        write_json(run / "final_report.json", report)
        state["phase"] = "complete"
        save_state(run, state)
    print(f"Final evaluation {state['phase']}; see {run / 'final_report.json'}", flush=True)


def parser():
    result = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    result.add_argument("--run", type=Path, required=True)
    result.add_argument(
        "--mode", choices=("search", "finalize", "status", "plan"), default="search"
    )
    result.add_argument(
        "--hours", type=float, default=8, help="wall-clock budget for this invocation"
    )
    result.add_argument(
        "--workers", type=int, default=4, help="search workers; start with 4 on desktop"
    )
    result.add_argument("--validation-workers", type=int, default=2)
    result.add_argument(
        "--generations",
        type=int,
        default=100,
        help="total generation target; may be raised on resume",
    )
    result.add_argument("--seed", type=int, default=20261202)
    result.add_argument("--population", type=int, default=8)
    result.add_argument("--promote", type=int, default=2)
    result.add_argument("--screen-setups", type=int, default=4)
    result.add_argument("--validation-setups", type=int, default=12)
    result.add_argument("--test-setups", type=int, default=12)
    result.add_argument("--finalists", type=int, default=3, help="challengers plus the baseline")
    result.add_argument("--search-seconds", type=float, default=1.9)
    result.add_argument("--budgets", type=float, nargs="+", default=[1.0, 1.5, 1.9])
    result.add_argument("--sigma", type=float, default=0.5)
    result.add_argument("--range-factor", type=float, default=4.0)
    result.add_argument(
        "--repeats", type=int, default=1, help="repeated seat-swapped pairs per setup"
    )
    result.add_argument(
        "--max-plies", type=int, default=100, help="100 for real runs; shorten only for smoke tests"
    )
    result.add_argument("--initial-weights", type=Path)
    result.add_argument(
        "--opponents", nargs="*", default=["backtest/pvs_agent.py", "backtest/alphabeta_agent.py"]
    )
    result.add_argument("--test-opponents", nargs="*", default=["backtest/mtdf_agent.py"])
    return result


def validate_args(args):
    if not math.isfinite(args.hours) or args.hours <= 0:
        raise ValueError("hours must be positive and finite")
    if (
        min(
            args.workers,
            args.validation_workers,
            args.generations,
            args.repeats,
            args.screen_setups,
            args.finalists,
            args.max_plies,
        )
        < 1
    ):
        raise ValueError("counts and workers must be positive")
    if args.max_plies > 100:
        raise ValueError("max plies must not exceed the tournament's 100-ply limit")
    if args.population < 4 or not 1 <= args.promote <= args.population:
        raise ValueError("population must be >=4 and promote must be between 1 and population")
    if any(n < 3 or n % 3 for n in (args.validation_setups, args.test_setups)):
        raise ValueError("validation and test counts must be positive multiples of 3")
    if args.validation_setups + args.test_setups > 45:
        raise ValueError("reserve at least 3 training setups")
    if not all(math.isfinite(s) and 0 < s <= 1.9 for s in [args.search_seconds] + args.budgets):
        raise ValueError("search budgets must be in (0, 1.9] seconds")
    if len(set(args.budgets)) != len(args.budgets):
        raise ValueError("duplicate validation budgets")
    if not math.isfinite(args.sigma) or args.sigma <= 0:
        raise ValueError("sigma must be positive and finite")
    if not math.isfinite(args.range_factor) or args.range_factor <= 1:
        raise ValueError("range factor must be finite and greater than 1")
    if not 0 <= args.seed < 2**32 - 100000:
        raise ValueError("seed must be between 0 and 2**32-100001")


def print_plan(config, state):
    pool = len(config["opponents"])
    print(f"Phase {state['phase']}; completed generations {state['generation']}")
    print(
        f"Setups: {len(config['splits']['train'])} train / "
        f"{len(config['splits']['validation'])} validation / {len(config['splits']['test'])} test"
    )
    print(f"Opponent pool: {[o['label'] for o in config['opponents']]}")
    print(
        f"Screen games/generation (including incumbent): "
        f"{(config['population'] + 1) * config['screen_setups'] * pool * 2 * config['repeats']}"
    )
    print(
        f"Confirmation games/new promoted candidate: "
        f"{len(config['splits']['train']) * pool * 2 * config['repeats']}"
    )
    print(f"Final budgets: {config['budgets']}; max plies {config['max_plies']}")
    if state["confirmed"]:
        champion = state["confirmed"][state["champion"]]
        print(f"Best confirmed training score: {champion['score']:.1%}; provisional")


def stop_run(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    arguments = parser()
    args = arguments.parse_args(argv)
    evaluator = None
    previous_sigterm = signal.signal(signal.SIGTERM, stop_run)
    try:
        validate_args(args)
        check_environment()
        run = args.run.resolve()
        run.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(run / "matplotlib-cache"))
        with (run / "run.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("another tuner is already using this run directory") from exc
            if (run / "checkpoint.pkl").exists():
                state = pickle.loads((run / "checkpoint.pkl").read_bytes())
                manifest = json.loads((run / "manifest.json").read_text())
                if state["schema"] != SCHEMA or manifest["config"]["schema"] != SCHEMA:
                    raise ValueError("unsupported checkpoint schema")
                check_environment(manifest)
                verify_snapshot(run, manifest)
                explicit = {
                    token.split("=", 1)[0]
                    for token in (sys.argv[1:] if argv is None else argv)
                    if token.startswith("--")
                }
                for name in CREATION_OPTIONS:
                    value = getattr(args, name)
                    if isinstance(value, Path):
                        value = str(value)
                    if (
                        "--" + name.replace("_", "-") in explicit
                        and value != manifest["creation_options"][name]
                    ):
                        raise ValueError(
                            f"--{name.replace('_', '-')} is frozen for this run; use a new run directory"
                        )
            elif args.mode == "status":
                raise ValueError("no checkpoint exists")
            else:
                state, manifest = initialize(run, args)
            config = manifest["config"]
            print_plan(config, state)
            if args.mode in ("plan", "status"):
                return 0
            workers = args.workers if args.mode == "search" else args.validation_workers
            invocation = dict(
                utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                hostname=platform.node(),
                platform=platform.platform(),
                workers=workers,
                hours=args.hours,
                mode=args.mode,
                python=sys.version,
                numpy=np.__version__,
            )
            with (run / "invocations.jsonl").open("a") as stream:
                stream.write(canonical(invocation) + "\n")
            evaluator = Evaluator(run, config, time.monotonic() + args.hours * 3600, workers)
            try:
                if args.mode == "search":
                    search(run, state, config, evaluator, args.generations)
                else:
                    finalize(run, state, config, evaluator)
            except (BudgetExpired, KeyboardInterrupt):
                print(
                    "Stopped; completed pairs and optimizer checkpoints are saved. "
                    "Repeat the command to resume.",
                    flush=True,
                )
            finally:
                evaluator.close()
                evaluator = None
    except (ValueError, FileNotFoundError, ImportError) as exc:
        arguments.error(str(exc))
    finally:
        if evaluator:
            evaluator.close()
        signal.signal(signal.SIGTERM, previous_sigterm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
