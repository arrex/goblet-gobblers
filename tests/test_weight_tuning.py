"""Protocol checks: optimizer continuity, durable pairs, and held-out isolation."""

import json
import pickle
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import tune_weights as tuner


class WeightTuningTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.run = Path(self.temporary.name)
        self.baseline = tuner.default_weights((tuner.ROOT / "agents/student_agent.py").read_text())

    def config(self):
        return dict(
            baseline=self.baseline,
            seed=42,
            sigma=0.5,
            population=4,
            range_factor=4,
            repeats=1,
            max_plies=100,
            splits=dict(train=[1], validation=[2, 3, 4], test=[5, 6, 7]),
            opponents=[
                dict(file="agents/student_agent.py", kwargs=self.baseline, label="baseline")
            ],
            test_opponents=[dict(file="unseen.py", kwargs={}, label="unseen")],
            budgets=[1.0, 1.5, 1.9],
            finalists=1,
            search_seconds=1.9,
        )

    def test_setup_categories_are_disjoint_and_stratified(self):
        splits = tuner.split_setups(42, 12, 12, tuner.ROOT)
        from helpers import new_game

        categories = {}
        for name, seeds in splits.items():
            categories[name] = {(tuple(new_game(s)[2]), new_game(s)[3]) for s in seeds}
            self.assertEqual(len(categories[name]), len(seeds))
            counts = [sum(new_game(s)[3] == size for s in seeds) for size in range(3)]
            self.assertEqual(len(set(counts)), 1)
        self.assertEqual(len(set.union(*categories.values())), 48)
        self.assertTrue(categories["train"].isdisjoint(categories["validation"]))
        self.assertTrue(categories["train"].isdisjoint(categories["test"]))
        self.assertTrue(categories["validation"].isdisjoint(categories["test"]))

    def test_optimizer_pickle_preserves_future_proposals(self):
        optimizer = tuner.make_optimizer(self.config())
        vectors = optimizer.ask()
        restored = pickle.loads(optimizer.pickle_dumps())
        losses = [sum(float(v) ** 2 for v in vector) for vector in vectors]
        optimizer.tell(vectors, losses)
        restored.tell(vectors, losses)
        np.testing.assert_array_equal(optimizer.ask(), restored.ask())

    def test_pair_cache_survives_relocation_and_deadline(self):
        config = self.config()
        candidates = {"a": self.baseline}
        evaluator = tuner.Evaluator(self.run, config, time.monotonic() - 1, 2)
        jobs = evaluator.jobs("validation", candidates, [2], [1.9], config["opponents"])
        row = dict(points=0.5, soft_timeouts=0, illegal=0, exceptions=0, forfeited=False)
        result = dict(a=[row, row], b=[row, row], seconds=1)
        evaluator.db.execute(
            "INSERT INTO pairs VALUES (?,?,?)",
            (tuner.digest(jobs[0]), tuner.canonical(jobs[0]), tuner.canonical(result)),
        )
        evaluator.db.commit()
        # Cached work is available even if no compute budget remains.
        scores = evaluator.evaluate("validation", candidates, [2], [1.9], config["opponents"])
        self.assertEqual(scores["a"]["games"], 2)
        with self.assertRaises(tuner.BudgetExpired):
            evaluator.evaluate("test", candidates, [5], [1.9], config["opponents"])
        evaluator.close()
        other_run = self.run / "relocated"
        other_run.mkdir()
        other = tuner.Evaluator(other_run, config, time.monotonic(), 1)
        self.addCleanup(other.close)
        self.assertEqual(
            jobs, other.jobs("validation", candidates, [2], [1.9], config["opponents"])
        )

    def test_finalization_freezes_selection_before_touching_test_set(self):
        config = self.config()
        challenger = self.baseline | {"twos_weight": 125.0}
        state = dict(
            schema=1,
            phase="search",
            generation=1,
            baseline_id="base",
            confirmed={"base": {"loss": 0.5}, "new": {"loss": 0.4}},
            candidates={"base": self.baseline, "new": challenger},
        )
        calls = []

        class FakeEvaluator:
            def evaluate(inner, stage, candidates, seeds, budgets, opponents):
                calls.append((stage, seeds, opponents))
                if stage == "test":
                    self.assertEqual(state["phase"], "test")
                    self.assertEqual(state["winner"], "new")
                    self.assertEqual(set(candidates), {"base", "new"})
                scores = {}
                for key in candidates:
                    # The selected candidate loses on test; test must not reselect.
                    score = 0.5 if key == "base" else (0.8 if stage == "validation" else 0.2)
                    scores[key] = dict(
                        loss=1 - score,
                        score=score,
                        setup_scores={str(s): score for s in seeds},
                        problems={"illegal": 0},
                        opponent_problems=0,
                    )
                return scores

        tuner.finalize(self.run, state, config, FakeEvaluator())
        self.assertEqual(state["winner"], "new")
        self.assertEqual(state["phase"], "complete")
        self.assertEqual(
            [(stage, seeds) for stage, seeds, _ in calls],
            [("validation", [2, 3, 4]), ("test", [5, 6, 7])],
        )
        self.assertEqual(len(calls[0][2]), 1)
        self.assertEqual(len(calls[1][2]), 2)
        tuner.finalize(self.run, state, config, FakeEvaluator())
        self.assertEqual(len(calls), 2)
        with self.assertRaises(ValueError):
            tuner.search(self.run, state, config, FakeEvaluator(), 2)
        report = json.loads((self.run / "final_report.json").read_text())
        self.assertFalse(report["comparison"]["improvement_supported"])

    def test_active_pairs_are_saved_before_budget_stop(self):
        config = self.config()
        evaluator = tuner.Evaluator(self.run, config, time.monotonic() + 1, 1)
        self.addCleanup(evaluator.close)
        row = dict(points=0.5, soft_timeouts=0, illegal=0, exceptions=0, forfeited=False)

        class Future:
            def ready(inner):
                return True

            def get(inner):
                evaluator.deadline = 0
                return dict(a=[row, row], b=[row, row], seconds=1)

        class Pool:
            def apply_async(inner, function, args):
                return Future()

        evaluator.pool = Pool()
        try:
            with patch.object(tuner.time, "sleep"):
                evaluator.evaluate(
                    "screen:0", {"a": self.baseline}, [1, 2], [1.9], config["opponents"]
                )
        except tuner.BudgetExpired:
            pass
        finally:
            evaluator.pool = None
        self.assertGreaterEqual(evaluator.db.execute("SELECT count(*) FROM pairs").fetchone()[0], 1)


if __name__ == "__main__":
    unittest.main()
