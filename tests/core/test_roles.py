"""Private benchmark scorer lifecycle, persistence and environment isolation."""
import json
from pathlib import Path
import tempfile
import unittest

from role_fixtures import EchoModel, FixtureJudge, JudgedEcho
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner


class ScoringTest(unittest.TestCase):
    def setUp(self):
        FixtureJudge.calls = FixtureJudge.closes = 0

    def runner(self, directory, **options):
        registry = Registry()
        registry.register_model(EchoModel, source="test")
        registry.register_benchmark(JudgedEcho, source="test")
        return EvaluationRunner(model=EchoModel.id, benchmark=JudgedEcho.id, output_dir=directory,
                                registry=registry, **options)

    def test_scoring_and_rescoring_use_private_backend_and_saved_answers(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(directory)
            self.assertNotIn(FixtureJudge.id, runner.registry.model_ids())
            first = runner.run()
            self.assertTrue(first["success"])
            self.assertAlmostEqual(first["metrics"]["score"], (1/5 + 1 + 1/4 + 1)/2)
            self.assertEqual((FixtureJudge.calls, FixtureJudge.closes), (2, 1))
            # A separate scoring experiment explicitly replays the archived generator outputs.
            second = self.runner(directory, benchmark_options={"scale": 2}, predictions_from=runner.run_dir,
                                 record_dir=Path(directory) / "rescored", history_root=Path(directory) / "rescore-history").run()
            self.assertAlmostEqual(second["metrics"]["score"], first["metrics"]["score"] * 2)
            self.assertEqual(FixtureJudge.calls, 4)

    def test_unconfigured_scorer_blocks_scoring_only(self):
        with tempfile.TemporaryDirectory() as directory:
            options = {"judge": "unavailable"}
            plan = self.runner(directory, benchmark_options=options).plan(write=False)
            self.assertEqual(plan.status, "blocked")
            self.assertIn("unavailable", str(plan.reasons))
            runner = self.runner(directory, benchmark_options=options, stop_after="predict")
            self.assertTrue(runner.run()["success"])

    def test_isolated_judge_runs_in_its_own_process_in_batches(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "judge.jsonl"
            runner = self.runner(directory, benchmark_options={"judge": {"model": "isolated-judge", "options": {"log": str(log)}}})
            result = runner.run()
            self.assertTrue(result["success"], result["stages"]["evaluate"].get("error"))
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual([row["event"] for row in rows], ["start", "predict", "predict"])
            self.assertEqual(len({row["pid"] for row in rows}), 1)
            self.assertNotIn(None, {row["pid"] for row in rows})
            import os
            self.assertNotEqual(rows[0]["pid"], os.getpid())
            self.assertEqual(FixtureJudge.calls, 0)  # answered by the worker, not this process
