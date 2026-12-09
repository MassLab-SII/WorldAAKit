from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from worldaakit import Artifact, ArtifactBundle
from worldaakit.contracts import Plan, Retry, Stage
from worldaakit._engine.execution import ExecutionContext, ExecutionEngine, StagePayload
from worldaakit._engine.stores import EvidenceStore


class RateLimitError(RuntimeError):
    pass


class ExecutionTest(unittest.TestCase):
    def test_interrupt_persists_a_cancelled_stage_before_unwinding(self):
        def interrupted(*args):
            raise KeyboardInterrupt("interrupted")

        plan = Plan("interrupt", (Stage("work", "interrupt"),))
        with tempfile.TemporaryDirectory() as directory:
            evidence = EvidenceStore(Path(directory) / "evidence", "run")
            context = ExecutionContext(plan, Path(directory), {"interrupt": interrupted}, evidence=evidence)
            with self.assertRaises(KeyboardInterrupt):
                ExecutionEngine(context).run()
            self.assertEqual(evidence.read_stage("work")["status"], "cancelled")

    def test_cancellation_is_not_retried_or_treated_as_optional_success(self):
        from worldaakit._engine.runtime import RuntimeCancelled

        def cancelled(*args):
            raise RuntimeCancelled("runtime cancelled")

        plan = Plan("cancel", (Stage("work", "cancel", optional=True, retry=Retry(attempts=3)),))
        with tempfile.TemporaryDirectory() as directory:
            result = ExecutionEngine(ExecutionContext(plan, Path(directory), {"cancel": cancelled})).run()["work"]
        self.assertEqual((result.status, result.attempts), ("cancelled", 1))
        self.assertFalse(result.successful)

    def test_nested_bundles_and_episode_artifacts_reach_the_validator(self):
        answer = Artifact("custom.answer", data="bad")
        bundle = ArtifactBundle("case", {"value": answer}).to_dict()
        containers = [Artifact("core.bundles", data=[bundle]),
                      Artifact("robot.rollout_bundle", data=bundle),
                      Artifact("core.episode_trace", data=[{
                          "turn": 0, "inputs": {"value": answer.to_dict()}, "outputs": {"value": answer.to_dict()}}])]
        for artifact in containers:
            with self.subTest(type_id=artifact.type_id), tempfile.TemporaryDirectory() as directory:
                nested = Artifact("core.bundles", data=[ArtifactBundle("case", {"nested": artifact}).to_dict()])
                plan = Plan("nested", (Stage("work", "produce", outputs={"value": "core.bundles"}),))
                context = ExecutionContext(plan, Path(directory), {"produce": lambda *args: {"value": nested}},
                                           validators={"custom.answer": lambda *args: False})
                result = ExecutionEngine(context).run()["work"]
                self.assertEqual(result.status, "failed")
                self.assertIn("validator rejected custom.answer", result.error)

    def test_retry_policy_handles_selected_transient_errors(self):
        calls = {"count": 0}

        def flaky(stage, inputs, dependencies, context):
            del stage, inputs, dependencies, context
            calls["count"] += 1
            if calls["count"] == 1:
                raise RateLimitError("slow down")
            return {"value": Artifact("core.text", data="ok")}

        plan = Plan(
            "retry",
            (
                Stage(
                    "work",
                    "flaky",
                    outputs={"value": "core.text"},
                    retry=Retry(attempts=2, on=("RateLimitError",)),
                ),
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            result = ExecutionEngine(
                ExecutionContext(plan, Path(directory), {"flaky": flaky})
            ).run()["work"]
        self.assertTrue(result.successful)
        self.assertEqual(result.attempts, 2)

    def test_cache_reuses_matching_fingerprint(self):
        calls = {"count": 0}

        def handler(stage, inputs, dependencies, context):
            del stage, inputs, dependencies, context
            calls["count"] += 1
            return StagePayload({"value": Artifact("core.text", data="ok")})

        plan = Plan(
            "cache", (Stage("work", "handler", outputs={"value": "core.text"}),)
        )
        with tempfile.TemporaryDirectory() as directory:
            evidence = EvidenceStore(Path(directory) / "evidence", "run")
            context = ExecutionContext(
                plan, Path(directory), {"handler": handler}, evidence=evidence
            )
            self.assertEqual(ExecutionEngine(context).run()["work"].status, "completed")
            self.assertEqual(ExecutionEngine(context).run()["work"].status, "cached")
        self.assertEqual(calls["count"], 1)

    def test_missing_output_fails_and_blocks_dependency(self):
        plan = Plan(
            "failure",
            (
                Stage("first", "empty", outputs={"value": "core.text"}),
                Stage(
                    "second",
                    "empty",
                    inputs={"value": "first.value"},
                    outputs={"done": "core.text"},
                ),
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            results = ExecutionEngine(
                ExecutionContext(
                    plan,
                    Path(directory),
                    {"empty": lambda *args: StagePayload()},
                )
            ).run()
        self.assertEqual(results["first"].status, "failed")
        self.assertEqual(results["second"].status, "blocked")

    def test_custom_artifact_validator_runs_after_port_validation(self):
        class Validator:
            def validate(self, artifact, context):
                del context
                return artifact.data == "accepted"

        plan = Plan(
            "validator",
            (Stage("work", "handler", outputs={"value": "custom.answer"}),),
        )
        with tempfile.TemporaryDirectory() as directory:
            result = ExecutionEngine(
                ExecutionContext(
                    plan,
                    Path(directory),
                    {
                        "handler": lambda *args: {
                            "value": Artifact("custom.answer", data="no")
                        }
                    },
                    validators={"custom.answer": Validator},
                )
            ).run()["work"]
        self.assertEqual(result.status, "failed")
        self.assertIn("validator rejected", result.error)


if __name__ == "__main__":
    unittest.main()
