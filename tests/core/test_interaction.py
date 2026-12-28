"""Benchmark-driven multi-turn interaction: ``turns()``, the ``Model`` handle, turn replay."""
import json
from pathlib import Path
import tempfile
import unittest

from worldaakit import Artifact, ArtifactBundle, BenchmarkAdapter, ModelAdapter
from worldaakit.options import Option
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner


def log(context, kind, **values):
    with (Path(context.run_dir) / "events.jsonl").open("a") as stream:
        stream.write(json.dumps({"kind": kind, **values}) + "\n")


PROTOCOL = {"protocol": "test.chunked",
            "inputs": {"value": "core.number", "prompt": "core.text?"},
            "outputs": {"value": "core.number"},
            "parameters": {"type": "object", "additionalProperties": False,
                           "properties": {"scale": {"type": "number", "default": 2}}}}


class Doubler(ModelAdapter):
    """Stateless: every turn is a complete call."""
    id = "doubler"
    endpoints = {"default": {**PROTOCOL, "constraints": {"max_frames": 2}}}
    options = {"failure_file": Option(scope="runtime")}

    def predict(self, request):
        log(self.context, "call", model=self.id, case=request.case_id, turn=request.turn)
        failure = self.options.get("failure_file")
        if failure and Path(failure).exists() and request.turn == 2:
            raise ValueError("deliberate turn failure")
        return {"value": request.inputs["value"].data * request.parameters["scale"]}


class Memory(Doubler):
    """Stateful: the answer depends on every earlier turn of the episode."""
    id = "memory"
    endpoints = {"default": {**PROTOCOL, "stateful": True}}

    def reset(self, session_id):
        self.total = 0

    def predict(self, request):
        log(self.context, "call", model=self.id, case=request.case_id, turn=request.turn)
        failure = self.options.get("failure_file")
        if failure and Path(failure).exists() and request.turn == 2:
            raise ValueError("deliberate turn failure")
        self.total += request.inputs["value"].data
        return {"value": self.total}


class Chunked(BenchmarkAdapter):
    id = "chunked"
    protocol = "test.chunked"
    inputs = {"value": "core.number", "prompt": "core.text?"}
    outputs = {"value": "core.number"}
    rollout_outputs = {"final": "core.number?"}
    options = {"steps": Option(), "undeclared": Option()}

    def cases(self, context):
        yield self.case("a", inputs={"value": 1}, parameters={"horizon": 10})

    def turns(self, case, context):
        chunk = context.endpoint.constraints.get("max_frames", 1)
        value = case.inputs["value"].data
        try:
            for _ in range(self.options.get("steps", 3)):
                answer = yield {"value": value, "prompt": f"chunk of {chunk}",
                                **({"extra": 1} if self.options.get("undeclared") else {})}
                value = answer.outputs["value"].data
            return {"final": value}
        finally:
            log(context, "closed", case=case.id)

    def evaluate(self, cases, predictions, context):
        trace = predictions[0].outputs.get("episode_trace")  # absent when rollout() owns the episode
        final = predictions[0].outputs.get("final")
        return {"final": final.data if final is not None else -1,
                "turns": trace.metadata["turns"] if trace else -1,
                "truncated": float(trace.metadata["truncated"]) if trace else -1}


class Overriding(Chunked):
    """A benchmark that owns its episode through the model handle."""
    id = "overriding"

    def rollout(self, case, model, context):
        first = model.invoke({"value": 1}, turn=0)
        second = model.invoke({"value": first.outputs["value"].data}, turn=1, parameters={"scale": 10})
        return ArtifactBundle(case.id, {"final": Artifact("core.number", data=second.outputs["value"].data)})


class InteractionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.registry = Registry()
        for model in (Doubler, Memory):
            self.registry.register_model(model, source="fixture")
        for benchmark in (Chunked, Overriding):
            self.registry.register_benchmark(benchmark, source="fixture")

    def tearDown(self):
        self.temp.cleanup()

    def runner(self, model=Doubler, benchmark=Chunked, *, model_options=None, benchmark_options=None, **kwargs):
        return EvaluationRunner(model=model.id, benchmark=benchmark.id, registry=self.registry,
                                output_dir=self.root / "runs", model_options=model_options or {},
                                benchmark_options=benchmark_options or {}, **kwargs)

    def events(self, runner, kind):
        rows = [json.loads(line) for line in (runner.run_dir / "events.jsonl").read_text().splitlines()]
        return [row for row in rows if row["kind"] == kind]

    def test_turns_drive_the_model_and_return_the_declared_outputs(self):
        runner = self.runner()
        report = runner.run()
        self.assertTrue(report["success"], report["stages"])
        self.assertEqual(report["metrics"], {"final": 8.0, "turns": 3.0, "truncated": 0.0})
        self.assertEqual([row["turn"] for row in self.events(runner, "call")], [0, 1, 2])
        self.assertEqual(len(self.events(runner, "closed")), 1)
        record, = (runner.run_dir / "rollouts").glob("*/completed/*.json")
        bundle = json.loads(record.read_text())
        self.assertEqual(bundle["provenance"]["replayed"], 0)
        trace = bundle["outputs"]["episode_trace"]["data"]
        self.assertEqual([turn["turn"] for turn in trace], [0, 1, 2])
        self.assertEqual(set(trace[1]["inputs"]["prompt"]), {"type_id", "sha256"})  # inputs by digest
        self.assertEqual(trace[2]["outputs"]["value"]["data"], 8)

    def test_equivalent_limits_resume_and_replay_without_changing_the_recorded_input(self):
        first = self.runner(benchmark_options={"limit": "2"})
        self.assertTrue(first.run()["success"])
        record = json.loads((first.run_dir / "evidence/provenance.json").read_text())
        self.assertEqual(record["benchmark_options"], {"limit": "2"})
        self.assertEqual(record["cache_contexts"]["cases"]["options"], {"limit": 2})
        resumed = self.runner(benchmark_options={"limit": 2})
        self.assertEqual(resumed.config_fingerprint, first.config_fingerprint)
        self.assertEqual({s["status"] for s in resumed.run()["stages"].values()}, {"cached"})

        def replay(limit):
            return self.runner(benchmark_options={"limit": limit}, predictions_from=first.run_dir,
                               reuse_results=False).run()

        result = replay(2)
        self.assertTrue(result["success"], result["stages"])
        self.assertEqual(result["stages"]["predict"]["status"], "cached")
        self.assertEqual(result["stages"]["evaluate"]["status"], "completed")
        self.assertEqual(replay(3)["stages"]["predict"]["status"], "failed")

    def test_stateless_turns_are_replayed_after_a_failed_turn(self):
        failure = self.root / "fail"
        failure.write_text("")
        runner = self.runner(model_options={"failure_file": str(failure)}, reuse_results=True)
        self.assertFalse(runner.run()["success"])
        self.assertEqual([row["turn"] for row in self.events(runner, "call")], [0, 1, 2])
        self.assertEqual(len(list((runner.run_dir / "rollouts").glob("*/turns/*.json"))), 2)
        failure.unlink()
        report = runner.run()  # a new run directory: only the failed turn is called again
        self.assertTrue(report["success"], report["stages"])
        self.assertEqual([row["turn"] for row in self.events(runner, "call")], [2])
        record, = (runner.run_dir / "rollouts").glob("*/completed/*.json")
        self.assertEqual(json.loads(record.read_text())["provenance"]["replayed"], 2)
        # A later run in the same output directory reuses the whole episode.
        later = self.runner(model_options={"failure_file": str(failure)}, reuse_results=True)
        self.assertTrue(later.run()["success"])
        self.assertFalse((later.run_dir / "events.jsonl").exists())

    def test_stateful_endpoints_replay_whole_episodes_only(self):
        failure = self.root / "fail"
        failure.write_text("")
        runner = self.runner(Memory, model_options={"failure_file": str(failure)}, reuse_results=True)
        self.assertFalse(runner.run()["success"])
        self.assertFalse(list((runner.run_dir / "rollouts").glob("*/turns/*.json")))
        failure.unlink()
        report = runner.run()  # memory cannot be rebuilt from records: every turn is called again
        self.assertTrue(report["success"], report["stages"])
        self.assertEqual([row["turn"] for row in self.events(runner, "call")], [0, 1, 2])
        self.assertEqual(report["metrics"]["final"], 4.0)  # 1, 1+1, 2+2 with memory

    def test_max_turns_and_horizon_truncate_and_release_the_benchmark(self):
        runner = self.runner(benchmark_options={"steps": 10, "max_turns": 2})
        report = runner.run()
        self.assertTrue(report["success"], report["stages"])
        self.assertEqual(report["metrics"], {"final": -1.0, "turns": 2.0, "truncated": 1.0})
        self.assertEqual(len(self.events(runner, "closed")), 1)
        runner = self.runner(benchmark_options={"steps": 20}, reuse_results=False)
        self.assertEqual(runner.run()["metrics"]["turns"], 10.0)
        report = self.runner(benchmark_options={"max_turns": 0}, reuse_results=False).run()
        self.assertFalse(report["success"])
        self.assertIn("max_turns must be a positive integer", json.dumps(report["stages"]))

    def test_undeclared_turn_inputs_fail_the_episode(self):
        runner = self.runner(benchmark_options={"undeclared": True})
        report = runner.run()
        self.assertFalse(report["success"])
        self.assertIn("undeclared ports", json.dumps(report["stages"]))
        self.assertEqual(len(self.events(runner, "closed")), 1)

    def test_rollout_owns_the_episode_through_the_model_handle(self):
        report = self.runner(benchmark=Overriding).run()
        self.assertTrue(report["success"], report["stages"])
        self.assertEqual(report["metrics"]["final"], 20.0)  # 1*2, then 2*10 with a per-call override


if __name__ == "__main__":
    unittest.main()
