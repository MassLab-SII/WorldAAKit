"""Model sessions, interactive rollouts and worker lifecycle."""
import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import pytest
from unified_adapters import (
    ACTION,
    CollectiveModel,
    FutureBenchmark,
    FutureModel,
    GameBenchmark,
    SlowShutdown,
    Stateful,
    WorldResponse,
)

from worldaakit import Artifact, ModelAdapter, Request
from worldaakit._engine.invocation import InvocationError
from worldaakit._engine.planner import bind
from worldaakit._engine.predictions import predict_batch
from worldaakit._engine.worker import WorkerContext
from worldaakit.contracts import RuntimeSpec
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner


@pytest.mark.slow
class UnifiedAdapterTest(unittest.TestCase):
    def runner(self, root, *, model_options=None, benchmark_options=None, benchmark=GameBenchmark):
        registry = Registry()
        registry.register_model(Stateful, source="single-file")
        registry.register_benchmark(benchmark, source="single-file")
        return EvaluationRunner(model=Stateful.id, benchmark=benchmark.id, registry=registry,
            model_options=model_options, benchmark_options={"max_turns": 3, **(benchmark_options or {})},
            output_dir=root, reuse_results=False)

    def events(self, runner):
        return [json.loads(line) for line in (runner.run_dir / "events.jsonl").read_text().splitlines()]

    def test_two_lanes_keep_one_model_each_and_reset_every_episode(self):
        for isolated in (False, True):
            with self.subTest(isolated=isolated), tempfile.TemporaryDirectory() as root:
                runner = self.runner(root, benchmark_options={"lanes": 2, "isolated": isolated})
                report = runner.run()
                self.assertTrue(report["success"], report["stages"])
                rows = self.events(runner)
                self.assertEqual(sum(r["kind"] == "load" for r in rows), 2)
                self.assertEqual(sum(r["kind"] == "close" for r in rows), 2)
                self.assertEqual(sum(r["kind"] == "reset" for r in rows), 4)
                self.assertEqual(sum(r["kind"] == "predict" for r in rows), 12)
                for row in rows:
                    if row["kind"] == "predict":
                        self.assertEqual(row["parameters"], {})
                        self.assertNotIn("secret", row["inputs"])
                    if row["kind"] == "load":
                        self.assertEqual(row["side"], "model")
                    if row["kind"] == "environment" and isolated:
                        self.assertEqual(row["side"], "environment")
                records = list((runner.run_dir / "rollouts").glob("*/completed/*.json"))
                self.assertEqual(len(records), 4)
                self.assertTrue(all(json.loads(p.read_text())["outputs"]["episode_trace"]["metadata"]["truncated"] for p in records))

    def test_local_model_can_serve_an_isolated_environment(self):
        with tempfile.TemporaryDirectory() as root:
            runner = self.runner(root, model_options={"local": True}, benchmark_options={"isolated": True, "count": 1})
            self.assertTrue(runner.run()["success"])
            self.assertEqual(sum(row["kind"] == "load" for row in self.events(runner)), 1)

    def test_early_termination_and_benchmark_owned_rollout(self):
        with tempfile.TemporaryDirectory() as root:
            runner = self.runner(root, benchmark_options={"terminate": 1})
            self.assertTrue(runner.run()["success"])
            records = list((runner.run_dir / "rollouts").glob("*/completed/*.json"))
            self.assertTrue(all(json.loads(p.read_text())["outputs"]["episode_trace"]["metadata"] ==
                                {"turns": 1, "terminated": True, "truncated": False} for p in records))
            runner = self.runner(root, benchmark=WorldResponse)
            self.assertTrue(runner.run()["success"])

    def test_invalid_action_fails_before_environment_step_and_retains_diagnostics(self):
        with tempfile.TemporaryDirectory() as root:
            runner = self.runner(root, model_options={"invalid": True}, benchmark_options={"count": 1})
            self.assertFalse(runner.run()["success"])
            rows = self.events(runner)
            self.assertNotIn("step", [row["kind"] for row in rows])
            self.assertIn("environment_close", [row["kind"] for row in rows])
            path, = (runner.run_dir / "rollouts").glob("*/lane-*/episodes/*.json")
            self.assertEqual(json.loads(path.read_text())["status"], "failed")
            self.assertFalse(list((runner.run_dir / "rollouts").glob("*/completed/*.json")))

    def test_timeout_and_environment_cleanup_errors_fail_the_episode(self):
        for model_options, benchmark_options in (({"timeout_seconds": 0.4, "hang": True}, {}), ({}, {"close_error": True})):
            with self.subTest(options=model_options), tempfile.TemporaryDirectory() as root:
                runner = self.runner(root, model_options=model_options, benchmark_options={"count": 1, **benchmark_options})
                self.assertFalse(runner.run()["success"])
                self.assertFalse(list((runner.run_dir / "rollouts").glob("*/completed/*.json")))

    def test_completed_episodes_resume_but_partial_trace_does_not(self):
        with tempfile.TemporaryDirectory() as root:
            runner = self.runner(root, model_options={"fail_case": "1"}, benchmark_options={"count": 2})
            runner.reuse_results = True
            self.assertFalse(runner.run()["success"])
            self.assertFalse(runner.run()["success"])
            second = self.events(runner)
            self.assertEqual([row["session"] for row in second if row["kind"] == "reset"], ["lane-0:1"])

    def test_a_run_killed_mid_stage_resumes_its_completed_episodes(self):
        with tempfile.TemporaryDirectory() as root:
            runner = self.runner(root, model_options={"fail_case": "1"}, benchmark_options={"count": 2})
            runner.reuse_results = True
            self.assertFalse(runner.run()["success"])
            # What a scheduler's SIGKILL leaves behind: no predict record and no stage_finished event.
            evidence = runner.run_dir / "evidence"
            (evidence / "stages" / "predict.json").unlink()
            events = evidence / "events.jsonl"
            events.write_text("".join(line for line in events.read_text().splitlines(keepends=True)
                                      if not ('"stage_finished"' in line and '"predict"' in line)))
            self.assertFalse(runner.run()["success"])
            second = self.events(runner)
            self.assertEqual([row["session"] for row in second if row["kind"] == "reset"], ["lane-0:1"])

    def test_resumed_cases_are_dealt_to_lanes_on_different_gpus(self):
        from types import SimpleNamespace

        from worldaakit._engine.rollout import lane_cases

        cases = [SimpleNamespace(id=str(index)) for index in range(8)]
        specs = [{"gpu": "0"}, {"gpu": "0"}, {"gpu": "1"}, {"gpu": "1"}]
        def ids(lanes):
            return [[case.id for case in lane] for lane in lanes]
        fresh = [["0", "4"], ["1", "5"], ["2", "6"], ["3", "7"]]
        for pending in (set(), {case.id for case in cases}):  # nothing or everything left: as always
            self.assertEqual(ids(lane_cases(cases, specs, pending)), fresh)
        # The two cases left both sat on GPU 0; they now start first on each GPU.
        lanes = ids(lane_cases(cases, specs, {"1", "5"}))
        self.assertEqual([lane[0] for lane in lanes[::2]], ["1", "5"])
        self.assertEqual([len(lane) for lane in lanes], [2, 2, 2, 2])
        self.assertEqual(sorted(sum(lanes, [])), sorted(case.id for case in cases))

    def test_continuous_world_predictions_and_multiple_outputs(self):
        with tempfile.TemporaryDirectory() as root:
            registry = Registry()
            registry.register_model(FutureModel, source="fixture")
            registry.register_benchmark(FutureBenchmark, source="fixture")
            runner = EvaluationRunner(model=FutureModel.id, benchmark=FutureBenchmark.id,
                                      registry=registry, output_dir=root)
            report = runner.run()
            self.assertTrue(report["success"], report["stages"])
            self.assertEqual(report["metrics"]["final_state"], 6)

    def test_a_model_session_process_snapshots_and_restores_its_sampling_state(self):
        from worldaakit._engine.planner import bind
        from worldaakit._engine.runtime import RuntimeExecutor
        from worldaakit._engine.sessions import ModelSession

        with tempfile.TemporaryDirectory() as root:
            context = WorkerContext({"run_dir": root, "work_dir": root})
            model = Stateful({})
            context._active_executors[model.runtime_id] = RuntimeExecutor(
                RuntimeSpec(id=model.runtime_id, options={"python": sys.executable}))
            session = ModelSession(model, context, endpoint=model.spec().endpoint("default"),
                                   binding=bind(model.spec(), GameBenchmark.spec()))
            try:
                session.reset("episode")
                state = session.sampling_state({"n": 4})
                self.assertEqual(state, {"n": 4, "pid": session.process.pid})
                self.assertEqual(session.sampling_state(), state)
                # The handle identity comes from the model's own process, content included.
                self.assertEqual(session.identity(), {"id": Stateful.id,
                                                      "options": {}, "content": {"started_in": session.process.pid}})
            finally:
                session.close()

    def test_model_session_cancel_reaps_its_process(self):
        import time
        from concurrent.futures import ThreadPoolExecutor

        from worldaakit._engine.planner import bind
        from worldaakit._engine.runtime import RuntimeExecutor
        from worldaakit._engine.sessions import ModelSession

        with tempfile.TemporaryDirectory() as root:
            context = WorkerContext({"run_dir": root, "work_dir": root})
            model = Stateful({"hang": True})
            context._active_executors[model.runtime_id] = RuntimeExecutor(
                RuntimeSpec(id=model.runtime_id, options={"python": sys.executable}))
            session = ModelSession(model, context, endpoint=model.spec().endpoint("default"),
                                   binding=bind(model.spec(), GameBenchmark.spec()))
            session.reset("episode")
            pid = session.process.pid
            request = Request("case", "default", {"observation": Artifact("core.state", data=0),
                              "task": Artifact("core.text", data="go")}, ("action",))
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(session.invoke, request)
                deadline = time.monotonic() + 5
                while '"predict"' not in (Path(root) / "events.jsonl").read_text():
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.01)
                context._active_executors[model.runtime_id].cancel()
                with self.assertRaisesRegex(RuntimeError, "cancelled"):
                    future.result(timeout=5)
            session.close(abort=True)
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_session_allows_native_shutdown_after_acknowledgement_and_reaps_timeout(self):
        from worldaakit._engine.runtime import RuntimeExecutor
        from worldaakit._engine.sessions import ModelSession

        for delay, shutdown_timeout in ((5.2, 20), (10, 0.1)):
            with self.subTest(delay=delay), tempfile.TemporaryDirectory() as root:
                context = WorkerContext({"run_dir": root, "work_dir": root})
                model = SlowShutdown({"shutdown_delay": delay})
                context._active_executors[model.runtime_id] = RuntimeExecutor(
                    RuntimeSpec(id=model.runtime_id, options={"python": sys.executable}))
                session = ModelSession(model, context, endpoint=model.spec().endpoint("default"),
                                       binding=bind(model.spec(), GameBenchmark.spec()))
                session.reset("episode")
                session.descriptor["timeout_seconds"] = shutdown_timeout
                if delay < shutdown_timeout:
                    session.close()
                    self.assertEqual(session.process.process.returncode, 0)
                else:
                    with self.assertRaisesRegex(TimeoutError, "during shutdown"):
                        session.close()
                with self.assertRaises(ProcessLookupError):
                    os.kill(session.process.pid, 0)

    def test_session_shutdown_remains_cancellable(self):
        import time
        from concurrent.futures import ThreadPoolExecutor

        from worldaakit._engine.runtime import RuntimeCancelled, RuntimeExecutor
        from worldaakit._engine.sessions import ModelSession

        with tempfile.TemporaryDirectory() as root:
            context = WorkerContext({"run_dir": root, "work_dir": root})
            model = SlowShutdown({"shutdown_delay": 20})
            executor = RuntimeExecutor(RuntimeSpec(id=model.runtime_id, options={"python": sys.executable}))
            context._active_executors[model.runtime_id] = executor
            session = ModelSession(model, context, endpoint=model.spec().endpoint("default"),
                                   binding=bind(model.spec(), GameBenchmark.spec()))
            session.reset("episode")
            with ThreadPoolExecutor(max_workers=1) as pool:
                closing = pool.submit(session.close)
                acknowledgement = Path(session.descriptor["directory"]) / "1.0.json"
                deadline = time.monotonic() + 5
                while not acknowledgement.is_file():
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.01)
                executor.cancel()
                with self.assertRaises(RuntimeCancelled):
                    closing.result(timeout=5)
            with self.assertRaises(ProcessLookupError):
                os.kill(session.process.pid, 0)

    def test_episode_cancellation_keeps_diagnostic_status_and_closes_environment(self):
        from worldaakit._engine.runtime import RuntimeCancelled
        from worldaakit._engine.sessions import ModelSession
        from worldaakit.interaction import BoundModel, InteractionRunner

        class Cancelled(Stateful):
            def predict(self, request):
                raise RuntimeCancelled("runtime cancelled")

        with tempfile.TemporaryDirectory() as root:
            context = WorkerContext({"run_dir": root, "work_dir": root})
            benchmark = GameBenchmark({"max_turns": 3})
            case = benchmark.case("cancelled", inputs={"task": "go"}, targets={"secret": "private"})
            model = Cancelled({"local": True})
            endpoint, binding = model.spec().endpoint("default"), bind(model.spec(), benchmark.spec())
            session = ModelSession(model, context, endpoint=endpoint, binding=binding, benchmark=benchmark)
            session.reset("cancelled")
            handle = BoundModel(session, endpoint=endpoint, binding=binding, benchmark_spec=benchmark.spec(),
                                case=case, parameters={})
            with self.assertRaises(RuntimeCancelled):
                InteractionRunner(benchmark, handle, context).run(case)
            path, = (Path(root) / "episodes").glob("*.json")
            self.assertEqual(json.loads(path.read_text())["status"], "cancelled")
            self.assertIn("environment_close", (Path(root) / "events.jsonl").read_text())

    def test_two_cpu_ranks_share_ordered_session_calls_and_fail_as_a_group(self):
        from worldaakit._engine.runtime import RuntimeExecutor
        from worldaakit._engine.sessions import ModelSession
        for failure in (None, 1):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as root:
                context = WorkerContext({"run_dir": root, "work_dir": root})
                model = CollectiveModel({"fail_rank": failure, "timeout_seconds": 30})
                context._active_executors[model.runtime_id] = RuntimeExecutor(
                    RuntimeSpec(id=model.runtime_id, options={"python": sys.executable}))
                session = ModelSession(model, context, endpoint=model.spec().endpoint("default"),
                    binding=bind(model.spec(), GameBenchmark.spec()))
                request = Request("case", "default", {"observation": Artifact("core.state", data=0),
                    "task": Artifact("core.text", data="go")}, ("action",))
                try:
                    session.reset("episode")
                    if failure is not None:
                        with self.assertRaises(InvocationError):
                            session.invoke(request)
                    else:
                        self.assertEqual(session.invoke(request).outputs["action"].data, [1, 3])
                        self.assertEqual(session.invoke(request).outputs["action"].data, [2, 3])
                        session.reset("next")
                        self.assertEqual(session.invoke(request).outputs["action"].data, [1, 3])
                finally:
                    session.close(abort=failure is not None)
                    context.close()
                with self.assertRaises(ProcessLookupError):
                    os.kill(session.process.pid, 0)


class AdapterContractTest(unittest.TestCase):
    def test_conflicting_action_dimensions_are_rejected_at_planning(self):
        spec = GameBenchmark.spec()
        port = spec.outputs["action"]
        spec = replace(spec, outputs={"action": replace(port, schema={**ACTION, "minItems": 3, "maxItems": 3})})
        with self.assertRaises(ValueError):
            bind(Stateful.spec(), spec)

    def test_equal_dimensions_with_different_action_semantics_are_rejected_with_the_reason(self):
        spec = GameBenchmark.spec()
        joint = {"space": "joint_position", "reference": "absolute"}
        benchmark = replace(spec, outputs={"action": replace(spec.outputs["action"], constraints=joint)})
        model = Stateful.spec()
        endpoint = model.endpoints["default"]
        port = endpoint.outputs["action"]
        for offered, reason in (({}, "constraint space is not declared"),
                                ({**joint, "space": "eef_pose"}, "constraint space='eef_pose' does not match")):
            changed = replace(endpoint, outputs={"action": replace(port, constraints=offered)})
            with self.assertRaisesRegex(ValueError, f"output action has no compatible port \\({reason}"):
                bind(replace(model, endpoints={"default": changed}), benchmark)
        matching = replace(endpoint, outputs={"action": replace(port, constraints={**joint, "rate_hz": 15})})
        self.assertEqual(bind(replace(model, endpoints={"default": matching}), benchmark).endpoint, "default")

    def test_schema_planning_preserves_valid_empty_arrays_and_union_types(self):
        from worldaakit._engine.planner import _schemas_overlap

        self.assertTrue(_schemas_overlap({"type": "array", "items": {"type": "number"}},
                                         {"type": "array", "items": {"type": "string"}}))
        self.assertTrue(_schemas_overlap({"type": ["number", "string"], "minimum": 1},
                                         {"type": ["number", "string"], "maximum": 0}))
        self.assertFalse(_schemas_overlap({"type": "array", "minItems": 1, "items": {"type": "number"}},
                                          {"type": "array", "items": {"type": "string"}}))

    def test_stateful_endpoint_requires_reset_implementation(self):
        with self.assertRaisesRegex(NotImplementedError, "reset"):
            ModelAdapter.reset(Stateful(), "episode")

    def test_record_prediction_commits_partial_batch_without_adapter_file_protocol(self):
        class Batch(Stateful):
            def predict_many(self, requests):
                result = {"action": [1, 0]}
                self.context.record_prediction(requests[0], result)
                raise ValueError("batch stopped")
        with tempfile.TemporaryDirectory() as root:
            context = WorkerContext({"run_dir": root, "work_dir": root})
            model = Batch({"local": True})
            model.start(context)
            request = Request("case", "default", {"observation": Artifact("core.state", data=0),
                              "task": Artifact("core.text", data="go")}, ("action",), id="r")
            with self.assertRaises(InvocationError) as failed:
                predict_batch(context, model, (request,), path=Path(root) / "record.json", call_id="call")
            self.assertEqual(len(failed.exception.predictions), 1)
            saved = json.loads((Path(root) / "record.json").read_text())
            self.assertEqual(saved["call_id"], "call")
            self.assertEqual(saved["predictions"][0]["request_id"], "r")
            model.close()
            context.close()
