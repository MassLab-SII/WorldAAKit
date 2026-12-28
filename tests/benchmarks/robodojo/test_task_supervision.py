"""Supervision for native tasks and layout rounds without sealed batches."""
import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from worldaakit._engine.cache import identity_options
from worldaakit._engine.runtime import CommandFailed
from worldaakit.benchmarks._backends.robodojo.results import CKPT_NAME, aggregate_robodojo
from worldaakit.benchmarks.robodojo import RoboDojo, RoboDojoRoboProbe
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.harness import supervision
from worldaakit.harness.episodes import digest

from .simulation import SERVICE, TASK, TEXT


class UnmanagedSupervisionTest(unittest.TestCase):
    """Without sealed batches (always so for the RoboProbe profile) the unit is the whole task."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.script, self.calls, self.said, self.jobs = ["ok"], [], [], 0
        self.excluded, self.resumes = set(), []  # layouts the fake native harness finds unstable

    def job(self, benchmark, policy="FixturePolicy"):
        """One attempt of the task on ``benchmark`` (a lane), as ``HarnessBenchmark._attempt`` runs it."""
        self.jobs += 1
        work = self.root / f"job-{self.jobs}"
        attempt = work / "tasks" / TASK / "attempt"
        attempt.mkdir(parents=True)
        (attempt / "manifest.json").write_text("{}")
        (work / "logs").mkdir()
        case = SimpleNamespace(id=TASK, metadata=benchmark.task_definitions()[TASK])
        info = case.metadata

        def command(arguments, **kwargs):
            run_id = kwargs["environment"]["ROBODOJO_RUN_ID"]
            self.calls.append(run_id)
            leaf = (self.root / "eval_result/RoboDojo" / TASK / policy / info["environment_config"]
                    / f"{info['seed']}_ckpt_name={CKPT_NAME},action_type={info['action_type']}")
            manifest = leaf / f"_resume_{run_id}.json"
            self.resumes.append(json.loads(manifest.read_text()) if manifest.exists() else None)
            action = self.script[min(len(self.calls), len(self.script)) - 1]
            if action not in ("ok", "skip"):
                log = work / "logs" / f"simulator-{len(self.calls)}.stderr.log"
                log.write_text(TEXT[action])
                raise CommandFailed(f"command failed with exit code 99; see {log}")
            result = leaf / run_id / "_result.json"
            result.parent.mkdir(parents=True, exist_ok=True)  # jobs of a test share one workspace
            # RoboDojo's queue: its SeedManager numbers the task's layout files and drops the
            # completed and abandoned ids of a resume manifest; unstable layouts count nothing.
            queue = range(info["episodes"])
            if manifest.exists():
                resume = self.resumes[-1]
                files = self.root / "Assets/Eval_Layout/RoboDojo/arx_x5/0"
                total = len([path for path in files.iterdir() if re.fullmatch(TASK + r"_\d+\.json", path.name)])
                queue = [i for i in range(total) if i not in set(resume["abandoned_layout_ids"])]
                manifest.unlink()  # the native entry removes it once the evaluation completes
            layouts = [i for i in queue if i not in self.excluded][:int(kwargs["environment"]["EVAL_NUM"])]
            details = {str(n): {"layout_id": i, "success": i % 2 == 0, "score": float(i % 2 == 0)}
                       for n, i in enumerate(layouts)}
            successes = sum(item["success"] for item in details.values())
            result.write_text(json.dumps({"details": details, "eval_time": len(layouts),
                                          "score": 100.0 * successes / len(layouts) if layouts else 0.0,
                                          "success_rate": successes / len(layouts) if layouts else 0.0}))
            return SimpleNamespace(returncode=0, duration_seconds=1.0, stdout="o", stderr="e")

        def state_dir(name):
            path = self.root / ".state" / name
            path.mkdir(parents=True, exist_ok=True)
            return path

        context = SimpleNamespace(command=command, work_dir=work, run_dir=work, log=self.said.append,
                                  state_dir=state_dir)
        self.attempt, self.case = attempt, case
        with patch.object(type(benchmark), "install_policy", return_value=policy), \
                patch.object(type(benchmark), "hooks", ()):
            try:
                return benchmark.execute_task(case, SERVICE, self.root, attempt, context, 1000)
            except (CommandFailed, TimeoutError) as error:
                output = benchmark.account_execution_failure(error, case, SERVICE, attempt, context)
                if output is None:
                    raise
                return output

    def test_a_failed_task_gets_a_second_native_run_of_its_own(self):
        benchmark = RoboDojo({"episodes": 2})
        self.script = ["crash", "ok"]
        rows = benchmark.validate_result(self.job(benchmark), self.case)
        self.assertEqual(self.calls, ["worldaakit-attempt", "worldaakit-attempt-retry2"])  # nothing is resumed
        self.assertFalse(any("failure_kind" in row for row in rows))
        self.assertEqual(self.said, [f"{TASK}: simulator_crash (failed attempt 1 of 2 allowed)"])
        self.assertTrue(benchmark.proved)

    def test_a_task_that_always_fails_is_counted_once_the_lane_is_not_the_suspect(self):
        benchmark = RoboDojo({"episodes": 2})
        self.script = ["crash"]
        with self.assertRaises(supervision.LaneFault):
            self.job(benchmark)
        self.assertEqual(len(self.calls), 2)
        result = self.job(RoboDojo({"episodes": 2}))  # another job: one more failure, confirmed by the first
        self.assertEqual(len(self.calls), 3)
        rows = benchmark.validate_result(result, self.case)
        self.assertEqual([(row["episode_id"], row["failure_kind"], row["accounting_policy"]) for row in rows],
                         [(f"{TASK}/abnormal-unresolved-{i:05d}", supervision.CRASH, supervision.POLICY) for i in range(2)])
        detail = json.loads(result.read_text())["accounted_failure"]
        self.assertEqual((detail["unit"], detail["batch"], detail["attempts"], detail["confirmed_by_earlier_run"]),
                         (f"{TASK}-task", None, 3, True))

    def test_the_scaffold_profile_follows_the_same_policy_and_names_its_scaffold(self):
        manifest = self.root / "roboprobe-manifest.json"
        manifest.write_text("{}")
        benchmark = RoboDojoRoboProbe({"episodes": 2, "roboprobe_manifest": str(manifest)})
        benchmark.proved = True  # the lane completed a native task before
        self.script = ["gateway"]
        result = self.job(benchmark, RoboDojoRoboProbe.PACKAGE)
        record = json.loads(result.read_text())
        self.assertEqual(record["scaffold"]["reference_commit"], RoboDojoRoboProbe.REFERENCE_COMMIT)
        rows = benchmark.validate_result(result, self.case)
        self.assertEqual([(row["benchmark"], row["failure_kind"], row["success"]) for row in rows],
                         [("robodojo", supervision.API, False)] * 2)
        self.assertEqual(self.said[-1], f"abnormal episodes scored as failures: {TASK}, 2 of 2 episodes from "
                                        f"{TASK}-task (api_failure, 2 failed attempts)")

    def test_a_gpu_without_memory_and_raise_count_nothing(self):
        benchmark = RoboDojo({"episodes": 2})
        self.script = ["oom"]
        with self.assertRaises(supervision.ResourcePressure):
            self.job(benchmark)
        self.assertEqual((len(self.calls), self.said, (self.attempt / "abnormal-unit.json").exists()), (1, [], False))
        self.assertFalse(list((self.root / ".state").rglob("*.jsonl")))
        strict = RoboDojo({"episodes": 2, "abnormal_episodes": "raise"})
        self.script, self.calls = ["crash"], []
        with self.assertRaises(CommandFailed):
            self.job(strict)
        self.assertEqual((len(self.calls), self.said), (1, []))

    def native_layouts(self, count=45):
        files = self.root / "Assets/Eval_Layout/RoboDojo/arx_x5/0"
        files.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            (files / f"{TASK}_{index}.json").write_text("{}")
        (files / f"{TASK}_random_0.json").write_text("{}")  # another task's layout

    def evaluate(self, benchmark, result):
        bundle = ArtifactBundle(request_id=TASK, case_id=TASK, outputs={
            "episodes": Artifact.file("robot.episode_records", result)})
        run_dir = self.root / f"evaluate-{self.jobs}"
        run_dir.mkdir()
        output = io.StringIO()
        with redirect_stderr(output):
            evaluation = benchmark.evaluate([self.case], [bundle], SimpleNamespace(run_dir=run_dir))
        return evaluation, output.getvalue().splitlines()

    def test_a_round_runs_its_layouts_and_a_whole_task_is_unchanged(self):
        self.native_layouts()
        whole = RoboDojo({"episodes": 2})
        rows = whole.validate_result(self.job(whole), self.case)
        self.assertEqual(([row["layout_id"] for row in rows], self.resumes), ([0, 1], [None]))  # no manifest
        self.excluded = {3, 13}  # unstable: a round takes no replacement beyond its range
        for start, layouts in ((0, [0, 1, 2, 4, 5, 6, 7, 8, 9]), (10, [10, 11, 12, 14, 15, 16, 17, 18, 19])):
            benchmark = RoboDojo({"episodes": 10, "start_episode": start})
            result = self.job(benchmark)
            rows = benchmark.validate_result(result, self.case)
            self.assertEqual([row["layout_id"] for row in rows], layouts)
            self.assertEqual([row["episode_id"] for row in rows], [f"{TASK}/layout-{i}" for i in layouts])
            resume = self.resumes[-1]
            self.assertEqual(resume["abandoned_layout_ids"], [i for i in range(45) if not start <= i < start + 10])
            self.assertEqual((resume["success_nums"], resume["fail_nums"], resume["details"], resume["run_id"]),
                             (0, 0, {}, self.calls[-1]))
            evaluation, lines = self.evaluate(benchmark, result)
            self.assertEqual(evaluation.metadata["native_excluded_layouts"], {TASK: [start + 3]})
            self.assertEqual(lines, ["Native excluded layouts without outcome: tasks=1, layouts=1"])
            self.assertEqual(evaluation.metrics["episodes"], 9)
            # A round result is no whole-task result, and the reverse.
            with self.assertRaises(ValueError):
                whole.validate_result(result, SimpleNamespace(id=TASK, metadata=whole.task_definitions()[TASK]))
        self.excluded = set()
        evaluation, lines = self.evaluate(benchmark, self.job(benchmark))
        self.assertEqual((lines, "native_excluded_layouts" in evaluation.metadata), ([], False))
        for index in range(15, 45):  # fewer layout files than the range needs
            (self.root / "Assets/Eval_Layout/RoboDojo/arx_x5/0" / f"{TASK}_{index}.json").unlink()
        with self.assertRaisesRegex(ValueError, "exceed its 15 native layouts"):
            self.job(RoboDojo({"episodes": 10, "start_episode": 10}))

    def test_a_round_result_holds_only_its_layouts(self):
        case = SimpleNamespace(id=TASK, metadata=RoboDojo({"episodes": 3, "start_episode": 10}).task_definitions()[TASK])
        benchmark = RoboDojo({"episodes": 3, "start_episode": 10})

        def result(layouts, eval_time=None):
            details = {str(n): {"layout_id": i, "success": True, "score": 1.0} for n, i in enumerate(layouts)}
            return {"details": details, "eval_time": len(layouts) if eval_time is None else eval_time,
                    "score": 100.0 if layouts else 0.0, "success_rate": 1.0 if layouts else 0.0}

        self.assertEqual([row["layout_id"] for row in benchmark.validate_result(result([10, 11, 12]), case)], [10, 11, 12])
        self.assertEqual(len(benchmark.validate_result(result([12, 10]), case)), 2)  # layout 11 excluded natively
        self.assertEqual(benchmark.validate_result(result([]), case), [])
        for bad in (result([9, 10, 11]), result([10, 11, 13]), result([10, 11, 12, 12]), result([10, 10]),
                    result([10, 11, 12], eval_time=2), result([10, 11], eval_time=3)):
            with self.assertRaises(ValueError):
                benchmark.validate_result(bad, case)
        whole = SimpleNamespace(id=TASK, metadata=RoboDojo({"episodes": 3}).task_definitions()[TASK])
        with self.assertRaisesRegex(ValueError, "expected 3 complete"):  # a whole task stays exact
            RoboDojo({"episodes": 3}).validate_result(result([0, 1]), whole)

    def test_an_abnormal_round_counts_each_of_its_layouts_once(self):
        self.native_layouts()
        manifest = self.root / "roboprobe-manifest.json"
        manifest.write_text("{}")
        options = {"episodes": 10, "start_episode": 10, "roboprobe_manifest": str(manifest)}
        benchmark = RoboDojoRoboProbe(options)
        benchmark.proved = True
        self.script = ["gateway"]
        result = self.job(benchmark, RoboDojoRoboProbe.PACKAGE)
        self.assertEqual([resume["run_id"] for resume in self.resumes], self.calls)  # every native run is confined
        rows = benchmark.validate_result(result, self.case)
        self.assertEqual([(row["episode_id"], row["layout_id"], row["failure_kind"]) for row in rows],
                         [(f"{TASK}/layout-{i}", i, supervision.API) for i in range(10, 20)])
        record = json.loads(result.read_text())
        self.assertEqual((record["failed_episodes"], record["definition"]["start_episode"]), (10, 10))
        prefix = [{"task": TASK, "success": True, "layout_id": 9, "episode_id": f"{TASK}/layout-9"}]
        with self.assertRaises(ValueError):  # a native row outside the range
            benchmark.validate_result({**record, "native_rows": prefix, "native_rows_sha256": digest(prefix),
                                       "failed_episodes": 9}, self.case)
        whole = SimpleNamespace(id=TASK, metadata=RoboDojoRoboProbe({"episodes": 10}).task_definitions()[TASK])
        with self.assertRaises(ValueError):
            benchmark.validate_result(result, whole)
        evaluation, lines = self.evaluate(benchmark, result)
        self.assertEqual((evaluation.metrics["abnormal_episodes"], evaluation.metrics["episodes"]), (10, 10))
        self.assertNotIn("native_excluded_layouts", evaluation.metadata)  # accounted rows fill the range
        # Rounds combine by task and layout: another round adds its layouts, the same round twice is refused.
        self.script, self.calls = ["ok"], []
        first = RoboDojoRoboProbe({**options, "start_episode": 0})
        native = first.validate_result(self.job(first, RoboDojoRoboProbe.PACKAGE),
                                       SimpleNamespace(id=TASK, metadata=first.task_definitions()[TASK]))
        metrics, _ = aggregate_robodojo(native + rows)
        self.assertEqual((metrics["episodes"], metrics["generalization.success_rate"]), (20, 5 / 20))
        self.assertEqual(supervision.abnormal_statistics(native + rows)["failed_episodes"], 10)
        with self.assertRaisesRegex(ValueError, "unique"):
            aggregate_robodojo(native + rows + rows[:1])


class RoundDefinitionTest(unittest.TestCase):
    def test_start_episode_selects_a_range_of_each_task_and_its_absence_changes_nothing(self):
        whole = RoboDojo({}).task_definitions()
        self.assertEqual(whole, RoboDojo({"episodes": "native"}).task_definitions())
        self.assertEqual((len(whole), sum(item["episodes"] for item in whole.values())), (54, 2100))
        self.assertFalse(any("start_episode" in item for item in whole.values()))
        self.assertEqual(list(whole[TASK]), ["dimension", "episodes", "seed", "environment_config", "action_type"])
        first = RoboDojo({"episodes": 10, "start_episode": 0}).task_definitions()
        self.assertEqual(first[TASK], {**whole[TASK], "episodes": 10, "start_episode": 0})
        third = RoboDojo({"episodes": 10, "start_episode": 20}).task_definitions()
        self.assertEqual((third[TASK]["episodes"], third["cover_blocks"]["episodes"]), (5, 10))  # clipped to 25
        fourth = RoboDojo({"episodes": 10, "start_episode": 30}).task_definitions()
        self.assertEqual((len(fourth), TASK in fourth), (30, False))
        rest = RoboDojo({"start_episode": 40}).task_definitions()
        self.assertEqual({item["episodes"] for item in rest.values()}, {10})
        probe = RoboDojoRoboProbe({"episodes": 10, "start_episode": 10}).task_definitions()[TASK]
        self.assertEqual((probe["start_episode"], probe["action_type"]), (10, "joint"))
        self.assertEqual(identity_options(RoboDojo, {"episodes": 10, "start_episode": 10}),
                         {"episodes": 10, "start_episode": 10})
        for bad in ({"start_episode": -1}, {"start_episode": "10"}, {"start_episode": True},
                    {"start_episode": 0, "batch_cache_dir": "/cache"},
                    {"start_episode": 0, "cuda700_failure_policy": "score"}):
            with self.assertRaises(ValueError):
                RoboDojo(bad).task_definitions()
