"""Fault injection for RoboDojo: its native unit is a batch (or, without sealed batches, the whole
task), so a unit that fails all its attempts ends the task with its validated native prefix kept
and every remaining episode a labelled failure of the shared policy."""
from contextlib import redirect_stderr
import copy
import io
import json
from pathlib import Path
import re
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from worldaakit._engine.cache import identity_options
from worldaakit._engine.runtime import CommandFailed
from worldaakit.benchmarks._backends.robodojo.recovery import Lane, run_managed
from worldaakit.benchmarks._backends.robodojo.results import CKPT_NAME, aggregate_robodojo
from worldaakit.benchmarks.robodojo import RoboDojo, RoboDojoRoboProbe
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.harness import supervision
from worldaakit.harness.episodes import EpisodeStore, atomic_json, digest

TASK, EPISODES = "stack_bowls", 6
POLICY = {"id": "pi05-robodojo-sim10", "version": "v", "options": {}, "content": {"weights": "w"}}
SERVICE = {"url": "http://127.0.0.1:9/t", "model": POLICY}
TEXT = {"crash": "Fatal Python error: Segmentation fault\n",
        "cuda700": "PhysX Internal CUDA error. Simulation cannot continue! Error code 700!\n",
        "oom": "RuntimeError: CUDA out of memory. Tried to allocate 3.1 GiB\n",
        "gateway": 'chat request failed: HTTP 422 {"code": "gateway_terminal_error"}\n'}


class Lab:
    """Managed tasks against a scripted simulator that seals two episodes per batch. ``script``
    maps (task, batch) to what each run of that batch does (the last entry repeats): ok or a key
    of ``TEXT``. One lab is one lane: its benchmark instance lives across tasks and jobs."""

    def __init__(self, root, script=None, **options):
        self.root, self.script, self.done, self.calls, self.said, self.jobs = Path(root), script or {}, {}, [], [], 0
        self.benchmark = RoboDojo({"episodes": EPISODES, "num_envs": 2, "batch_cache_dir": str(self.root / "cache"),
                                   **options})
        self.rng = {"format": "jax_rng_v1", "counter": 0}
        self.lane = Lane(name="WorldAAKit_Channel", rng="jax_rng_v1", identity=POLICY, record={"policy": POLICY},
                         snapshot=lambda: copy.deepcopy(self.rng), restore=self.rng.update)

    def store(self, task=TASK):
        return EpisodeStore(self.root / "cache", {"protocol": "fixed", "task": task})

    def case(self, task=TASK):
        return SimpleNamespace(id=task, metadata=self.benchmark.task_definitions()[task])

    def run(self, task=TASK, new_lane=False):
        """One attempt of ``task``, as ``HarnessBenchmark._attempt`` runs it; ``new_lane`` starts
        another job, whose lane has proved nothing yet."""
        if new_lane:
            self.benchmark = type(self.benchmark)(dict(self.benchmark.options))
        self.jobs += 1
        store, case = self.store(task), self.case(task)
        run_id = "worldaakit-" + store.key[:16]
        work = self.root / f"job-{self.jobs}"
        attempt = work / "attempt"
        attempt.mkdir(parents=True)
        (attempt / "manifest.json").write_text("{}")
        (work / "logs").mkdir()

        def command(arguments, **kwargs):
            boundary = Path(kwargs["environment"]["WORLDAAKIT_ROBODOJO_BOUNDARY"])
            resume_path = store.root / "native-data" / f"_resume_{run_id}.json"
            old = json.loads(resume_path.read_text()) if resume_path.exists() else None
            count = old["success_nums"] + old["fail_nums"] if old else 0
            key = (task, count // 2)
            self.calls.append(key)
            self.done[key] = self.done.get(key, 0) + 1
            self.rng["counter"] += 10
            plan = self.script.get(key, ["ok"])
            action = plan[min(self.done[key], len(plan)) - 1]
            if action not in ("ok", "skip"):
                log = work / "logs" / f"{task}-batch-{count // 2}-{self.done[key]}.stderr.log"
                log.write_text(TEXT[action])
                raise CommandFailed(f"command failed with exit code 99; see {log}")
            # "skip": the round ended in an exception (a failed policy call); RoboDojo skips its
            # layouts and the batch seals with no outcome.
            abandoned = list(old["abandoned_layout_ids"]) if old else []
            if action == "skip":
                abandoned += [count + len(abandoned), count + len(abandoned) + 1]
            else:
                count += 2
            details = {str(i): {"layout_id": i, "success": bool(i % 2), "score": float(i % 2)} for i in range(count)}
            result = {"details": details, "eval_time": count, "score": 50. if count else 0,
                      "success_rate": .5 if count else 0}
            resume = {"run_id": run_id, "task_name": task, "eval_seed": 0, "details": details,
                      "success_nums": count // 2, "fail_nums": count // 2, "total_score": count / 2,
                      "unstable_nums": 0, "abandoned_layout_ids": abandoned,
                      "worldaakit_boundary": {"schema": 1, "seed_list": list(range(EPISODES)),
                                             "seed_index": count + len(abandoned), "rng": {}}}
            result_path = store.root / "native-data" / run_id / "_result.json"
            result_path.parent.mkdir(exist_ok=True)
            atomic_json(result_path, result)
            atomic_json(resume_path, resume)
            atomic_json(boundary.with_name("boundary-imports.json"), {})
            atomic_json(boundary, {"schema": 1, "run_id": run_id, "resume": resume, "result": result,
                                   "complete": count == EPISODES, "result_path": str(result_path)})

        context = SimpleNamespace(command=command, work_dir=work, run_dir=work, log=self.said.append)
        self.attempt, self.context = attempt, context
        with patch("worldaakit.benchmarks._backends.robodojo.recovery.make_store", return_value=store):
            try:
                return run_managed(self.benchmark, case, self.lane, self.root, attempt, context, 1000, {},
                                   ["native.py", "--kit_args=--enable isaacsim.sensors.camera"],
                                   refine=lambda error: self.benchmark.refine(error, case, context))
            except (CommandFailed, TimeoutError) as error:
                output = self.benchmark.account_execution_failure(error, case, SERVICE, attempt, context)
                if output is None:
                    raise
                return output

    def rows(self, result, task=TASK):
        return self.benchmark.validate_result(result, self.case(task))

    def stored(self, task=TASK):
        return sorted(int(path.stem.split("-")[1]) for path in self.store(task).root.glob("episode-*.json"))

    def ledger(self, batch, task=TASK):
        path = self.store(task).root / "stall-records" / f"{task}-batch-{batch:03d}.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


class RoboDojoSupervisionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.count = 0

    def lab(self, script=None, **options):
        self.count += 1
        root = Path(self.tmp.name) / f"lab-{self.count}"
        root.mkdir()
        return Lab(root, script, **options)

    def test_a_clean_task_is_unchanged_and_a_transient_failure_is_retried(self):
        lab = self.lab()
        rows = lab.rows(lab.run())
        self.assertEqual((len(rows), lab.said, lab.benchmark.proved), (EPISODES, [], True))
        self.assertFalse(any("failure_kind" in row for row in rows))
        self.assertFalse((lab.store().root / "stall-records").exists())
        self.assertFalse((lab.attempt / "abnormal-unit.json").exists())
        lab = self.lab({(TASK, 1): ["crash", "ok"]})
        rows = lab.rows(lab.run())
        self.assertFalse(any("failure_kind" in row for row in rows))
        self.assertEqual(lab.calls, [(TASK, 0), (TASK, 1), (TASK, 1), (TASK, 2)])
        self.assertEqual(lab.rng["counter"], 30)  # the retry started from the state the batch started from
        self.assertEqual(lab.said, [f"{TASK} batch 1: simulator_crash (failed attempt 1 of 2 allowed)"])

    def test_a_batch_that_always_fails_ends_the_task_with_its_native_prefix_kept(self):
        lab = self.lab({(TASK, 1): ["crash"]})
        result = lab.run()
        rows = lab.rows(result)
        self.assertEqual(lab.calls, [(TASK, 0), (TASK, 1), (TASK, 1)])  # bounded: two attempts
        self.assertEqual([row["episode_id"] for row in rows],
                         [f"{TASK}/layout-0", f"{TASK}/layout-1"] + [f"{TASK}/abnormal-unresolved-{i:05d}" for i in range(4)])
        self.assertEqual([row["success"] for row in rows], [False, True, False, False, False, False])
        for row in rows[2:]:
            self.assertEqual((row["failure_kind"], row["accounting_policy"], row["native_observation"], row["source"],
                              row["episode_return"], row["layout_id"], row["dimension"]),
                             (supervision.CRASH, supervision.POLICY, False, "failure_accounting", 0.0, None,
                              "generalization"))
        record = json.loads(result.read_text())
        self.assertEqual(result, lab.attempt / "abnormal-accounted-result.json")
        self.assertEqual((record["accounting_policy"], record["failed_episodes"], record["policy"]),
                         (supervision.POLICY, 4, POLICY))
        detail = record["accounted_failure"]
        self.assertEqual((detail["kind"], detail["unit"], detail["batch"], detail["attempts"],
                          detail["confirmed_by_earlier_run"]), (supervision.CRASH, f"{TASK}-batch-001", 1, 2, False))
        self.assertIn("Segmentation fault", Path(detail["logs"][0]["path"]).read_text())
        self.assertEqual(len(record["provenance"]["native_prefix"]["batch_records"]), 1)
        self.assertEqual((lab.stored(), len(lab.ledger(1))), ([0], 2))  # the store keeps native batches only
        self.assertEqual(lab.said, [
            f"{TASK} batch 1: simulator_crash (failed attempt 1 of 2 allowed)",
            f"{TASK} batch 1: simulator_crash (failed attempt 2 of 2 allowed)",
            f"abnormal episodes scored as failures: {TASK}, 4 of 6 episodes from {TASK}-batch-001 "
            "(simulator_crash, 2 failed attempts)"])
        # A changed record is refused, and so is any record of the shared policy under raise.
        for change in ({"failed_episodes": 3}, {"task": "other"}, {"native_rows": record["native_rows"][:1]}):
            with self.assertRaises(ValueError):
                lab.benchmark.validate_result({**record, **change}, lab.case())
        strict = RoboDojo({"episodes": EPISODES, "abnormal_episodes": "raise"})
        with self.assertRaisesRegex(ValueError, "cannot reuse episodes recorded as abnormal"):
            strict.validate_result(result, lab.case())

    def test_a_lane_that_has_proved_nothing_is_the_suspect_until_an_earlier_run_confirms(self):
        lab = self.lab({(TASK, 0): ["crash"]})
        with self.assertRaisesRegex(supervision.LaneFault, "no earlier run confirms it and this lane has not completed"):
            lab.run()
        self.assertEqual((lab.stored(), len(lab.ledger(0))), ([], 2))
        self.assertFalse((lab.attempt / "abnormal-accounted-result.json").exists())
        self.assertFalse(any("scored as failures" in line for line in lab.said))
        calls = len(lab.calls)
        rows = lab.rows(lab.run(new_lane=True))  # another job: the batch fails again, so it is the batch
        self.assertEqual(lab.calls[calls:], [(TASK, 0)])  # one more attempt, not two
        self.assertEqual([row.get("failure_kind") for row in rows], [supervision.CRASH] * EPISODES)
        self.assertTrue(json.loads((lab.attempt / "abnormal-accounted-result.json").read_text())
                        ["accounted_failure"]["confirmed_by_earlier_run"])

    def test_a_batch_sealed_without_outcomes_does_not_prove_the_lane(self):
        lab = self.lab({(TASK, 0): ["skip", "crash"]})
        with self.assertRaisesRegex(supervision.LaneFault, "this lane has not completed"):
            lab.run()
        self.assertFalse(lab.benchmark.proved)
        self.assertFalse((lab.attempt / "abnormal-accounted-result.json").exists())

    def test_a_lane_that_completed_a_native_task_counts_a_first_batch_failure_at_once(self):
        other = "stack_bowls_random"
        lab = self.lab({(other, 0): ["crash"]})
        lab.run()  # a native task on this lane
        rows = lab.rows(lab.run(other), other)
        self.assertEqual([row.get("failure_kind") for row in rows], [supervision.CRASH] * EPISODES)

    def test_a_gateway_outage_stops_the_lane_in_every_job(self):
        lab = self.lab({(TASK, 0): ["gateway"]})
        for new_lane in (False, True, True):
            with self.assertRaises(supervision.LaneFault):
                lab.run(new_lane=new_lane)
            self.assertEqual({row["kind"] for row in lab.ledger(0)}, {supervision.API})
        lab.script = {(TASK, 1): ["gateway"]}  # once the lane has delivered a batch, an API failure is the batch's
        rows = lab.rows(lab.run(new_lane=True))
        self.assertEqual([row.get("failure_kind") for row in rows], [None, None] + [supervision.API] * 4)

    def test_a_gpu_without_memory_is_no_failure_of_the_batch(self):
        lab = self.lab({(TASK, 1): ["oom", "ok"]})
        with self.assertRaisesRegex(supervision.ResourcePressure, "no memory for the unit"):
            lab.run()
        self.assertEqual((lab.stored(), lab.ledger(1), lab.said), ([0], [], []))
        self.assertFalse((lab.attempt / "abnormal-unit.json").exists())
        self.assertFalse(any("failure_kind" in row for row in lab.rows(lab.run())))

    def test_raise_keeps_the_task_failing(self):
        lab = self.lab({(TASK, 1): ["crash"]}, abnormal_episodes="raise", batch_attempts=1)
        with self.assertRaises(CommandFailed):
            lab.run()
        self.assertEqual((lab.calls, lab.stored(), lab.ledger(1), lab.said),
                         ([(TASK, 0), (TASK, 1)], [0], [], []))
        self.assertFalse((lab.attempt / "abnormal-unit.json").exists())

    def test_cuda700_accounting_still_comes_first_for_whoever_sets_it(self):
        lab = self.lab({(TASK, 1): ["cuda700"]}, cuda700_failure_policy="score")
        result = lab.run()
        self.assertEqual(result, lab.attempt / "cuda700-accounted-result.json")
        rows = lab.rows(result)
        self.assertEqual({row.get("accounting_policy") for row in rows[2:]}, {"cuda700_as_failure_v1"})
        self.assertFalse(any("scored as failures" in line for line in lab.said))
        # A first-batch CUDA 700 is accounted as before, whatever the lane has proved.
        first = self.lab({(TASK, 0): ["cuda700"]}, cuda700_failure_policy="score")
        self.assertEqual(len(first.rows(first.run())), EPISODES)
        # Any other failure of a run that scores CUDA 700 follows the shared policy.
        other = self.lab({(TASK, 1): ["crash"]}, cuda700_failure_policy="score")
        self.assertEqual({row.get("accounting_policy") for row in other.rows(other.run())[2:]}, {supervision.POLICY})
        # Without the option a CUDA 700 is a simulator crash like any other.
        plain = self.lab({(TASK, 1): ["cuda700"]})
        self.assertEqual({row.get("failure_kind") for row in plain.rows(plain.run())[2:]}, {supervision.CRASH})

    def test_the_evaluation_reports_shared_rows_and_leaves_cuda700_alone(self):
        tasks = [TASK, "stack_bowls_random"]
        lab = self.lab({(TASK, 1): ["crash"]}, tasks=tasks)
        cases = [lab.case(task) for task in tasks]
        bundles = [ArtifactBundle(request_id=task, case_id=task, outputs={
            "episodes": Artifact.file("robot.episode_records", lab.run(task))}) for task in tasks]
        for ratio, reminded in ((0.1, True), (0.5, False)):
            benchmark = RoboDojo({"episodes": EPISODES, "tasks": tasks, "abnormal_warn_ratio": ratio})
            run_dir = lab.root / f"evaluate-{ratio}"
            run_dir.mkdir()
            output = io.StringIO()
            with redirect_stderr(output):
                evaluation = benchmark.evaluate(cases, bundles, SimpleNamespace(run_dir=run_dir))
            lines = output.getvalue().splitlines()
            self.assertEqual(lines[0], "Abnormal episodes counted as failure: tasks=1, episodes=4 (simulator_crash=4); "
                                       "native episodes=8; abnormal ratio=33.33%")
            self.assertEqual(len(lines) == 2 and lines[1].startswith("REMINDER: 33.3% of the scored episodes are abnormal"),
                             reminded)
            metrics, metadata = evaluation.metrics, evaluation.metadata
            self.assertEqual((metrics["episodes"], metrics["abnormal_episodes"], metrics["native_episodes"]), (12, 4, 8))
            self.assertEqual(metrics["episode_success_rate"], 4 / 12)  # the failed slots stay in the denominator
            self.assertFalse(any("cuda700" in key for key in metrics))
            self.assertEqual((metadata["protocol_complete"], metadata["claim_level"], metadata["accounting_policy"]),
                             (False, "evaluation_with_accounted_failures", [supervision.POLICY]))
            self.assertEqual(metadata["abnormal_episodes"]["tasks"][0]["failed_episodes"], 4)
            self.assertEqual(json.loads((run_dir / "abnormal-episodes.json").read_text())["warn_ratio"], ratio)
        # With CUDA 700 rows too, each record keeps its own count and the native count is shared.
        mixed = self.lab({(TASK, 1): ["cuda700"], ("stack_bowls_random", 1): ["crash"]}, tasks=tasks,
                         cuda700_failure_policy="score")
        bundles = [ArtifactBundle(request_id=task, case_id=task, outputs={
            "episodes": Artifact.file("robot.episode_records", mixed.run(task))}) for task in tasks]
        output = io.StringIO()
        with redirect_stderr(output):
            evaluation = mixed.benchmark.evaluate(cases, bundles, SimpleNamespace(run_dir=mixed.root))
        self.assertEqual((evaluation.metrics["cuda700_failed_episodes"], evaluation.metrics["abnormal_episodes"],
                          evaluation.metrics["native_episodes"]), (4, 8, 4))
        self.assertEqual(evaluation.metadata["cuda700_failures"]["native_episodes"], 4)
        self.assertEqual(evaluation.metadata["abnormal_episodes"]["kinds"], {"cuda_700": 4, "simulator_crash": 4})
        self.assertIn("CUDA 700 counted as failure: tasks=1, episodes=4; native episodes=4", output.getvalue())
        self.assertIn("Abnormal episodes counted as failure: tasks=2, episodes=8", output.getvalue())

    def test_the_options_enter_no_identity(self):
        options = {"abnormal_episodes": "raise", "abnormal_attempts": 5, "abnormal_streak_limit": 9,
                   "abnormal_warn_ratio": 0.5}
        for adapter in (RoboDojo, RoboDojoRoboProbe):
            self.assertEqual(identity_options(adapter, {"episodes": 2, **options}), {"episodes": 2})
        with self.assertRaises(ValueError):
            RoboDojo({"abnormal_episodes": "skip"}).task_definitions()
        self.assertEqual(RoboDojo({}).task_definitions(), RoboDojo(options).task_definitions())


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


if __name__ == "__main__":
    unittest.main()
