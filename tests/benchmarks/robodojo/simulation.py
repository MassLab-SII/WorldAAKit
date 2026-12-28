"""Scripted RoboDojo lanes and simulator faults shared by supervision tests."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from worldaakit._engine.runtime import CommandFailed
from worldaakit.benchmarks._backends.robodojo.recovery import Lane, run_managed
from worldaakit.benchmarks.robodojo import RoboDojo
from worldaakit.harness.episodes import EpisodeStore, atomic_json

TASK, EPISODES = "stack_bowls", 6
POLICY = {"id": "pi05", "version": "v", "options": {}, "content": {"weights": "w"}}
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
