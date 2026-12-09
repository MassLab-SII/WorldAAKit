"""Pinned RoboTwin 2.0 with sealed expert-feasible cases and native policy clients."""
import json
import hashlib
from contextlib import nullcontext
import os
from pathlib import Path
import time
import yaml

from worldaakit.api.channel import connect
from worldaakit.contracts import EvaluationResult
from worldaakit.io import digest_file
from worldaakit.harness import supervision
from worldaakit.harness.audit import audited_entry
from worldaakit.sources import isolated_layout, link_asset
from worldaakit.harness.benchmark import (
    HarnessBenchmark, positive_int, save_episode_results, success_value,
)
from worldaakit.harness.episodes import atomic_json, digest
from worldaakit.harness.recovery import keeps_sampling_state, resumable_model, source_identity
from worldaakit.options import Option
from ._backends.robotwin import CLIENT, PATCHES
from worldaakit.runtime import Runtime
from dataclasses import replace

from ._backends.robotwin.client import ROUTES, action_port
from ._backends.robotwin.progress import progress
from ._backends.robotwin.recovery import IDENTITY_RECORD, identity as episode_identity, import_previous, recovery_store
from ._backends.robotwin.sapien_runtime import sapien_egl_scope
from ._backends.robotwin.scoring import OFFICIAL_EPISODES, aggregate_robotwin
from ._backends.robotwin.tasks import ROBOTWIN_TASKS

# The OpenWAM RoboTwin client this harness runs, inside its own view of catalog source 'openwam'.
CLIENT_DRIVER = "benchmarks/robotwin/eval_policy_wrapper.py"
CLIENT_CONFIG = "benchmarks/robotwin/policy_config.yml"
# The official adapter's own settings (openwam2robotwin_interface.get_model), which the channel
# adapter replaces.
ADAPTER_SETTINGS = ("host", "port", "send_state", "state_dim", "request_timeout", "action_indices", "debug_dir")


# Episodes a runtime patch accounted before the harness supervised them (2026-11-10): their kind.
ACCOUNTED_BEFORE = {"simulator_hang_as_failure_v1": supervision.HANG}


def restore(policy, state):
    """Restore the policy's sampling state ``state`` exactly."""
    if not state or policy.sampling_state(state) != state:
        raise ValueError("the policy did not restore its sampling state")


def parse_robotwin2_result(path, *, task, definition):
    result = path if isinstance(path, dict) else json.loads(Path(path).read_text())
    manifest = result["sealed_manifest"]
    if manifest.get("benchmark") != "robotwin":
        raise ValueError("wrong sealed benchmark manifest")
    body = {key: value for key, value in manifest.items() if key != "manifest_hash"}
    expected_hash = "sha256:" + hashlib.sha256(json.dumps(body, sort_keys=True,
        separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()).hexdigest()
    if manifest.get("manifest_hash") != expected_hash:
        raise ValueError("RoboTwin sealed manifest content changed")
    for value in (result, manifest):
        if value.get("task") != task or value.get("mode") != definition["task_config"]:
            raise ValueError("RoboTwin task/split mismatch")
    if result.get("manifest_hash") != manifest.get("manifest_hash") or not result.get("manifest_hash"):
        raise ValueError("RoboTwin result did not use the sealed manifest")
    if result.get("instruction_type") != "unseen":
        raise ValueError("RoboTwin requires unseen evaluation instructions")
    expected = definition["episodes"]
    start = definition.get("episode_start", 0)
    total = definition.get("total_episodes", expected)
    if any(type(result.get(key)) is not int for key in ("num_episodes", "total_episodes", "episode_start")):
        raise ValueError("RoboTwin episode counts must be integers")
    if (result.get("num_episodes") != expected or result.get("total_episodes") != total
            or result.get("episode_start") != start or len(result.get("episodes", [])) != expected
            or len(manifest.get("entries", [])) != total or start + expected > total):
        raise ValueError("RoboTwin episode coverage mismatch")
    rows, seen, seeds = [], set(), set()
    for item, entry in zip(result["episodes"], manifest["entries"][start:start + expected]):
        episode, seed = item["episode"], item["seed"]
        if (type(episode) is not int or type(seed) is not int or episode in seen or seed in seeds
                or episode != entry["episode"] or seed != entry["seed"]
                or item["instruction"] != entry["instructions"]["unseen"]):
            raise ValueError("RoboTwin duplicate or altered sealed episode")
        seen.add(episode)
        seeds.add(seed)
        rows.append({"benchmark": "robotwin2", "task": task, "task_config": definition["task_config"],
            "episode_id": f"{task}/{episode}", "seed": seed, "success": success_value(item["success"]),
            "episode_length": positive_int(item["steps"], "steps"), "source": "checkpoint" if isinstance(path, dict) else str(path),
            "manifest_hash": result["manifest_hash"]})
        accounted = item.get("accounted_failure")
        if accounted:  # the simulator delivered no result: scored as a failure, never a native observation
            if rows[-1]["success"]:
                raise ValueError("RoboTwin abnormal episode cannot be a success")
            rows[-1].update(failure_kind=item.get("failure_kind") or ACCOUNTED_BEFORE.get(accounted, "unknown"),
                            accounting_policy=accounted, native_observation=False)
    successes = sum(r["success"] for r in rows)
    if seen != set(range(start, start + expected)) or type(result.get("successes")) is not int or result["successes"] != successes:
        raise ValueError("RoboTwin aggregate mismatch")
    policy = result.get("policy")
    if not isinstance(policy, dict) or not policy.get("model"):
        raise ValueError(f"{task}: the result does not name the policy that produced it")
    return rows


class RoboTwin2(HarnessBenchmark):
    massworld_entry = "RoboTwin 2.0"
    tags = ("T4", *HarnessBenchmark.tags)
    id = "robotwin2"
    protocols = tuple(route.protocol for route in ROUTES.values())
    name = "RoboTwin 2.0 (sealed native evaluation)"
    metadata = {"official_tasks": len(ROBOTWIN_TASKS), "official_episodes": OFFICIAL_EPISODES,
                "aggregation": "equal-weight task success rate; Easy/Hard reported separately"}
    options = {
        'assets': Option(path=True, default='$WORLDAAKIT_DATA/robotwin/assets'),
        'curobo_overlay': Option(path=True),
        'episode_cache_dir': Option(path=True),
        'episode_attempts': Option(),
        'episode_start': Option(),
        'episode_timeout_seconds': Option(),
        'episodes': Option(),
        'resume_from': Option(),
        'rollout_chunk_size': Option(),
        'sealed_manifests': Option(),
        'seed': Option(),
        'simulator_startup_timeout_seconds': Option(),
        'stall_timeout_seconds': Option(),
        'task_config': Option(),
        'total_episodes': Option(),
        **supervision.OPTIONS,
    }
    # The simulator, and the pinned OpenWAM checkout whose RoboTwin client (CLIENT_DRIVER) this
    # harness runs around its channel adapter (CLIENT).
    runtime = Runtime(
        environment="worldaakit-robotwin2", sources=(
            {"id": "robotwin2", "url": "https://github.com/RoboTwin-Platform/RoboTwin.git", "revision": "0aeea2d669c0f8516f4d5785f0aa33ba812c14b4",
             "patches": [PATCHES / "robotwin2-deterministic-reset.patch"]},
            {"id": "openwam", "url": "https://github.com/OpenWAM-Official/OpenWAM.git",
             "revision": "1204dde1b9e9c232131fc99a3f2c6b78330e7f64", "patches": [PATCHES / "openwam-robotwin.patch"]}),
        imports=("sapien", "torch", "numpy", "yaml", "websockets", "cv2", "PIL", "curobo"), assets=("{assets}",),
    )

    def runtime_for_run(self):
        runtime = self.runtime
        if self.options.get("curobo_overlay"):
            runtime = replace(runtime, python_paths=("{curobo_overlay}",), import_roots={"curobo": "{curobo_overlay}/curobo"},
                              assets=(*runtime.assets, "{curobo_overlay}/build-manifest.json"))
        return runtime

    def task_definitions(self):
        supervision.settings(self.options)
        mode = self.options.get("task_config", "demo_randomized")
        if mode not in {"demo_clean", "demo_randomized"}:
            raise ValueError("RoboTwin task_config must be demo_clean or demo_randomized")
        episodes = positive_int(self.options.get("episodes", 100), "episodes")
        start = self.options.get("episode_start", 0)
        total = self.options.get("total_episodes", episodes)
        seed = self.options.get("seed", 0)
        if (episodes > 100 or type(seed) is not int or seed != 0 or type(start) is not int or start < 0
                or type(total) is not int or not start + episodes <= total <= 100):
            raise ValueError("this RoboTwin protocol uses seed 0 and up to 100 episodes per task")
        return {task: {"episodes": episodes, "task_config": mode, "seed": 0,
                       "episode_start": start, "total_episodes": total} for task in ROBOTWIN_TASKS}

    def materialize(self, context):
        workspace = isolated_layout(self.source_path("robotwin2"), context.work_dir, "robotwin2", exclude=("assets",))
        link_asset(workspace / "assets", self.path("assets"))
        return workspace

    def client(self, context):
        """This harness's view of the OpenWAM RoboTwin client: its root, driver and config."""
        root = isolated_layout(self.source_path("openwam"), context.work_dir, "openwam")
        return root, root / CLIENT_DRIVER, root / CLIENT_CONFIG

    def rollout(self, case, model, context):
        action_port(model.ports)
        return super().rollout(case, model, context)

    def execute_task(self, case, service, workspace, attempt_dir, context, timeout_seconds):
        client = self.client(context)
        with connect(service["url"]) as policy:
            action = action_port(policy.ports)
            contract = {"action": action, "policy_rng": policy.endpoint["constraints"].get("policy_rng")}
            store = None
            if self.options.get("episode_cache_dir"):
                store = recovery_store(self.path("episode_cache_dir"), case, resumable_model(service["model"]),
                                       contract, workspace, client, self.identity_options())
            identity = store.identity if store else episode_identity(
                case, workspace, self.identity_options(), policy=service["model"], contract=contract, client=client)
            with store.locked() if store else nullcontext():
                return self._execute_task(case, service, policy, contract, client, workspace, attempt_dir, context,
                                          timeout_seconds, store, identity)

    def identity_options(self):
        """The options an episode identity records, with the asset root resolved."""
        return {"assets": str(self.path("assets")), **self.options}

    def _execute_task(self, case, service, policy, contract, client, workspace, attempt_dir, context,
                      timeout_seconds, store, identity):
        started = time.monotonic()
        native = attempt_dir / "native"
        native.mkdir()
        atomic_json(native / IDENTITY_RECORD, identity)
        root, driver, client_config = client
        config = {key: value for key, value in yaml.safe_load(Path(client_config).read_text()).items()
                  if key not in ADAPTER_SETTINGS}
        config.update(action_type=ROUTES[contract["action"]].controller, debug=False)
        policy_config = native / "policy.yaml"
        policy_config.write_text(yaml.safe_dump(config))
        hooks = (progress, sapien_egl_scope)
        environment = {
            "PYTHONPATH": os.pathsep.join((str(workspace), str(root), str(Path(root) / "benchmarks/robotwin"))),
            "CUDA_VISIBLE_DEVICES": self.model_gpu(), "ROBOTWIN_PATH": str(workspace),
            "ROBOTWIN_RUNTIME_ROOT": str(native / "runtime"), "PYTHONUNBUFFERED": "1",
            "ROBOTWIN_ENABLE_PLANNER_FALLBACK": "0", "ROBOTWIN_SKIP_VERSION_CHECK": "0",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "WARP_CACHE_PATH": str(native / "warp-cache")}
        if self.options.get("curobo_overlay"):
            environment["PYTHONPATH"] = str(self.path("curobo_overlay")) + os.pathsep + environment["PYTHONPATH"]
        total = case.metadata.get("total_episodes", case.metadata["episodes"])
        first = case.metadata.get("episode_start", 0)
        count_total = case.metadata["episodes"]
        def validate_episode(payload, index):
            return parse_robotwin2_result(payload, task=case.id,
                definition={**case.metadata, "episodes": 1, "total_episodes": total, "episode_start": index})
        if store and self.options.get("resume_from"):
            imported = import_previous(store, self.options["resume_from"], case, validate_episode)
            atomic_json(native / "recovery-imports.json", imported)
        common = ["labtasker", "--task", case.id, "--mode", case.metadata["task_config"],
            "--policy-config", str(policy_config), "--total-episodes", str(total),
            "--instruction-type", "unseen", "--render-device", "cuda:0"]
        manifest = native / "manifest.json"
        cached_manifest = store.manifest() if store else None
        explicit = self.options.get("sealed_manifests", {}).get(case.id)
        if cached_manifest is None and explicit:
            source = Path(explicit["path"])
            if (digest_file(source) != explicit["sha256"]
                    or source_identity(workspace) != explicit["simulator_source_fingerprint"]):
                raise ValueError("explicit sealed manifest source or digest mismatch")
            cached_manifest = json.loads(source.read_text())
        if cached_manifest is not None:
            atomic_json(manifest, cached_manifest)
        else:
            context.command(audited_entry([str(driver), *common, "--operation", "build_manifest", "--result-file", str(manifest),
                "--progress-file", str(native / "manifest-progress.json")], attempt_dir / "manifest_imports.json", hooks=hooks),
                runtime=self.runtime_id, python=True, cwd=workspace, environment=environment,
                name="task-" + case.id + "-manifest", timeout_seconds=timeout_seconds)
        value = json.loads(manifest.read_text())
        body = {key: item for key, item in value.items() if key != "manifest_hash"}
        if (value.get("manifest_hash") != "sha256:" + digest(body) or value.get("task") != case.id
                or value.get("mode") != case.metadata["task_config"] or len(value.get("entries", [])) != total):
            raise ValueError("invalid sealed manifest for recovery")
        if store:
            store.set_manifest(value)
        result = native / "result.json"
        chunk_size = min(count_total, positive_int(self.options.get("rollout_chunk_size", count_total), "rollout_chunk_size"))
        if store and chunk_size != 1:
            raise ValueError("episode recovery requires rollout_chunk_size=1")
        rng = contract["policy_rng"]
        if store and rng is None:
            raise ValueError("episode recovery requires an explicit policy RNG contract (policy_rng)")
        # A restorable sampling state is snapshotted around every episode, so a retried or resumed
        # episode continues the task's stream; a stateless one needs nothing.
        stateful = keeps_sampling_state(rng)
        mode = supervision.settings(self.options)
        accounting = mode["abnormal_episodes"] == "fail"
        retries = positive_int(self.options.get("episode_attempts", 1), "episode_attempts")
        stall = self.options.get("stall_timeout_seconds", supervision.STALL_SECONDS if accounting else None)
        # An episode's failed attempts are kept beside the episode store: they count across runs.
        ledger = supervision.AttemptLedger(
            self.path("episode_cache_dir") / "stall-records" if store and accounting else None,
            # The whole path names this job: the last component (the cell) is the same in every job,
            # and the ledger must tell an earlier run's failures from this run's.
            run=str(getattr(context, "run_dir", attempt_dir)))
        guard = supervision.FaultGuard(mode["abnormal_streak_limit"], case.id)
        chunks, audit_records = [], []
        reused = []
        record = {"capture_phase": "recovered_native_chunks", "origins": {}}

        def keep(held, name):
            """Persist abnormal episodes the guard released; ``name`` is the policy record of a
            native episode of this task, which an episode without a result cannot report itself."""
            for index, piece, target, proof in held:
                if piece["policy"] is None:
                    if name is None:
                        raise ValueError(f"{case.id}: no native episode names the policy of its abnormal episodes")
                    piece["policy"] = name
                atomic_json(target, piece)
                atomic_json(native / f"episode-{index:03d}-accounted-failure.json", piece["accounted_failure"])
                validate_episode(piece, index)
                if store:
                    store.save(index, piece, provenance=[("imports", proof), ("raw", target)],
                               validate=lambda payload, index=index: validate_episode(payload, index))

        for start in range(first, first + count_total, chunk_size):
            count = min(chunk_size, first + count_total - start)
            chunk_result = result if chunk_size == count_total and not store else native / f"chunk-{start:03d}.json"
            audit = attempt_dir / f"simulator_imports-{start:03d}.json"
            cached = store.load(start, lambda payload: validate_episode(payload, start)) if store else None
            if cached:
                piece = cached["payload"]
                if stateful:
                    current = policy.sampling_state()
                    if current != piece.get("policy_state_before"):
                        # A lane keeps one policy session for its tasks, so a task that first ran after
                        # another one starts its stream where that one ended. Only the first episode of
                        # an execution may start elsewhere than the session does; the stream it recorded
                        # is then continued exactly.
                        if chunks:
                            raise ValueError("cached episode does not continue the current policy RNG stream")
                        restore(policy, piece.get("policy_state_before"))
                        atomic_json(attempt_dir / "rng-chain-resume.json", {
                            "policy": "rng_chain_resume_v1", "task": case.id, "first_cached_episode": start,
                            "session_state_sha256": digest(current),
                            "chain_start_sha256": digest(piece["policy_state_before"]),
                            "cached_episodes_changed": False,
                            "reason": "the cached chain starts where an earlier task of the same lane session ended"})
                    restore(policy, piece.get("policy_state_after"))
                atomic_json(chunk_result, piece)
                chunks.append(piece)
                audit_records.append({"episode": start, "reused": True, "provenance": cached["provenance"]})
                reused.append(start)
                atomic_json(native / "chunk-progress.json", {"completed": len(chunks), "total": count_total,
                                                             "reused": len(reused)})
                continue
            # The policy process stays alive. Only the simulator process is recycled;
            # native per-episode reset and sealed seed/instruction selection are unchanged.
            supervised = accounting and count == 1
            attempts = max(retries, mode["abnormal_attempts"]) if supervised else retries
            before_state = None
            if stateful and (store or attempts > 1):
                before_state = policy.sampling_state()

            def simulate(attempt):
                attempt_audit = attempt_dir / f"simulator_imports-{start:03d}-attempt-{attempt}.json"
                remaining = timeout_seconds - (time.monotonic() - started)
                if remaining <= 0:
                    raise supervision.DeadlineExhausted("task deadline exhausted before the next episode")
                limit = float(self.options.get("episode_timeout_seconds", remaining))
                try:
                    context.command(audited_entry([str(CLIENT), "--policy", service["url"], *common,
                        "--operation", "run_eval", "--manifest-file", str(manifest), "--manifest-hash", value["manifest_hash"],
                        "--episode-start", str(start), "--num-episodes", str(count), "--result-file", str(chunk_result),
                        "--progress-file", str(native / "eval-progress.json")], attempt_audit, hooks=hooks),
                        runtime=self.runtime_id, python=True, cwd=workspace, environment=environment,
                        name=f"task-{case.id}-simulator-{start:03d}", timeout_seconds=min(remaining, limit),
                        inactivity_timeout_seconds=stall,
                        progress_startup_timeout_seconds=self.options.get("simulator_startup_timeout_seconds"))
                except TimeoutError as error:
                    # The task's budget, not the episode's, ran out: no failure of this episode.
                    if supervised and supervision.classify(error) == supervision.TIMEOUT and remaining <= limit:
                        raise supervision.DeadlineExhausted(str(error)) from error
                    raise
                audit.write_bytes(attempt_audit.read_bytes())

            def failed(attempt, error):
                atomic_json(native / f"episode-{start:03d}-attempt-{attempt}-failure.json",
                            {"episode": start, "seed": value["entries"][start]["seed"],
                             "kind": "infrastructure_failure", "error": str(error)})
                if supervised:
                    supervision.notify(context, f"{case.id} episode {start}: {supervision.classify(error)} "
                                                f"(failed attempt {len(ledger.records(unit))} of {attempts} allowed)")

            def recover():
                if stateful:
                    restore(policy, before_state)

            unit = f"{case.id}-episode-{start:03d}"
            # Before an episode is abnormal the policy must still answer, back at the episode's start (a
            # skipped episode consumes no sampling state): a dead model service is no property of it.
            _, abnormal = supervision.supervise(simulate, unit=unit, attempts=attempts, ledger=ledger, recover=recover,
                                                alive=recover if supervised else None, failed=failed)
            if abnormal is not None:
                if not supervised:
                    raise abnormal.error
                entry = value["entries"][start]
                detail = {"policy": supervision.POLICY, "kind": abnormal.kind, "task": case.id, "episode": start,
                          "seed": entry["seed"], "attempts": abnormal.attempts, "error": str(abnormal.error)[:500],
                          "logs": supervision.evidence(abnormal.error, native / "abnormal-evidence"),
                          "confirmed_by_earlier_run": abnormal.confirmed, "native_observation": False,
                          "root_cause": "undetermined"}
                piece = {"operation": "run_eval", "instruction_type": "unseen", "task": case.id,
                         "mode": case.metadata["task_config"], "episode_start": start, "num_episodes": 1,
                         "total_episodes": total, "manifest_hash": value["manifest_hash"], "successes": 0,
                         "episodes": [{"episode": entry["episode"], "seed": entry["seed"],
                                       "instruction": entry["instructions"]["unseen"], "success": False, "steps": 1,
                                       "accounted_failure": supervision.POLICY, "failure_kind": abnormal.kind}],
                         "policy": None, "accounted_failure": detail, "sealed_manifest": value}
                if store and stateful:
                    piece.update(policy_state_before=before_state, policy_state_after=before_state)
                atomic_json(audit, {"capture_phase": "abnormal_episode", "origins": {}, "accounted_failure": detail})
                guard.abnormal((start, piece, chunk_result, audit), start, abnormal.confirmed)
                supervision.notify(context, f"abnormal episode scored as a failure: {case.id} episode {start} "
                                            f"({abnormal.kind}, {abnormal.attempts} failed attempts)")
                audit_records.append({"path": str(audit), "sha256": hashlib.sha256(audit.read_bytes()).hexdigest()})
                chunks.append(piece)
                atomic_json(native / "chunk-progress.json", {"completed": start + count - first,
                                                             "total": count_total, "reused": len(reused)})
                continue
            piece = json.loads(chunk_result.read_text())
            piece["sealed_manifest"] = value
            chunk_result.write_text(json.dumps(piece, indent=2))
            parse_robotwin2_result(chunk_result, task=case.id,
                definition={**case.metadata, "episodes": count, "total_episodes": total, "episode_start": start})
            record = json.loads(audit.read_text())
            # A native result: the lane works, so the abnormal episodes before it stand.
            keep(guard.release(), piece.get("policy"))
            if store:
                if stateful:
                    piece["policy_state_before"] = before_state
                    piece["policy_state_after"] = policy.sampling_state()
                    atomic_json(chunk_result, piece)
                store.save(start, piece, provenance=[("imports", audit), ("raw", chunk_result)],
                    validate=lambda payload: validate_episode(payload, start))
            audit_records.append({"path": str(audit), "sha256": hashlib.sha256(audit.read_bytes()).hexdigest()})
            chunks.append(piece)
            atomic_json(native / "chunk-progress.json", {"completed": start + count - first,
                                                        "total": count_total, "reused": len(reused)})
        keep(guard.release(), next((piece["policy"] for piece in chunks if piece.get("policy")), None))
        if len({digest(piece["policy"]) for piece in chunks}) != 1:
            raise ValueError(f"{case.id}: the episodes were answered by different policies")
        record["chunk_records"] = audit_records
        (attempt_dir / "simulator_imports.json").write_text(json.dumps(record, indent=2))
        raw = {**chunks[0], "episode_start": first, "num_episodes": count_total,
               "episodes": [row for piece in chunks for row in piece["episodes"]],
               "successes": sum(piece["successes"] for piece in chunks), "rollout_chunk_size": chunk_size}
        raw.pop("accounted_failure", None)  # an abnormal first episode's record is not the task's
        raw["sealed_manifest"] = value
        raw["reused_episode_indices"] = reused
        if self.options.get("curobo_overlay"):
            receipt = self.path("curobo_overlay") / "build-manifest.json"
            raw["curobo_build_sha256"] = hashlib.sha256(receipt.read_bytes()).hexdigest()
        result.write_text(json.dumps(raw, indent=2))
        return result

    def validate_result(self, path, case):
        rows = parse_robotwin2_result(path, task=case.id, definition=case.metadata)
        if supervision.settings(self.options)["abnormal_episodes"] == "raise" and any(r.get("failure_kind") for r in rows):
            raise ValueError("abnormal_episodes=raise cannot reuse episodes recorded as abnormal")
        return rows

    def evaluate(self, cases, predictions, context):
        by_id = {p.case_id: p for p in predictions}
        if len(by_id) != len(predictions) or set(by_id) != {c.id for c in cases}:
            raise ValueError("RoboTwin predictions do not cover selected tasks exactly")
        rows = [r for c in cases for r in self.validate_result(by_id[c.id].outputs["episodes"].uri, c)]
        metrics, tasks = aggregate_robotwin(rows)
        metadata = self.result_metadata(cases, len(rows), OFFICIAL_EPISODES)
        metadata.update(task_config=self.options.get("task_config", "demo_randomized"),
                        metric_units={"success_rate": "fraction"}, source_protocol="sealed expert-feasible manifest; episode-local clutter bounds")
        abnormal = supervision.abnormal_statistics(rows)
        if abnormal:  # nothing is added or printed when every episode has its native result
            metrics.update(native_episodes=float(abnormal["native_episodes"]),
                           abnormal_episodes=float(abnormal["failed_episodes"]), abnormal_ratio=abnormal["ratio"])
            metadata.update(scoring_complete=metadata["protocol_complete"], protocol_complete=False,
                            claim_level="evaluation_with_accounted_failures",
                            accounting_policy=abnormal["policies"], abnormal_episodes=abnormal)
            metadata["claim_limitations"].append(
                "episodes whose simulator hung, crashed or timed out on every allowed attempt are scored as failures")
            supervision.report_abnormal(context, abnormal, supervision.settings(self.options)["abnormal_warn_ratio"])
        artifacts = save_episode_results(context, rows, {"metrics": metrics, "tasks": tasks, **metadata})
        return EvaluationResult(metrics=metrics, samples=tuple(rows), artifacts=artifacts, metadata=metadata)
