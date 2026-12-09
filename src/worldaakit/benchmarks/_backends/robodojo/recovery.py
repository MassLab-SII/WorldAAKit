"""Recover sealed RoboDojo batches without losing layout order or policy RNG."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

from worldaakit.context import CommandFailed
from worldaakit.harness import supervision
from worldaakit.harness.audit import audited_entry
from worldaakit.harness.benchmark import positive_int
from worldaakit.harness.episodes import EpisodeStore, atomic_json
from worldaakit.harness.recovery import source_identity
from worldaakit.io import digest_file
from worldaakit.sources import link_asset

from .isaac import isolated_kit
from .results import CKPT_NAME, parse_robodojo_result

HERE = Path(__file__).parent
# Left in the attempt directory by a unit (a batch, or a whole unmanaged task) that failed all
# its supervised attempts: what the benchmark's failure accounting decides on.
ABNORMAL = "abnormal-unit.json"


def mark_abnormal(attempt_dir, unit, batch, abnormal, proved):
    """Record the unit that used up its attempts; ``proved`` says whether this execution sealed a
    native batch before it, so the lane itself is known to work."""
    atomic_json(Path(attempt_dir) / ABNORMAL, {
        "unit": unit, "batch": batch, "kind": abnormal.kind, "attempts": abnormal.attempts,
        "confirmed": abnormal.confirmed, "error": str(abnormal.error), "proved": proved})


@dataclass(frozen=True)
class Lane:
    """The policy a managed task runs against: the deploy package the simulator runs (``name``),
    its sampling-state contract (``rng``), what keys its batches (``identity``), what results
    record about it (``record``) and its sampling state: ``snapshot()`` returns it,
    ``restore(state)`` restores it exactly."""

    name: str
    rng: str | None
    identity: Any
    record: dict
    snapshot: Callable[[], dict]
    restore: Callable[[dict], None]
    hooks: tuple = ()


def resume_for_current_store(resume, result_path):
    """Relocate only the active output directory; leave sealed input records intact."""
    from copy import deepcopy
    target = Path(result_path)
    if not target.is_absolute() or target.name != "_result.json" or target.parent.name != resume["run_id"]:
        raise ValueError("resume output does not match the current native run")
    active = deepcopy(resume)
    active["save_dir"] = str(target.parent)
    return active


def make_store(root, case, lane, workspace, options, render_fix):
    """The episode store of one task: the task, the simulator and transport checkouts, the policy
    and what identifies it, and the native layouts."""
    if lane.rng is None:
        raise ValueError("managed RoboDojo needs a policy that declares its RNG contract (policy_rng)")
    layout_root = Path(options["assets"]) / "Eval_Layout/RoboDojo" / case.metadata["environment_config"] / str(case.metadata["seed"])
    layouts = {path.name: digest_file(path) for path in sorted(layout_root.glob(case.id + "_*.json"))}
    if not layouts:
        raise ValueError("managed recovery requires the task's native layout files")
    identity = {"schema": 3, "task": case.id, "definition": case.metadata,
                "simulator_source": source_identity(workspace), "transport": source_identity(workspace / "XPolicyLab"),
                "policy": lane.identity, "package": lane.name, "layouts": layouts,
                "runtime": options.get("environment"), "num_envs": options.get("num_envs", 10),
                "policy_rng": lane.rng}
    if render_fix:
        identity["observation_render_fix"] = digest_file(HERE / "capture_render.py")
    if options.get("isaac_asset_mirror"):
        identity["isaac_asset_mirror"] = digest_file(Path(options["isaac_asset_mirror"]))
    if options.get("isaac_isolation_root"):
        identity["isaac_runtime_isolation"] = {"version": "kit-107.3-private-config-v2",
            "helper_sha256": digest_file(HERE / "isaac.py"),
            "startup_worker_sha256": digest_file(HERE / "diagnostics.py")}
    if options.get("diagnostic_trace"):
        identity["diagnostic_trace"] = digest_file(HERE / "diagnostics.py")
    return EpisodeStore(root, identity)


def validate_boundary(payload, case, run_id, parse):
    resume, result = payload["resume"], payload["result"]
    count = result.get("eval_time")
    if (payload.get("schema") != 1 or payload.get("run_id") != run_id or resume.get("run_id") != run_id
            or type(count) is not int or not 0 <= count <= case.metadata["episodes"]
            or type(payload.get("complete")) is not bool or payload["complete"] != (count == case.metadata["episodes"])
            or resume.get("task_name") != case.id or resume.get("eval_seed") != case.metadata["seed"]
            or resume.get("details") != result.get("details")
            or resume.get("success_nums", 0) + resume.get("fail_nums", 0) != count):
        raise ValueError("managed RoboDojo boundary identity or counts changed")
    if count:
        rows = parse(result, count)
        if (sum(row["success"] for row in rows) != resume["success_nums"]
                or not math.isclose(sum(row["episode_return"] for row in rows), resume["total_score"], abs_tol=1e-6)):
            raise ValueError("RoboDojo resume totals disagree with raw episodes")
    elif result.get("details") or result.get("score") != 0 or result.get("success_rate") != 0:
        raise ValueError("invalid empty RoboDojo boundary")
    state = resume["worldaakit_boundary"]
    if (state.get("schema") != 1 or len(state["seed_list"]) != len(set(state["seed_list"]))
            or type(state["seed_index"]) is not int or not 0 <= state["seed_index"] <= len(state["seed_list"])):
        raise ValueError("invalid saved native layout queue")
    pending = state.get("pending_seeds")
    if pending is not None:
        seeds = [seed for seed in pending if seed is not None]
        if (len(pending) != state["num_envs"] or len(seeds) != len(set(seeds))
                or not seeds or set(seeds) - set(state["seed_list"])
                or set(seeds) & set(resume["abandoned_layout_ids"])):
            raise ValueError("invalid native replacement layout batch")


def run_managed(benchmark, case, lane, workspace, attempt_dir, context, timeout_seconds, environment, arguments,
                render_fix=False, refine=None):
    store = make_store(benchmark.path("batch_cache_dir"), case, lane, workspace, benchmark.options, render_fix)
    run_id = "worldaakit-" + store.key[:16]
    def parse(result, count):
        return parse_robodojo_result(result, task=case.id, expected=count,
                                    dimension=case.metadata["dimension"], seed=case.metadata["seed"])
    def validate(payload):
        return validate_boundary(payload, case, run_id, parse)
    started = time.monotonic()
    with store.locked():
        native = attempt_dir / "native"
        native.mkdir()
        data = store.root / "native-data"
        data.mkdir(exist_ok=True)
        leaf = workspace / "eval_result/RoboDojo" / case.id / lane.name / case.metadata["environment_config"] / f"{case.metadata['seed']}_ckpt_name={CKPT_NAME},action_type={case.metadata['action_type']}"
        link_asset(leaf, data)
        resume_path = data / f"_resume_{run_id}.json"
        result_path = data / run_id / "_result.json"
        previous, records = None, []
        for index, path in enumerate(sorted(store.root.glob("episode-*.json"))):
            if path.name != f"episode-{index:05d}.json":
                raise ValueError("gap in native batch recovery chain")
            record = store.load(index, validate)
            if previous and record["payload"].get("policy_state_before") != previous["policy_state_after"]:
                raise ValueError("discontinuous policy RNG recovery chain")
            previous = record["payload"]
            records.append(record)
        if previous:
            lane.restore(previous["policy_state_after"])
        def retain_validated_prefix():
            # Accounting is separate from this immutable native cache. Only
            # loaded/validated or just-sealed batches may contribute outcomes.
            atomic_json(attempt_dir / "native-prefix.json", {
                "rows": parse(previous["result"], previous["result"]["eval_time"])
                        if previous and previous["result"]["eval_time"] else [],
                "identity": store.key,
                "batch_records": [{"path": str(store.root / f"episode-{i:05d}.json"),
                                   "sha256": digest_file(store.root / f"episode-{i:05d}.json")}
                                  for i in range(len(records))],
            })
        retain_validated_prefix()
        environment = {**environment, "ROBODOJO_RUN_ID": run_id, "WORLDAAKIT_ROBODOJO_PROGRESS": "1",
            "WORLDAAKIT_ROBODOJO_MANAGED": str(HERE / "managed.py")}
        # A batch is the unit the native harness can repeat: it runs under ``supervision.supervise``,
        # its failed attempts counted across runs beside the store.
        mode = supervision.settings(benchmark.options)
        accounting = mode["abnormal_episodes"] == "fail"
        retries = positive_int(benchmark.options.get("batch_attempts", 2), "batch_attempts")
        attempts = max(retries, mode["abnormal_attempts"]) if accounting else retries
        ledger = supervision.AttemptLedger(store.root / "stall-records" if accounting else None,
                                           run=str(getattr(context, "run_dir", attempt_dir)))
        sealed_here = 0
        while previous is None or not previous["complete"]:
            index = len(records)
            before_state = lane.snapshot()
            if not before_state:
                raise ValueError("RoboDojo policy did not expose recoverable RNG state")
            unit = f"{case.id}-batch-{index:03d}"

            def simulate(attempt):
                """One attempt at the batch: its sealed boundary and the error the command still
                raised after sealing it; a command that sealed none is the attempt's failure."""
                folder = native / f"batch-{index:03d}-attempt-{attempt}"
                folder.mkdir()
                boundary = folder / "boundary.json"
                # Reinstall the last committed queue; never resume a corrupt partial batch.
                if resume_path.exists():
                    (folder / "prior-native-resume.json").write_bytes(resume_path.read_bytes())
                if previous is None:
                    resume_path.unlink(missing_ok=True)
                else:
                    atomic_json(resume_path, resume_for_current_store(previous["resume"], result_path))
                    result_path.parent.mkdir(parents=True, exist_ok=True)
                    atomic_json(result_path, previous["result"])
                remaining = timeout_seconds - (time.monotonic() - started)
                if remaining <= 0:
                    raise supervision.DeadlineExhausted("RoboDojo task deadline exhausted")
                limit = float(benchmark.options.get("batch_timeout_seconds", 5400))
                batch_environment, batch_arguments = environment, arguments
                if benchmark.options.get("isaac_isolation_root"):
                    # The store lock serializes this worker across resumptions.
                    # Reuse its local cache while keeping every batch's config
                    # and startup log in its own persistent attempt directory.
                    extra, isolated_environment = isolated_kit(
                        benchmark.options["isaac_isolation_root"], str(store.root), folder)
                    batch_environment = {**environment, **isolated_environment}
                    batch_arguments = list(arguments)
                    offset = next(i for i, value in enumerate(batch_arguments) if value.startswith("--kit_args="))
                    batch_arguments[offset] += " " + " ".join(extra)
                error = None
                try:
                    context.command(audited_entry(batch_arguments, folder / "simulator_imports.json", hooks=lane.hooks),
                        runtime=benchmark.runtime_id, python=True, cwd=workspace,
                        environment={**batch_environment, "WORLDAAKIT_ROBODOJO_BOUNDARY": str(boundary)},
                        name=f"task-{case.id}-batch-{index:03d}-attempt-{attempt}",
                        timeout_seconds=min(remaining, limit),
                        inactivity_timeout_seconds=benchmark.options.get("stall_timeout_seconds", 600),
                        progress_startup_timeout_seconds=benchmark.options.get("simulator_startup_timeout_seconds", 1500))
                except (CommandFailed, TimeoutError) as exception:
                    error = exception
                    atomic_json(folder / "failure.json", {"error": str(error), "batch": index, "attempt": attempt})
                if not boundary.exists():
                    if error is None:
                        error = CommandFailed("native process exited without a sealed batch boundary")
                    # The task's budget, not the batch's, ran out: no failure of this batch.
                    if supervision.classify(error) == supervision.TIMEOUT and remaining <= limit:
                        raise supervision.DeadlineExhausted(str(error)) from error
                    raise refine(error) if accounting and refine else error
                return folder, json.loads(boundary.read_text()), error

            def failed(attempt, error):
                if accounting:
                    supervision.notify(context, f"{case.id} batch {index}: {supervision.classify(error)} "
                                                f"(failed attempt {len(ledger.records(unit))} of {attempts} allowed)")

            def recover():
                lane.restore(before_state)

            # Before a batch is abnormal the policy must still answer, back at the batch's start.
            outcome, abnormal = supervision.supervise(simulate, unit=unit, attempts=attempts, ledger=ledger,
                                                      recover=recover, alive=recover if accounting else None,
                                                      failed=failed)
            if abnormal is not None:
                # The native queue cannot skip a batch: the task ends here, and the benchmark
                # decides what its remaining episodes count as.
                if accounting:
                    mark_abnormal(attempt_dir, unit, index, abnormal, proved=sealed_here > 0)
                raise abnormal.error
            folder, payload, error = outcome
            boundary = folder / "boundary.json"
            validate(payload)
            if previous:
                cursor = payload["resume"]["worldaakit_boundary"]["seed_index"]
                old_cursor = previous["resume"]["worldaakit_boundary"]["seed_index"]
                abandoned = set(payload["resume"]["abandoned_layout_ids"])
                old_abandoned = set(previous["resume"]["abandoned_layout_ids"])
                count_advanced = payload["result"]["eval_time"] > previous["result"]["eval_time"]
                if cursor < old_cursor or not old_abandoned <= abandoned or (cursor == old_cursor and abandoned == old_abandoned and not count_advanced):
                    raise ValueError("native batch did not advance its layout queue or native invalid-layout set")
            if previous:
                for key, value in previous["result"]["details"].items():
                    if payload["result"]["details"].get(key) != value:
                        raise ValueError("native recovery rewrote a completed model outcome")
            if Path(payload["result_path"]).resolve() != result_path.resolve():
                raise ValueError("native result escaped the recovery store")
            if json.loads(result_path.read_text()) != payload["result"]:
                raise ValueError("native result changed after sealing")
            payload["policy_state_before"] = before_state
            payload["policy_state_after"] = lane.snapshot()
            if not payload["policy_state_after"]:
                raise ValueError("completed native batch lacks policy RNG")
            record = store.save(index, payload, provenance=[("imports", folder / "boundary-imports.json"),
                                                            ("raw", boundary)], validate=validate)
            records.append(record)
            # Only a batch with model outcomes proves the lane: RoboDojo seals a batch whose round
            # ended in an exception (a policy call that failed) with no outcome and its layouts skipped.
            outcomes = payload["result"]["eval_time"] > (previous["result"]["eval_time"] if previous else 0)
            previous = payload
            if outcomes:
                sealed_here += 1
                benchmark.proved = True  # a native batch: this lane works
            retain_validated_prefix()
            atomic_json(native / "progress.json", {"completed": payload["result"]["eval_time"],
                "total": case.metadata["episodes"], "batches": len(records), "shutdown_error_after_seal": str(error) if error else None})
        raw = {**previous["result"], **lane.record}
        raw["recovery"] = {"identity": store.key, "batches": len(records), "policy_rng": lane.rng}
        output = native / "result.json"
        atomic_json(output, raw)
        atomic_json(attempt_dir / "simulator_imports.json", {
            "capture_phase": "validated_native_batches", "batches": [record["provenance"] for record in records]})
        return output
