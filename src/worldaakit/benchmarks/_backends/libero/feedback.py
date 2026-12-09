"""LIBERO chat-feedback route: drives any multi-image CHAT model via measured pose servo."""
from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
import time

from worldaakit.context import CommandFailed
from worldaakit.contracts import EvaluationResult
from worldaakit.harness import supervision
from worldaakit.harness.audit import audited_entry
from worldaakit.harness.benchmark import positive_int, save_episode_results, success_value
from worldaakit.harness.episodes import EpisodeStore, atomic_json, digest
from worldaakit.harness.recovery import source_identity
from worldaakit.io import digest_file, stable_hash, write_json
from worldaakit.options import Option
from worldaakit.protocols import CHAT

from . import feedback_scaffold as scaffold
from . import unified
from .base import CLIENTS, LIBERO_SOURCE, LiberoBase, Profile, aggregate_libero, integer

CLIENT_MODULE = f"{__package__}.clients.feedback"

CHAT_CONTRACT = CHAT.flags("image", "multi_image", "interleaved")
CLIENT_FILES = ("feedback.py", "feedback_utils.py", "motion.py")

FEEDBACK_OPTIONS = {
    "feedback_protocol": Option(
        type=str,
        default=scaffold.KNOBS["feedback_protocol"],
        description="feedback JSON parsing mode: A1 (direct/fenced/embedded) or A (whole JSON only)",
    ),
    "memory": Option(
        type=bool,
        default=scaffold.KNOBS["memory"],
        description="keep an episode-local scratchpad and recent turns",
    ),
    "max_calls": Option(
        type=int,
        default=scaffold.KNOBS["max_calls"],
        description="model calls per episode, 1..200",
    ),
    "max_tokens": Option(
        type=int,
        default=scaffold.KNOBS["max_tokens"],
        description="output tokens per call, 256..8192",
    ),
    "reasoning_effort": Option(
        type=str,
        default=scaffold.KNOBS["reasoning_effort"],
        description="optional reasoning_effort passed to chat models (low, medium, high, xhigh)",
    ),
    "image_history_turns": Option(
        type=int,
        default=scaffold.KNOBS["image_history_turns"],
        description="observation turns whose images each call shows, 1 or 2",
    ),
    **supervision.OPTIONS,
}


def client_sha256():
    return digest({
        **{name: digest_file(CLIENTS / name) for name in CLIENT_FILES},
        "feedback_scaffold.py": scaffold.scaffold_hash(),
    })


def parse_feedback_result(path, *, task, definition, scaffold_config=None):
    value = path if isinstance(path, dict) else json.loads(Path(path).read_text())
    proto = value["protocol"]
    wait_steps = definition["num_steps_wait"]
    max_steps = definition["max_steps"]
    root_seed = definition["seed"]
    expected = {
        "seed": root_seed,
        "environment_rng": unified.SETTINGS["environment_rng"],
        "num_steps_wait": wait_steps,
        "settle_action": list(unified.SETTINGS["settle_action"]),
        "max_steps": max_steps,
        "image_resolution": 256,
        "rotate_images": False,
        "image_orientation": "diag_true_view_vertical_flip_only",
        "action_transform": "feedback_pose_to_native_osc_v1",
        "motion_completion": "measured_pose_or_bounded_native_steps",
        "success": unified.SETTINGS["success"],
    }
    if scaffold_config is not None:
        expected["feedback_protocol"] = scaffold_config["feedback_protocol"]
    if any(type(proto.get(k)) is not type(v) or proto[k] != v for k, v in expected.items()):
        raise ValueError("LIBERO feedback protocol differs")
    scaf = value.get("scaffold", {})
    if scaf.get("robot_spec") != scaffold.ROBOT:
        raise ValueError("LIBERO feedback result did not report the expected robot specification")
    if scaffold_config is not None and scaf.get("configuration") != scaffold_config:
        raise ValueError("LIBERO feedback scaffold configuration changed")
    policy = value.get("policy", {})
    if not isinstance(policy, dict) or not policy.get("model"):
        raise ValueError("LIBERO feedback result does not name the chat model that produced it")
    scales = proto.get("osc_output_max", [])
    if len(scales) != 6 or any(type(v) not in (int, float) or not 0 < v <= 10 for v in scales):
        raise ValueError("native OSC scales missing")
    records = value["episode_records"]
    start = definition.get("episode_start", 0)
    if len(records) != definition["episodes"]:
        raise ValueError("incomplete feedback episodes")
    rows = []
    for i, r in enumerate(records, start):
        expected_seed = unified.episode_seed(task, i, root_seed=root_seed)
        expected_row = {
            "episode_index": i,
            "init_state_index": i,
            "suite": definition["suite"],
            "task_index": definition["task_index"],
            "task_name": definition["task_name"],
            "seed": expected_seed,
        }
        if any(type(r.get(k)) is not type(v) or r[k] != v for k, v in expected_row.items()):
            raise ValueError("native feedback episode identity changed")
        accounted = r.get("accounted_failure")
        if accounted:
            if r.get("success") is not False:
                raise ValueError("LIBERO feedback abnormal episode cannot be a success")
            rows.append({
                "benchmark": "libero",
                "task": task,
                "suite": definition["suite"],
                "task_index": definition["task_index"],
                "task_name": definition["task_name"],
                "episode_id": f"{task}/{i}",
                "init_state_index": i,
                "seed": expected_seed,
                "success": False,
                "episode_length": None,
                "source": "checkpoint" if isinstance(path, dict) else str(path),
                "failure_kind": r.get("failure_kind") or "unknown",
                "accounting_policy": accounted,
                "native_observation": False,
            })
            continue
        steps = integer(r["steps"], "steps", minimum=0)
        succeeded = success_value(r["success"])
        if succeeded and steps < 1:
            raise ValueError("LIBERO feedback episode cannot succeed in zero native steps")
        if steps > max_steps or r["env_steps"] != steps + wait_steps or len(r.get("init_state_sha256", "")) != 64:
            raise ValueError("invalid native feedback step evidence")
        if type(r.get("decisions")) is not int or r["decisions"] < 1:
            raise ValueError("invalid decision count")
        rows.append({
            "benchmark": "libero",
            "task": task,
            "suite": definition["suite"],
            "task_index": definition["task_index"],
            "task_name": definition["task_name"],
            "episode_id": f"{task}/{i}",
            "init_state_index": i,
            "seed": expected_seed,
            "success": succeeded,
            "episode_length": steps,
            "init_state_sha256": r["init_state_sha256"],
            "source": "checkpoint" if isinstance(path, dict) else str(path),
        })
    return rows


class LiberoFeedback(LiberoBase):
    """LIBERO chat-feedback route: runs the measured-feedback scaffold against any CHAT model."""

    protocol = CHAT_CONTRACT
    name = "LIBERO (chat feedback scaffold)"
    profile = Profile("libero-feedback-v4", replan_steps=None)
    options = {**LiberoBase.options, **FEEDBACK_OPTIONS}

    def __init__(self, options=None):
        super().__init__(options)
        if "replan_steps" in self.options:
            raise ValueError("LIBERO chat feedback route does not accept replan_steps")
        if self.options.get("mujoco_gl", "egl") != "egl" or self.options.get("save_video", False):
            raise ValueError("LIBERO requires EGL without additional video renders")
        # Validate scaffold options eagerly.
        self.scaffold_configuration()

    def scaffold_configuration(self):
        return scaffold.configuration(
            robot=scaffold.ROBOT,
            **{name: self.option(name) for name in scaffold.KNOBS},
        )

    def task_definitions(self):
        supervision.settings(self.options)
        return super().task_definitions()

    def execute_task(self, case, service, workspace, attempt_dir, context, timeout_seconds):
        info = case.metadata
        native = attempt_dir / "native"
        native.mkdir()
        scaffold_config = self.scaffold_configuration()
        identity = {
            "benchmark": self.id,
            "bound_protocol": CHAT_CONTRACT.name,
            "source_revision": LIBERO_SOURCE["revision"],
            "simulator_source": source_identity(workspace),
            "client_sha256": client_sha256(),
            "assets_sha256": json.loads(self.path("assets_manifest").read_text())["sha256"],
            "runtime_freeze_sha256": digest_file(self.path("runtime_freeze")),
            "egl_manifest_sha256": digest_file(self.path("egl_manifest")),
            "policy": service["model"],
            "scaffold": scaffold_config,
        }
        store = (
            EpisodeStore(
                self.path("episode_cache_dir"),
                {**identity, "case": {k: v for k, v in info.items() if k != "episodes"}},
            )
            if self.options.get("episode_cache_dir")
            else None
        )
        request = {
            "task": case.id,
            "definition": info,
            "output": str(native),
            "policy": service["url"],
            "scaffold": scaffold_config,
            "identity": identity,
        }
        write_json(native / "request.json", request)
        environment = {
            "PYTHONPATH": str(workspace),
            "CUDA_VISIBLE_DEVICES": self.model_gpu(),
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            "MUJOCO_EGL_DEVICE_ID": self.model_gpu(),
            "LIBERO_CONFIG_PATH": str(workspace / ".libero"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            **self.egl_environment(),
        }
        started = time.monotonic()
        pieces, audits, reused = [], [], []
        mode = supervision.settings(self.options)
        accounting = mode["abnormal_episodes"] == "fail"
        attempts = mode["abnormal_attempts"] if accounting else 1
        ledger = supervision.AttemptLedger(
            store.root / "stall-records" if store and accounting else None,
            run=str(getattr(context, "run_dir", attempt_dir)),
        )
        guard = supervision.FaultGuard(mode["abnormal_streak_limit"], case.id)

        def keep(held, named):
            for index, piece, target, proof in held:
                if named is None:
                    raise ValueError(f"{case.id}: no native episode names the policy of its abnormal episodes")
                piece.update(policy=named["policy"], protocol=named["protocol"], scaffold=named["scaffold"])
                atomic_json(target, piece)
                atomic_json(native / f"episode-{index:03d}-accounted-failure.json", piece["accounted_failure"])
                definition = {**info, "episodes": 1, "episode_start": index}
                parse_feedback_result(piece, task=case.id, definition=definition, scaffold_config=scaffold_config)
                if store:
                    store.save(
                        index,
                        piece,
                        provenance=[("imports", proof), ("raw", target)],
                        validate=lambda v, definition=definition: parse_feedback_result(
                            v, task=case.id, definition=definition, scaffold_config=scaffold_config
                        ),
                    )

        with store.locked() if store else nullcontext():
            for index in range(info["episodes"]):
                definition = {**info, "episodes": 1, "episode_start": index}

                def validate(v, definition=definition):
                    rows = parse_feedback_result(
                        v, task=case.id, definition=definition, scaffold_config=scaffold_config
                    )
                    if not accounting and any(row.get("failure_kind") for row in rows):
                        raise ValueError("abnormal_episodes=raise cannot reuse episodes recorded as abnormal")
                    return rows

                record = store.load(index, validate) if store else None
                if record:
                    pieces.append(record["payload"])
                    reused.append(index)
                    audits.append({"reused": index, "provenance": record["provenance"]})
                    continue
                output = native / f"episode-{index:03d}.json"
                last_audit = attempt_dir / f"simulator_imports-{index:03d}.json"

                def simulate(attempt):
                    nonlocal last_audit
                    remaining = timeout_seconds - (time.monotonic() - started)
                    if remaining <= 0:
                        raise supervision.DeadlineExhausted("LIBERO feedback task deadline exhausted")
                    limit = positive_int(self.options.get("episode_timeout_seconds", 1800), "episode_timeout_seconds")
                    last_audit = attempt_dir / f"simulator_imports-{index:03d}-attempt-{attempt:02d}.json"
                    argv = [
                        "-m", CLIENT_MODULE,
                        "--request", str(native / "request.json"),
                        "--episode", str(index),
                        "--attempt", str(attempt),
                    ]
                    try:
                        context.command(
                            audited_entry(argv, last_audit),
                            runtime=self.runtime_id,
                            python=True,
                            cwd=workspace,
                            environment=environment,
                            name=f"task-{case.id.replace('/', '-')}-episode-{index:03d}-attempt-{attempt:02d}",
                            timeout_seconds=min(remaining, limit),
                        )
                    except TimeoutError as error:
                        if supervision.classify(error) == supervision.TIMEOUT and remaining <= limit:
                            raise supervision.DeadlineExhausted(str(error)) from error
                        raise supervision.diagnose(error) if accounting else error
                    except CommandFailed as error:
                        raise supervision.diagnose(error) if accounting else error

                def failed(attempt, error):
                    if accounting:
                        supervision.notify(
                            context,
                            f"{case.id} episode {index}: {supervision.classify(error)} "
                            f"(failed attempt {len(ledger.records(unit))} of {attempts} allowed)",
                        )

                unit = f"{case.id.replace('/', '-')}-episode-{index:03d}"
                _, abnormal = supervision.supervise(simulate, unit=unit, attempts=attempts, ledger=ledger, failed=failed)
                if abnormal is not None:
                    if not accounting:
                        raise abnormal.error
                    ep_seed = unified.episode_seed(case.id, index, root_seed=info["seed"])
                    detail = {
                        "policy": supervision.POLICY,
                        "kind": abnormal.kind,
                        "task": case.id,
                        "episode": index,
                        "seed": ep_seed,
                        "attempts": abnormal.attempts,
                        "error": str(abnormal.error)[:500],
                        "logs": supervision.evidence(abnormal.error, native / "abnormal-evidence"),
                        "confirmed_by_earlier_run": abnormal.confirmed,
                        "native_observation": False,
                        "root_cause": "undetermined",
                    }
                    piece = {
                        "status": "abnormal",
                        "policy": None,
                        "protocol": None,
                        "scaffold": None,
                        "accounted_failure": detail,
                        "episode_records": [{
                            "episode_index": index,
                            "init_state_index": index,
                            "suite": info["suite"],
                            "task_index": info["task_index"],
                            "task_name": info["task_name"],
                            "seed": ep_seed,
                            "success": False,
                            "accounted_failure": supervision.POLICY,
                            "failure_kind": abnormal.kind,
                        }],
                    }
                    atomic_json(last_audit, {"capture_phase": "abnormal_episode", "origins": {}, "accounted_failure": detail})
                    guard.abnormal((index, piece, output, last_audit), index, abnormal.confirmed and abnormal.kind != supervision.API)
                    supervision.notify(
                        context,
                        f"abnormal episode scored as a failure: {case.id} episode {index} "
                        f"({abnormal.kind}, {abnormal.attempts} failed attempts)",
                    )
                    pieces.append(piece)
                    audits.append({"path": str(last_audit), "sha256": digest_file(last_audit)})
                    atomic_json(native / "progress.json", {"completed": len(pieces), "total": info["episodes"]})
                    continue
                piece = json.loads(output.read_text())
                validate(piece)
                keep(guard.release(), piece)
                native_pieces = [p for p in pieces if not p.get("accounted_failure")]
                def _responder(p):
                    pol = p.get("policy") or {}
                    return (pol.get("model"), pol.get("response_model"), pol.get("system_fingerprint"))
                if native_pieces and _responder(piece) != _responder(native_pieces[0]):
                    raise ValueError("the policy changed between episodes of one task")
                if store:
                    store.save(index, piece, provenance=[("imports", last_audit), ("raw", output)], validate=validate)
                pieces.append(piece)
                audits.append({"path": str(last_audit), "sha256": digest_file(last_audit)})
                atomic_json(native / "progress.json", {"completed": len(pieces), "total": info["episodes"]})
            keep(guard.release(), next((p for p in pieces if not p.get("accounted_failure")), None))
        head = next((p for p in pieces if not p.get("accounted_failure")), pieces[0])
        merged = {
            **{key: value for key, value in head.items() if key != "accounted_failure"},
            "episode_records": [r for p in pieces for r in p["episode_records"]],
            "reused_episode_indices": reused,
        }
        output = native / "result.json"
        atomic_json(output, merged)
        atomic_json(attempt_dir / "simulator_imports.json", {"chunk_records": audits})
        return output

    def validate_result(self, path, case):
        rows = parse_feedback_result(
            path,
            task=case.id,
            definition=case.metadata,
            scaffold_config=self.scaffold_configuration(),
        )
        if (supervision.settings(self.options)["abnormal_episodes"] == "raise"
                and any(row.get("failure_kind") for row in rows)):
            raise ValueError("abnormal_episodes=raise cannot reuse episodes recorded as abnormal")
        return rows

    def evaluate(self, cases, predictions, context):
        result = super().evaluate(cases, predictions, context)
        scaffold_config = self.scaffold_configuration()
        population = {}
        for row in result.samples:
            population.setdefault(row["task"], []).append((row["episode_id"], row.get("init_state_sha256")))
        assets_sha = (
            json.loads(self.path("assets_manifest").read_text())["sha256"]
            if self.options.get("assets_manifest")
            else None
        )
        metadata = {
            **result.metadata,
            "scaffold": {
                "controller": scaffold_config["version"],
                "scaffold_sha256": scaffold.scaffold_hash(),
                "configuration": scaffold_config,
            },
            "environment_comparison_key": stable_hash({
                "protocol": unified.effective_settings(cases[0].metadata if cases else None),
                "bound_protocol": CHAT_CONTRACT.name,
                "source": LIBERO_SOURCE["revision"],
                "assets": assets_sha,
                "population": population,
                "scaffold": scaffold_config,
            }),
        }
        abnormal = supervision.abnormal_statistics(result.samples) if isinstance(result, EvaluationResult) else None
        rows = list(result.samples)
        metrics = dict(result.metrics)
        if abnormal:
            metrics.update(
                native_episodes=float(abnormal["native_episodes"]),
                abnormal_episodes=float(abnormal["failed_episodes"]),
                abnormal_ratio=abnormal["ratio"],
            )
            metadata.update(
                scoring_complete=metadata["protocol_complete"],
                protocol_complete=False,
                claim_level="evaluation_with_accounted_failures",
                accounting_policy=abnormal["policies"],
                abnormal_episodes=abnormal,
                claim_limitations=[
                    *metadata.get("claim_limitations", ()),
                    "episodes whose simulator hung, crashed or timed out on every allowed attempt are scored as failures",
                ],
            )
            supervision.report_abnormal(context, abnormal, supervision.settings(self.options)["abnormal_warn_ratio"])
        _, tasks, suites = aggregate_libero(rows)
        artifacts = save_episode_results(context, rows, {"metrics": metrics, "tasks": tasks, "suites": suites, **metadata})
        return EvaluationResult(metrics=metrics, samples=tuple(rows), artifacts=artifacts, metadata=metadata)
