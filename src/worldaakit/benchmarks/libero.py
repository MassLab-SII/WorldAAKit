"""Unified LIBERO evaluation across OSC action policies and chat-feedback VLM models."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import ClassVar

from worldaakit.api.channel import connect
from worldaakit.contracts import EvaluationResult
from worldaakit.harness.audit import audited_entry
from worldaakit.harness.benchmark import positive_int, save_episode_results
from worldaakit.harness.episodes import EpisodeStore, digest
from worldaakit.harness.recovery import source_identity
from worldaakit.io import digest_file, stable_hash, write_json
from worldaakit.protocols.robot import ROBOT_LIBERO_OSC_POSE, ROBOT_LIBERO_OSC_POSE_JOINTS

from ._backends.libero import unified
from ._backends.libero.base import (
    LIBERO_SOURCE,
    LiberoBase,
    Profile,
    aggregate_libero,
)
from ._backends.libero.clients import unified as client
from ._backends.libero.feedback import CHAT_CONTRACT, FEEDBACK_OPTIONS, LiberoFeedback

SOURCE = LIBERO_SOURCE


class Libero(LiberoBase):
    """LIBERO across OSC policies (``robot.libero.osc_pose`` / ``osc_pose_joints``)
    and multi-image chat models (``chat`` with the built-in measured-feedback scaffold)."""

    id = "libero"
    name = "LIBERO"
    protocols = (ROBOT_LIBERO_OSC_POSE, ROBOT_LIBERO_OSC_POSE_JOINTS, CHAT_CONTRACT)
    aliases = {
        "libero-unified": None,
        "libero-unified-rot6d": ROBOT_LIBERO_OSC_POSE.name,
        "libero-unified-rot6d-step": ROBOT_LIBERO_OSC_POSE.name,
    }
    alias_options = {
        "libero-unified-rot6d": {"replan_steps": 16},
        "libero-unified-rot6d-step": {"replan_steps": 1},
    }
    options: ClassVar = {**LiberoBase.options, **FEEDBACK_OPTIONS}
    profile = Profile("libero-v2")
    interface = "osc"

    @classmethod
    def implementation_for(cls, protocol):
        return LiberoFeedback if protocol == CHAT_CONTRACT.name else cls

    def __init__(self, options=None):
        super().__init__(options)
        feedback_only = set(FEEDBACK_OPTIONS) & set(self.options)
        if feedback_only:
            raise ValueError(f"LIBERO OSC route does not accept feedback options: {sorted(feedback_only)}")
        if positive_int(self.options.get("attempts", 1), "attempts") != 1:
            raise ValueError("LIBERO OSC route does not automatically retry tasks")
        if self.options.get("mujoco_gl", "egl") != "egl" or self.options.get("save_video", False):
            raise ValueError("LIBERO requires EGL without additional video renders")

    def worker_identity(self):
        return digest({
            str(index): digest_file(module.__file__)
            for index, module in enumerate((unified, client))
        })

    def execute_task(self, case, service, workspace, attempt_dir, context, timeout_seconds):
        started = time.monotonic()
        out = attempt_dir / "native"
        out.mkdir()
        effective = unified.effective_settings(case.metadata)
        bound = self.bound_protocol or ROBOT_LIBERO_OSC_POSE.name
        identity = {
            "policy": service["model"],
            "bound_protocol": bound,
            "source_revision": SOURCE["revision"],
            "simulator_source": source_identity(workspace),
            "worker_sha256": self.worker_identity(),
            "assets_sha256": json.loads(self.path("assets_manifest").read_text())["sha256"],
            "runtime_freeze_sha256": digest_file(self.path("runtime_freeze")),
            "egl_manifest_sha256": digest_file(self.path("egl_manifest")),
        }
        request = {
            "task": case.id,
            "definition": case.metadata,
            "output": str(out),
            "policy": service["url"],
            "interface": self.interface,
            "identity": identity,
        }
        write_json(out / "request.json", request)
        environment = {
            "PYTHONPATH": str(workspace),
            "LIBERO_CONFIG_PATH": str(workspace / ".libero"),
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            "CUDA_VISIBLE_DEVICES": self.model_gpu(),
            "MUJOCO_EGL_DEVICE_ID": self.model_gpu(),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            **self.egl_environment(),
        }

        def command(index=None):
            suffix = "manifest" if index is None else f"episode-{index:03d}"
            audit = attempt_dir / (suffix + "-imports.json")
            argv = ["-m", client.__name__, "--request", str(out / "request.json")]
            if index is not None:
                argv.extend(("--episode", str(index)))
            remaining = timeout_seconds - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError("LIBERO task deadline exhausted")
            context.command(
                audited_entry(argv, audit),
                runtime=self.runtime_id,
                python=True,
                cwd=workspace,
                environment=environment,
                name=case.id.replace("/", "-") + "-" + suffix,
                timeout_seconds=min(
                    remaining,
                    positive_int(self.options.get("episode_timeout_seconds", 1800), "episode_timeout_seconds"),
                ),
            )
            return audit

        manifest_audit = command()
        manifest = json.loads((out / "manifest.json").read_text())
        client.validate_manifest(manifest, case.id, case.metadata["episodes"], root_seed=case.metadata["seed"])
        pieces, audits, reused = [], [{"path": str(manifest_audit), "sha256": digest_file(manifest_audit)}], []
        with connect(service["url"]) as policy:
            resumable = identity["policy"].get("content") and policy.endpoint.get("constraints", {}).get("policy_rng")
            cache = self.path("episode_cache_dir", required=False) if resumable else None
            store = EpisodeStore(
                cache or out / "episodes",
                {
                    **identity,
                    "case": case.metadata,
                    "interface": self.interface,
                    "protocol": effective,
                    "population": manifest["sha256"],
                },
            )
            with store.locked():
                store.set_manifest(manifest)
                missing = False
                for index in range(case.metadata["episodes"]):
                    definition = {
                        **case.metadata,
                        "episodes": 1,
                        "episode_start": index,
                        "total_episodes": case.metadata["episodes"],
                    }

                    def validate(value, definition=definition):
                        rows = client.parse_result(
                            value,
                            task=case.id,
                            definition=definition,
                            interface=self.interface,
                            identity=identity,
                        )
                        if (pieces and pieces[-1]["records"][0]["rng_after_sha256"]
                                != value["records"][0]["rng_before_sha256"]):
                            raise ValueError("LIBERO policy RNG sequence is discontinuous")
                        return rows

                    saved = store.load(index, validate)
                    if saved:
                        if missing:
                            raise ValueError("LIBERO recovery requires a contiguous episode prefix")
                        piece = saved["payload"]
                        restored = client.sampling_state(policy, piece["records"][0]["rng_after"])
                        if restored != piece["records"][0]["rng_after"]:
                            raise ValueError("policy RNG did not restore exactly")
                        reused.append(index)
                        audits.append({"reused": index, "provenance": saved["provenance"]})
                    else:
                        missing = True
                        audit = command(index)
                        path = out / f"episode-{index:03d}.json"
                        piece = json.loads(path.read_text())
                        validate(piece)
                        store.save(
                            index,
                            piece,
                            provenance=[
                                ("native", path),
                                ("imports", audit),
                                ("trace", Path(piece["records"][0]["trace"])),
                            ],
                            validate=validate,
                        )
                        audits.append({"path": str(audit), "sha256": digest_file(audit)})
                    pieces.append(piece)
                    write_json(
                        out / "progress.json",
                        {"completed": len(pieces), "total": case.metadata["episodes"], "reused": reused},
                    )
        value = {
            **pieces[0],
            "records": [record for piece in pieces for record in piece["records"]],
            "successes": sum(piece["successes"] for piece in pieces),
            "reused_episodes": reused,
        }
        value["success_rate"] = value["successes"] / len(value["records"])
        client.parse_result(
            value,
            task=case.id,
            definition=case.metadata,
            interface=self.interface,
            identity=identity,
        )
        write_json(attempt_dir / "simulator_imports.json", {"episode_records": audits})
        write_json(out / "result.json", value)
        return out / "result.json"

    def validate_result(self, path, case):
        value = json.loads(Path(path).read_text())
        identity = value["identity"]
        expected_protocol = self.bound_protocol or ROBOT_LIBERO_OSC_POSE.name
        if (identity.get("source_revision") != SOURCE["revision"]
                or identity.get("bound_protocol") != expected_protocol
                or identity.get("worker_sha256") != self.worker_identity()
                or identity.get("assets_sha256") != json.loads(self.path("assets_manifest").read_text())["sha256"]
                or identity.get("runtime_freeze_sha256") != digest_file(self.path("runtime_freeze"))
                or identity.get("egl_manifest_sha256") != digest_file(self.path("egl_manifest"))):
            raise ValueError("LIBERO source, protocol, runtime or assets changed")
        return [
            {"benchmark": self.id, **row}
            for row in client.parse_result(value, task=case.id, definition=case.metadata, interface=self.interface)
        ]

    def result_claims(self, cases, complete, configured_complete):
        effective = unified.effective_settings(cases[0].metadata if cases else None)
        return {
            **super().result_claims(cases, complete, configured_complete),
            "native_protocol": effective,
            "action_interface": self.interface,
            "claim_limitations": ["single evaluation seed"],
        }

    def evaluate(self, cases, predictions, context):
        result = super().evaluate(cases, predictions, context)
        rows = list(result.samples)
        effective = unified.effective_settings(cases[0].metadata if cases else None)
        replan = sorted({case.metadata["replan_steps"] for case in cases})
        metadata = {
            **result.metadata,
            "environment_comparison_key": stable_hash({
                "protocol": effective,
                "replan_steps": replan[0] if len(replan) == 1 else replan,
                "bound_protocol": self.bound_protocol or ROBOT_LIBERO_OSC_POSE.name,
                "source": SOURCE["revision"],
                "assets": json.loads(self.path("assets_manifest").read_text())["sha256"],
                "population": {row["task"]: row["manifest_sha256"] for row in rows},
            }),
        }
        _, tasks, suites = aggregate_libero(rows)
        artifacts = save_episode_results(
            context, rows, {"metrics": dict(result.metrics), "tasks": tasks, "suites": suites, **metadata}
        )
        return EvaluationResult(metrics=result.metrics, samples=tuple(rows), artifacts=artifacts, metadata=metadata)


__all__ = ["Libero", "LiberoFeedback", "SOURCE"]
