"""Run pinned official loop functions without importing VidMan's model loader."""

from __future__ import annotations

import ast
import contextlib
import copy
import logging
import os
import time
from pathlib import Path

from worldaakit.api.channel import connect
from worldaakit.io import digest_file, write_json

from . import (
    CALVIN,
    CHAIN_LENGTH,
    MANIFEST_SHA256,
    POPULATION,
    SCHEMA,
    SOURCE_SHA256,
    VIDMAN,
    sequence_manifest,
)
from .trace import Trace, note_error


def emit(trace, kind, payload, **ids):
    if trace is not None:
        trace.emit(kind, payload, **ids)


def record_failure(trace, kind, error, **ids):
    try:
        emit(trace, kind, {"error_type": type(error).__name__}, **ids)
    except BaseException as recording_error:  # noqa: BLE001 -- preserve primary failure
        note_error(error, recording_error, "recording the failure")


def load_official_loops(path, initial_state, *, feedback_rollout=None):
    """Compile the two unmodified functions, leaving training imports/main inert.

    The complete source is fetched and verified by Runtime.sources; its bytes
    are additionally identified in every result. No upstream source is copied,
    patched or written by this integration.
    """
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    names = {"evaluate_sequence", "rollout"}
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    if {node.name for node in functions} != names or len(functions) != 2:
        raise ValueError(
            "pinned VidMan evaluate_sequence/rollout functions are missing"
        )
    if any(
        node.decorator_list
        or node.args.defaults
        or any(node.args.kw_defaults)
        or node.returns
        or any(arg.annotation for arg in node.args.args)
        for node in functions
    ):
        raise ValueError("unexpected executable definitions in pinned VidMan loops")
    namespace = {
        "get_env_state_for_initial_condition": initial_state,
        "time": time,
        "copy": copy,
    }
    exec(  # noqa: S102 -- verified function bodies; no upstream model imports/main
        compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"),
        namespace,
    )
    if feedback_rollout is not None:
        namespace["rollout"] = feedback_rollout
    return namespace["evaluate_sequence"]


def load_initial_state(path, *, hasher=None):
    """Use CALVIN's reset helpers without its unrelated policy/trainer imports."""
    import numpy as np
    import pyhash

    if digest_file(path) != SOURCE_SHA256["initial_state"]:
        raise ValueError("pinned CALVIN initial-state helper changed")
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"temp_seed", "get_env_state_for_initial_condition"}
    ]
    if len(functions) != 2:
        raise ValueError("CALVIN initial-state helpers are missing")
    namespace = {
        "np": np,
        "pi": np.pi,
        "contextlib": contextlib,
        "hasher": hasher or pyhash.fnv1_32(),
    }
    exec(  # noqa: S102 -- byte-pinned helpers, excludes policy/trainer imports
        compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return namespace["get_env_state_for_initial_condition"]


def configure_egl(cuda_device, egl_device=None):
    """EGL enumeration need not match CUDA; use CALVIN's own device probe."""
    from calvin_env.utils.utils import EglDeviceNotFoundError, get_egl_device_id

    if egl_device is None:
        try:
            egl_device = get_egl_device_id(cuda_device)
        except EglDeviceNotFoundError:
            # Same fallback as VidMan's CalvinEnvWrapperRaw.set_egl_device.
            logging.getLogger(__name__).warning(
                "CALVIN EGL device probe failed; falling back to device 0"
            )
            egl_device = 0
    os.environ["EGL_VISIBLE_DEVICES"] = str(egl_device)
    return egl_device


class Policy:
    def __init__(self, channel, context, case_id, trace=None):
        self.channel, self.context, self.case_id = channel, context, case_id
        self.trace = trace
        self.turn = 0
        self.subtasks = []
        self.index = None

    def begin(self, index, chain):
        self.index, self.chain, self.subtasks = index, chain, []

    def ids(self):
        return {
            "case_id": self.case_id,
            "episode_id": f"calvin/{self.index:04d}"
            if self.index is not None
            else None,
            "subtask_index": len(self.subtasks) - 1,
            "turn_id": self.turn,
        }

    def reset(self):
        task = self.chain[len(self.subtasks)]
        self.subtasks.append({"task": task, "steps": 0, "success": False})
        session = f"calvin/{self.index:04d}/subtask/{len(self.subtasks) - 1}"
        emit(
            self.trace,
            "calvin.policy.reset.started",
            {"session_id": session},
            **self.ids(),
        )
        try:
            self.channel.reset(session)
        except BaseException as error:
            record_failure(
                self.trace, "calvin.policy.reset.failed", error, **self.ids()
            )
            raise
        emit(self.trace, "calvin.policy.reset", {"session_id": session}, **self.ids())

    def step(self, observation, goal):
        import numpy as np

        frames = observation["rgb_obs"]
        for name in ("rgb_static", "rgb_gripper"):
            frame = np.asarray(frames[name])
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(f"{name} must be original H×W×3 uint8 RGB")
        state = np.asarray(observation["robot_obs"])
        if state.shape != (15,) or not np.isfinite(state).all():
            raise ValueError("CALVIN robot_obs must contain 15 finite values")
        inputs = {
            "image": frames["rgb_static"],
            "wrist_image": frames["rgb_gripper"],
            "robot_obs": state.tolist(),
            "prompt": goal,
        }
        self.subtasks[-1]["instruction"] = goal
        emit(self.trace, "calvin.policy.input", inputs, **self.ids())
        try:
            answer = self.channel.invoke(inputs, turn=self.turn)
        except BaseException as error:
            record_failure(self.trace, "calvin.policy.failed", error, **self.ids())
            raise
        # Preserve the unmodified response before action parsing or float32 conversion.
        emit(self.trace, "calvin.policy.output", answer, **self.ids())
        if provenance := getattr(self.channel, "provenance", None):
            emit(self.trace, "calvin.policy.provenance", provenance, **self.ids())
        action = np.asarray(answer["action"], dtype=np.float32)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError(
                "CALVIN needs one finite seven-dimensional relative action"
            )
        emit(
            self.trace,
            "calvin.policy.action",
            {"action": action, "parser": "calvin.action-vector-float32/v1"},
            **self.ids(),
        )
        self.turn += 1
        # The released test_chunk_size=1 replans after every applied action.
        return action[None]


class Environment:
    """Trace raw simulator operations and the official gripper conversion."""

    def __init__(self, env, policy=None):
        self.env = env
        self.policy = policy

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _ids(self, applied=False):
        ids = self.policy.ids() if self.policy is not None else {}
        if applied and self.policy is not None:
            ids["turn_id"] = self.policy.turn - 1
        return ids

    @property
    def trace(self):
        return self.policy.trace if self.policy is not None else None

    def _call(self, name, payload, *args, applied=False, **kwargs):
        ids = self._ids(applied=applied)
        emit(self.trace, f"simulator.{name}.started", payload, **ids)
        try:
            result = getattr(self.env, name)(*args, **kwargs)
        except BaseException as error:
            record_failure(self.trace, f"simulator.{name}.failed", error, **ids)
            raise
        emit(self.trace, f"simulator.{name}.completed", {"result": result}, **ids)
        return result

    def reset(self, *args, **kwargs):
        return self._call("reset", {"args": args, "kwargs": kwargs}, *args, **kwargs)

    def get_obs(self):
        return self._call("get_obs", {})

    def get_info(self):
        return self._call("get_info", {})

    def step(self, action):
        import numpy as np

        value = np.asarray(action).copy()
        if value.shape != (7,) or not np.isfinite(value).all():
            raise ValueError("invalid CALVIN environment action")
        value[-1] = 1 if value[-1] > 0 else -1
        return self._call(
            "step",
            {"action": value, "action_transform": "calvin.gripper-sign/v1"},
            value,
            applied=True,
        )

    def close(self):
        # Even an evidence-write failure must not leave the simulator open.
        recording_error = None
        try:
            emit(self.trace, "simulator.close.started", {}, **self._ids())
        except BaseException as error:  # noqa: BLE001 -- close the simulator before rethrow
            recording_error = error
        try:
            self.env.close()
        except BaseException as error:
            record_failure(self.trace, "simulator.close.failed", error, **self._ids())
            if recording_error is not None:
                note_error(error, recording_error, "recording simulator close")
            raise
        if recording_error is not None:
            raise recording_error
        emit(self.trace, "simulator.close.completed", {}, **self._ids())


class Oracle:
    def __init__(self, oracle, policy):
        self.oracle, self.policy = oracle, policy

    def get_task_info_for_set(self, start, current, tasks):
        ids = {**self.policy.ids(), "turn_id": self.policy.turn - 1}
        emit(
            self.policy.trace,
            "calvin.oracle.input",
            {
                "start_info": start,
                "current_info": current,
                "tasks": sorted(tasks),
            },
            **ids,
        )
        try:
            result = self.oracle.get_task_info_for_set(start, current, tasks)
        except BaseException as error:
            record_failure(self.policy.trace, "calvin.oracle.failed", error, **ids)
            raise
        record = self.policy.subtasks[-1]
        record["steps"] += 1
        record["success"] = bool(result)
        emit(
            self.policy.trace,
            "calvin.oracle.result",
            {"matched_tasks": sorted(result)},
            **ids,
        )
        return result


def evaluate_shard(
    env,
    channel,
    oracle,
    annotations,
    sequences,
    definition,
    evaluate_sequence,
    context,
    case_id,
    trace=None,
):
    """An independent chain population; the official loop owns all success/stop decisions."""
    policy = Policy(channel, context, case_id, trace=trace)
    checker = Oracle(oracle, policy)
    rows = []
    recorded = Environment(env, policy)
    failure = None
    try:
        for index in range(definition["first"], definition["last"]):
            initial, chain = sequences[index]
            policy.begin(index, list(chain))
            emit(
                trace,
                "calvin.chain.started",
                {"initial_condition": list(initial.items()), "sequence": list(chain)},
                case_id=case_id,
                episode_id=f"calvin/{index:04d}",
            )
            count = evaluate_sequence(
                recorded,
                policy,
                checker,
                initial,
                chain,
                annotations,
                False,
                None,
                index,
                definition["max_steps"],
            )
            row = {
                "episode_id": f"calvin/{index:04d}",
                "sequence_index": index,
                "sequence": list(chain),
                "initial_condition": list(initial.items()),
                "completed": count,
                "subtasks": copy.deepcopy(policy.subtasks),
                "steps": sum(item["steps"] for item in policy.subtasks),
            }
            rows.append(row)
            emit(
                trace,
                "calvin.chain.completed",
                row,
                case_id=case_id,
                episode_id=row["episode_id"],
            )
            context.report_progress(
                len(rows), definition["last"] - definition["first"], unit="chains"
            )
    except BaseException as error:
        failure = error
        record_failure(trace, "calvin.chain.failed", error, **policy.ids())
        raise
    finally:
        try:
            recorded.close()
        except BaseException as close_error:
            if failure is None:
                raise
            note_error(failure, close_error, "closing the simulator")
    return rows


def run(payload, context):
    # The production entry point always writes evidence, including on failures.
    with Trace(payload["trace"]) as trace:
        trace.emit(
            "calvin.shard.started",
            {
                "definition": payload["definition"],
                "expected_source_sha256": SOURCE_SHA256,
            },
            case_id=payload["case_id"],
        )
        output = _run(payload, context, trace)
        trace.emit("calvin.shard.completed", {}, case_id=payload["case_id"])
        return output


def _run(payload, context, trace):
    # All simulator/ML imports stay in this prepared, independently audited process.
    import hydra
    import numpy as np
    from calvin_env.envs.play_table_env import get_env
    from omegaconf import OmegaConf

    if np.__version__ != "1.26.3":
        raise ValueError("VidMan's pinned evaluation uses numpy==1.26.3")
    calvin = Path(payload["calvin_root"])
    vidman = Path(payload["vidman_root"])
    config = calvin / "calvin_models/conf"
    evaluator = vidman / "scripts/evaluate.py"
    scene = vidman / "fake_dataset/validation/.hydra/merged_config.yaml"
    files = {
        "evaluator": evaluator,
        "sequences": calvin
        / "calvin_models/calvin_agent/evaluation/multistep_sequences.py",
        "initial_state": calvin / "calvin_models/calvin_agent/evaluation/utils.py",
        "tasks": config / "callbacks/rollout/tasks/new_playtable_tasks.yaml",
        "annotations": config / "annotations/new_playtable_validation.yaml",
        "scene": scene,
    }
    identities = {name: digest_file(path) for name, path in files.items()}
    if identities != SOURCE_SHA256:
        raise ValueError(
            "CALVIN native sources differ from the pinned evaluation release"
        )
    trace.emit(
        "calvin.sources.verified",
        {
            "source_sha256": identities,
            "vidman_revision": VIDMAN["revision"],
            "calvin_revision": CALVIN["revision"],
        },
        case_id=payload["case_id"],
    )
    hasher = feedback_rollout = None
    if payload["definition"].get("controller") == "feedback-v4":
        from .feedback import reset_seed, rollout

        hasher, feedback_rollout = reset_seed, rollout
    evaluate_sequence = load_official_loops(
        evaluator,
        load_initial_state(files["initial_state"], hasher=hasher),
        feedback_rollout=feedback_rollout,
    )
    manifest = sequence_manifest()
    sequences = [(dict(item["initial_condition"]), item["tasks"]) for item in manifest]
    oracle = hydra.utils.instantiate(OmegaConf.load(files["tasks"]))
    annotations = OmegaConf.load(files["annotations"])
    obs_space = {
        "rgb_obs": ["rgb_static", "rgb_gripper"],
        "depth_obs": [],
        "state_obs": ["robot_obs"],
        "actions": ["rel_actions"],
        "language": ["language"],
    }
    configure_egl(payload["cuda_device"], payload.get("egl_device"))
    with connect(payload["policy"]) as policy:
        env = get_env(scene.parent.parent, obs_space=obs_space, show_gui=False)
        rows = evaluate_shard(
            env,
            policy,
            oracle,
            annotations,
            sequences,
            payload["definition"],
            evaluate_sequence,
            context,
            payload["case_id"],
            trace=trace,
        )
        result = {
            "schema_version": SCHEMA,
            "vidman_revision": VIDMAN["revision"],
            "calvin_revision": CALVIN["revision"],
            "population": POPULATION,
            "chain_length": CHAIN_LENGTH,
            "replan_steps": None if feedback_rollout else 1,
            "controller": payload["definition"].get("controller", "relative"),
            **{
                key: payload["definition"][key]
                for key in ("first", "last", "max_steps")
            },
            "sequence_manifest_sha256": MANIFEST_SHA256,
            "source_sha256": identities,
            "policy": policy.model,
            "episode_records": rows,
        }
    write_json(Path(payload["output"]), result)
    return str(payload["output"])
