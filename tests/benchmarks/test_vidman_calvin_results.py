"""Reject malformed result records, identities, and trace evidence integrity for CALVIN chains."""

from __future__ import annotations

import copy
import hashlib
import io
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from benchmarks.test_vidman_calvin import result

from worldaakit.benchmarks._backends.vidman_calvin import native
from worldaakit.benchmarks._backends.vidman_calvin.results import (
    parse_result,
    policy_fingerprint,
)
from worldaakit.benchmarks._backends.vidman_calvin.trace import SCHEMA, Trace


def parse(tmp_path, value):
    path = tmp_path / "result.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return parse_result(path, definition={"first": 0, "last": 3, "max_steps": 2})


@pytest.mark.parametrize("value", [None, [], "result", 1, True])
def test_result_root_must_be_an_object(tmp_path, value):
    with pytest.raises(ValueError, match="must be an object"):
        parse(tmp_path, value)


@pytest.mark.parametrize("value", [None, [], "record", 1, True])
@pytest.mark.parametrize("level", ["episode", "subtask"])
def test_nested_records_must_be_objects(tmp_path, value, level):
    document = result()
    if level == "episode":
        document["episode_records"][0] = value
    else:
        document["episode_records"][0]["subtasks"][0] = value
    with pytest.raises(ValueError, match="records must be objects"):
        parse(tmp_path, document)


@pytest.mark.parametrize("key,value", [("led", True), ("led", 1.0), ("grasped", False)])
def test_initial_condition_keeps_json_types_in_reset_seed(tmp_path, key, value):
    document = result()
    for pair in document["episode_records"][0]["initial_condition"]:
        if pair[0] == key:
            pair[1] = value
    with pytest.raises(ValueError, match="initial condition differs"):
        parse(tmp_path, document)


def test_complete_policy_identity_is_valid_and_canonical(tmp_path):
    identity = {
        "id": "fixture-policy",
        "version": "1",
        "options": {"precision": "fp32", "nested": {"a": 1, "b": [None, False]}},
        "content": {"checkpoint": "a" * 64},
    }
    reordered = {
        "content": {"checkpoint": "a" * 64},
        "options": {"nested": {"b": [None, False], "a": 1}, "precision": "fp32"},
        "version": "1",
        "id": "fixture-policy",
    }
    assert policy_fingerprint(identity) == policy_fingerprint(reordered)
    assert len(policy_fingerprint(identity)) == 64
    document = result()
    document["policy"] = identity
    assert parse(tmp_path, document)["policy"] == identity


@pytest.mark.parametrize("field", ["options", "content"])
def test_policy_fingerprint_distinguishes_result_affecting_identity(field):
    before = {
        "id": "fixture-policy",
        "version": "1",
        "options": {"checkpoint": "a"},
        "content": {"checkpoint": "a"},
    }
    after = copy.deepcopy(before)
    after[field]["checkpoint"] = "b"
    assert policy_fingerprint(before) != policy_fingerprint(after)


def test_policy_fingerprint_preserves_json_types():
    identity = {"id": "fixture-policy", "version": "1", "options": {"seed": 1}}
    fingerprint = policy_fingerprint(identity)
    identity["options"]["seed"] = True
    assert policy_fingerprint(identity) != fingerprint
    identity["options"]["seed"] = 1.0
    assert policy_fingerprint(identity) != fingerprint


@pytest.mark.parametrize(
    "identity",
    [
        None,
        [],
        {},
        {"id": "fixture-policy", "version": 1},
        {"id": "fixture-policy", "version": "1", "options": []},
        {"id": "fixture-policy", "version": "1", "options": None},
        {"id": "fixture-policy", "version": "1", "content": float("nan")},
        {"id": "fixture-policy", "version": "1", "content": float("inf")},
        {"id": "fixture-policy", "version": "1", "options": {1: "coerced key"}},
        {"id": "fixture-policy", "version": "1", "content": (1, 2)},
        {"id": "fixture-policy", "version": "1", "content": {"unsupported": object()}},
    ],
)
def test_policy_fingerprint_rejects_invalid_or_non_json_identity(identity):
    with pytest.raises(ValueError):
        policy_fingerprint(identity)


def test_policy_fingerprint_rejects_cycles_but_accepts_shared_json_values():
    values = []
    identity = {
        "id": "fixture-policy",
        "version": "1",
        "options": {"a": values, "b": values},
    }
    assert policy_fingerprint(identity)
    values.append(values)
    with pytest.raises(ValueError, match="acyclic JSON"):
        policy_fingerprint(identity)


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf"), float("-inf")])
def test_result_rejects_nonfinite_json_values_anywhere(tmp_path, nonfinite):
    document = result()
    document["unscored_metadata"] = nonfinite
    with pytest.raises(ValueError, match="finite JSON"):
        parse(tmp_path, document)


def test_result_rejects_overflowed_json_numbers(tmp_path):
    path = tmp_path / "result.json"
    path.write_text(
        json.dumps(result()).replace('"population": 1000', '"population": 1e999')
    )
    with pytest.raises(ValueError, match="finite JSON"):
        parse_result(path, definition={"first": 0, "last": 3, "max_steps": 2})


def test_result_validates_optional_policy_options(tmp_path):
    document = result()
    document["policy"]["options"] = "invalid"
    with pytest.raises(ValueError, match="options must be an object"):
        parse(tmp_path, document)


def events(path):
    with ZipFile(path) as archive:
        return [json.loads(line) for line in archive.read("events.jsonl").splitlines()]


def array_value(path, reference):
    value = reference["$array"]
    with ZipFile(path) as archive:
        data = archive.read(value["path"])
    assert len(data) == value["size_bytes"]
    assert hashlib.sha256(data).hexdigest() == value["sha256"]
    result = np.load(io.BytesIO(data), allow_pickle=False)
    assert result.dtype.str == value["dtype"]
    assert list(result.shape) == value["shape"]
    assert value["media_type"] == "application/x-npy"
    return result


def test_trace_stream_flushes_and_media_round_trip_is_lossless(tmp_path):
    path = tmp_path / "trace.zip"
    image = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)[:, ::-1]
    original = image.copy()
    state = np.array([np.nan, np.inf, -np.inf, 1.0 / 3], dtype=np.float64)
    with Trace(path) as trace:
        trace.emit(
            "observation", {"image": image, "state": state}, episode_id="calvin/0001"
        )
        live = [json.loads(line) for line in trace.events_path.read_text().splitlines()]
        assert live[0]["sequence_number"] == 0
        assert live[0]["schema_version"] == SCHEMA
        assert live[0]["ids"] == {"episode_id": "calvin/0001"}
        trace.emit("repeated", {"same_pixels": image})
        image.fill(0)
    records = events(path)
    assert [row["sequence_number"] for row in records] == [0, 1]
    assert np.array_equal(array_value(path, records[0]["payload"]["image"]), original)
    assert np.array_equal(
        array_value(path, records[0]["payload"]["state"]), state, equal_nan=True
    )
    assert records[1]["payload"]["same_pixels"] == records[0]["payload"]["image"]
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        assert len([name for name in archive.namelist() if name.endswith(".npy")]) == 2
        assert archive.read("events.jsonl") == trace.events_path.read_bytes()
    with pytest.raises(FileExistsError):
        Trace(path)


def test_trace_rejects_pickle_and_preserves_completed_events_on_error(tmp_path):
    path = tmp_path / "trace.zip"
    with pytest.raises(ValueError, match="Python objects"), Trace(path) as trace:
        trace.emit("completed", {"value": 1})
        trace.emit("unsafe", {"array": np.array([object()], dtype=object)})
    records = events(path)
    assert [row["kind"] for row in records] == ["completed", "trace.failed"]
    assert records[-1]["payload"] == {"error_type": "ValueError"}


class Simulator:
    def __init__(self, failure=None, close_failure=False):
        self.failure = failure
        self.close_failure = close_failure
        self.closed = False
        self.action = None
        self.frame = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)

    def observation(self):
        return {
            "rgb_obs": {"rgb_static": self.frame, "rgb_gripper": self.frame[:4, :4]},
            "robot_obs": np.arange(15, dtype=np.float64),
        }

    def reset(self, **kwargs):
        if self.failure == "reset":
            raise LookupError("fixture reset failed")
        return self.observation()

    def get_obs(self):
        return self.observation()

    def get_info(self):
        return {"robot": {"tcp_pos": np.array([0.1, 0.2, 0.3])}}

    def step(self, action):
        self.action = action.copy()
        if self.failure == "step":
            raise LookupError("fixture simulator failed")
        return self.observation(), 0, False, self.get_info()

    def close(self):
        self.closed = True
        if self.close_failure:
            raise OSError("fixture cleanup failed")


class Channel:
    def __init__(self, failure=None):
        self.failure = failure
        self.answer = np.array([0.123456789123, 0, 0, 0, 0, 0, 0], dtype=np.float64)

    def reset(self, session):
        if self.failure == "policy_reset":
            raise LookupError("fixture model reset failed")

    def invoke(self, inputs, *, turn):
        if self.failure == "policy":
            raise LookupError("fixture inference failed")
        return {"action": self.answer}


class Oracle:
    def __init__(self, failure=None):
        self.failure = failure

    def get_task_info_for_set(self, start, current, tasks):
        if self.failure == "oracle":
            raise LookupError("fixture oracle failed")
        return tasks


def fixture_loop(env, policy, oracle, initial, chain, annotations, *unused):
    """Exercise operations only; the production path uses pinned official loops."""
    env.reset(robot_obs=np.arange(15), scene_obs=np.arange(24))
    observation = env.get_obs()
    policy.reset()
    start = env.get_info()
    action = policy.step(observation, annotations[chain[0]][0])
    _, _, _, current = env.step(action[0])
    return int(bool(oracle.get_task_info_for_set(start, current, {chain[0]})))


def evaluate(env, channel, oracle, trace):
    return native.evaluate_shard(
        env,
        channel,
        oracle,
        {"task": ["first instruction"]},
        [({"initial": "fixture"}, ["task"] * 5)],
        {"first": 0, "last": 1, "max_steps": 1},
        fixture_loop,
        SimpleNamespace(report_progress=lambda *args, **kwargs: None),
        "fixture-shard",
        trace=trace,
    )


def test_trace_keeps_raw_response_applied_action_environment_and_oracle(tmp_path):
    path = tmp_path / "trace.zip"
    env, channel = Simulator(), Channel()
    channel.provenance = {"response_id": "fixture-response", "provider_text": "fixture-text"}
    with Trace(path) as trace:
        rows = evaluate(env, channel, Oracle(), trace)
    assert rows[0]["completed"] == 1
    assert env.closed
    records = events(path)
    by_kind = {row["kind"]: row for row in records}
    raw = by_kind["calvin.policy.output"]
    provenance = by_kind["calvin.policy.provenance"]
    parsed = by_kind["calvin.policy.action"]
    applied = by_kind["simulator.step.started"]
    assert raw["ids"]["turn_id"] == applied["ids"]["turn_id"] == 0
    assert raw["ids"]["episode_id"] == "calvin/0000"
    assert provenance["ids"] == raw["ids"]
    assert provenance["payload"] == channel.provenance
    assert np.array_equal(array_value(path, raw["payload"]["action"]), channel.answer)
    assert array_value(path, raw["payload"]["action"]).dtype == np.float64
    assert array_value(path, parsed["payload"]["action"]).dtype == np.float32
    assert np.array_equal(array_value(path, applied["payload"]["action"]), env.action)
    assert env.action[-1] == -1
    assert applied["payload"]["action_transform"] == "calvin.gripper-sign/v1"
    observation = by_kind["simulator.get_obs.completed"]["payload"]["result"]
    assert np.array_equal(
        array_value(path, observation["rgb_obs"]["rgb_static"]), env.frame
    )
    assert array_value(path, observation["robot_obs"]).dtype == np.float64
    assert by_kind["calvin.oracle.input"]["payload"]["tasks"] == ["task"]
    assert by_kind["calvin.oracle.result"]["payload"]["matched_tasks"] == ["task"]
    assert "simulator.reset.started" in by_kind
    assert "simulator.step.completed" in by_kind
    assert "calvin.policy.reset" in by_kind
    assert "calvin.chain.completed" in by_kind
    assert records[-1]["kind"] == "simulator.close.completed"


@pytest.mark.parametrize(
    ("failure", "event"),
    [
        ("reset", "simulator.reset.failed"),
        ("policy_reset", "calvin.policy.reset.failed"),
        ("policy", "calvin.policy.failed"),
        ("step", "simulator.step.failed"),
        ("oracle", "calvin.oracle.failed"),
    ],
)
def test_failed_operations_preserve_readable_trace_and_close_simulator(
    tmp_path, failure, event
):
    path = tmp_path / "trace.zip"
    env = Simulator(failure=failure)
    with pytest.raises(LookupError), Trace(path) as trace:
        evaluate(env, Channel(failure=failure), Oracle(failure=failure), trace)
    assert env.closed
    kinds = [row["kind"] for row in events(path)]
    assert event in kinds
    assert "calvin.chain.completed" not in kinds
    assert kinds[-3:] == [
        "simulator.close.started",
        "simulator.close.completed",
        "trace.failed",
    ]
    with ZipFile(path) as archive:
        assert archive.testzip() is None


def test_cleanup_error_preserves_original_model_error(tmp_path):
    path = tmp_path / "trace.zip"
    env = Simulator(close_failure=True)
    with pytest.raises(LookupError, match="inference failed"), Trace(path) as trace:
        evaluate(env, Channel(failure="policy"), Oracle(), trace)
    assert env.closed
    assert "simulator.close.failed" in [row["kind"] for row in events(path)]


def test_cleanup_failure_is_reported_when_no_operation_failed(tmp_path):
    path = tmp_path / "trace.zip"
    with pytest.raises(OSError, match="cleanup failed"), Trace(path) as trace:
        evaluate(Simulator(close_failure=True), Channel(), Oracle(), trace)
    assert events(path)[-1]["kind"] == "trace.failed"


def test_invalid_policy_output_is_preserved_and_not_scored(tmp_path):
    path = tmp_path / "trace.zip"
    channel = Channel()
    channel.answer[0] = np.nan
    env = Simulator()
    with (
        pytest.raises(ValueError, match="finite seven-dimensional"),
        Trace(path) as trace,
    ):
        evaluate(env, channel, Oracle(), trace)
    assert env.closed
    records = events(path)
    raw = next(row for row in records if row["kind"] == "calvin.policy.output")
    assert np.isnan(array_value(path, raw["payload"]["action"])[0])
    kinds = [row["kind"] for row in records]
    assert "simulator.step.started" not in kinds
    assert "calvin.chain.completed" not in kinds


def test_evidence_failure_still_closes_environment_and_propagates():
    class FailedTrace:
        def emit(self, *args, **kwargs):
            raise OSError("fixture evidence storage failed")

    env = Simulator()
    with pytest.raises(OSError, match="evidence storage failed"):
        evaluate(env, Channel(), Oracle(), FailedTrace())
    assert env.closed


def test_production_entry_requires_and_finalizes_trace_on_worker_failure(
    tmp_path, monkeypatch
):
    path = tmp_path / "trace.zip"

    def fail(payload, context, trace):
        trace.emit(
            "fixture.observation", {"image": np.zeros((2, 2, 3), dtype=np.uint8)}
        )
        raise LookupError("fixture worker failed before environment creation")

    monkeypatch.setattr(native, "_run", fail)
    with pytest.raises(KeyError, match="trace"):
        native.run({}, None)
    with pytest.raises(LookupError, match="worker failed"):
        native.run({"trace": str(path), "case_id": "fixture", "definition": {}}, None)
    assert [row["kind"] for row in events(path)] == [
        "calvin.shard.started",
        "fixture.observation",
        "trace.failed",
    ]
