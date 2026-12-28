"""VidMan/CALVIN contracts, official-loop wiring and CPU-only Kit integration."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
from vidman_calvin_fixture import (
    Benchmark,
    Channel,
    Environment,
    Oracle,
    Policy,
    exercise_loop,
    initial_state,
    reference_loop,
)

from worldaakit._engine.planner import Planner
from worldaakit.benchmarks._backends.vidman_calvin import (
    CALVIN,
    CHAIN_LENGTH,
    MANIFEST_SHA256,
    POPULATION,
    SCHEMA,
    SOURCE_SHA256,
    VIDMAN,
    sequence_manifest,
)
from worldaakit.benchmarks._backends.vidman_calvin.native import (
    configure_egl,
    evaluate_shard,
    load_official_loops,
)
from worldaakit.benchmarks._backends.vidman_calvin.results import (
    aggregate,
    parse_result,
)
from worldaakit.benchmarks.vidman_calvin import VidManCalvin
from worldaakit.io import write_json
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner


def result(counts=(2, 5, 0), max_steps=2, first=0):
    manifest = sequence_manifest()
    rows = []
    for index, count in enumerate(counts, first):
        tasks = manifest[index]["tasks"]
        subtasks = [
            {
                "task": tasks[i],
                "steps": 1 if i < count else max_steps,
                "success": i < count,
            }
            for i in range(min(count + 1, 5))
        ]
        rows.append(
            {
                "episode_id": f"calvin/{index:04d}",
                "sequence_index": index,
                "sequence": tasks,
                "initial_condition": manifest[index]["initial_condition"],
                "completed": count,
                "subtasks": subtasks,
                "steps": sum(s["steps"] for s in subtasks),
            }
        )
    return {
        "schema_version": SCHEMA,
        "vidman_revision": VIDMAN["revision"],
        "calvin_revision": CALVIN["revision"],
        "population": POPULATION,
        "chain_length": CHAIN_LENGTH,
        "replan_steps": 1,
        "first": first,
        "last": first + len(counts),
        "max_steps": max_steps,
        "sequence_manifest_sha256": MANIFEST_SHA256,
        "source_sha256": dict(SOURCE_SHA256),
        "policy": {"id": "fixture-policy", "version": "1"},
        "episode_records": rows,
    }


def parse(tmp_path, value):
    path = tmp_path / "result.json"
    write_json(path, value)
    definition = {key: value[key] for key in ("first", "last", "max_steps")}
    return parse_result(path, definition=definition)


def test_discovery_keeps_dependencies_out_of_controller_and_declares_pins():
    registry = Registry.discover(strict=True)
    assert registry.benchmark("vidman-calvin") is VidManCalvin
    benchmark = VidManCalvin()
    tasks = benchmark.task_definitions()
    assert len(tasks) == 100
    assert sum(task["episodes"] for task in tasks.values()) == 1000
    assert tasks["chains-0000-0010"] == {
        "first": 0,
        "last": 10,
        "episodes": 10,
        "max_steps": 360,
    }
    assert benchmark.runtime.sources[0]["revision"] == VIDMAN["revision"]
    assert (
        benchmark.runtime.sources[1]["submodules"]["calvin_env"]["revision"]
        == "1431a46bd36bde5903fb6345e68b5ccc30def666"
    )
    assert benchmark.in_controller is True
    assert "worldaakit-calvin" == benchmark.runtime.environment


def test_prefix_selection_does_not_regenerate_a_different_population():
    benchmark = VidManCalvin({"limit": 13, "shard_size": 10})
    cases = list(benchmark.cases(None))
    assert [(c.metadata["first"], c.metadata["last"]) for c in cases] == [
        (0, 10),
        (10, 13),
    ]
    assert cases[0].inputs["scenario"].data["sequences"][0] == sequence_manifest()[0]
    first = sequence_manifest()[0]
    assert [key for key, _ in first["initial_condition"]] == [
        "led",
        "lightbulb",
        "slider",
        "drawer",
        "red_block",
        "blue_block",
        "pink_block",
        "grasped",
    ]
    assert first["tasks"] == [
        "rotate_blue_block_right",
        "move_slider_right",
        "lift_red_block_slider",
        "place_in_slider",
        "turn_off_lightbulb",
    ]
    assert len(sequence_manifest()) == 1000


def test_matching_action_dimensions_do_not_make_a_libero_controller_compatible():
    spec = Policy.spec()
    assert Planner().plan(spec, VidManCalvin.spec()).status != "not_applicable"
    endpoint = spec.endpoint("policy")
    action = endpoint.outputs["action"]
    foreign = replace(
        action,
        constraints={**action.constraints, "controller": "libero.relative_cartesian"},
    )
    spec = replace(
        spec, endpoints={"policy": replace(endpoint, outputs={"action": foreign})}
    )
    decision = Planner().plan(spec, VidManCalvin.spec())
    assert decision.status == "not_applicable"
    assert "calvin.relative_cartesian" in " ".join(decision.reasons)


def test_limit_is_checked_against_the_population_before_test_clipping():
    for configure in (VidManCalvin, VidManCalvin.test_options):
        with pytest.raises(TypeError, match="limit"):
            configure({"limit": None})
        with pytest.raises(TypeError, match="limit"):
            configure({"limit": True})
        with pytest.raises(ValueError, match="limit"):
            configure({"limit": POPULATION + 1})
    assert VidManCalvin.test_options({"limit": str(POPULATION)}) == {"limit": 8}


@pytest.mark.parametrize(
    "options",
    [
        {"limit": 0},
        {"shard_size": 0},
        {"max_steps": 361},
        {"max_steps": 0},
        {"max_steps": 1.5},
        {"egl_device": -1},
        {"egl_device": True},
    ],
)
def test_invalid_protocol_options_fail_before_execution(options):
    with pytest.raises(ValueError):
        VidManCalvin(options)


def test_metrics_use_chain_denominator_and_successful_prefix(tmp_path):
    value = parse(tmp_path, result())
    metrics = aggregate(value["episode_records"])
    assert metrics == {
        "success_rate_1": 2 / 3,
        "success_rate_2": 2 / 3,
        "success_rate_3": 1 / 3,
        "success_rate_4": 1 / 3,
        "success_rate_5": 1 / 3,
        "average_length": 7 / 3,
    }
    assert sum(metrics[f"success_rate_{i}"] for i in range(1, 6)) == pytest.approx(
        metrics["average_length"]
    )
    assert aggregate(result((0, 0))["episode_records"])["average_length"] == 0
    with pytest.raises(ValueError, match="unique"):
        aggregate([value["episode_records"][0]] * 2)


@pytest.mark.parametrize(
    "change",
    [
        lambda v: v.update(population=3),
        lambda v: v.update(replan_steps=2),
        lambda v: v.update(sequence_manifest_sha256="a" * 64),
        lambda v: v["source_sha256"].update(scene="a" * 64),
        lambda v: v.update(policy={}),
        lambda v: v["episode_records"].pop(),
        lambda v: v["episode_records"][1].update(sequence_index=0),
        lambda v: v["episode_records"][0].update(completed=True),
        lambda v: v["episode_records"][0]["sequence"].reverse(),
        lambda v: v["episode_records"][0]["initial_condition"].reverse(),
        lambda v: v["episode_records"][0]["subtasks"][0].update(success=False),
        lambda v: v["episode_records"][0]["subtasks"][-1].update(steps=1),
        lambda v: v["episode_records"][0].update(steps=True),
    ],
)
def test_incomplete_foreign_or_inconsistent_results_are_rejected(tmp_path, change):
    value = result()
    change(value)
    with pytest.raises(ValueError):
        parse(tmp_path, value)


def test_loader_ignores_top_level_training_imports_and_rejects_executable_decorators(
    tmp_path,
):
    source = tmp_path / "upstream.py"
    source.write_text(
        "raise RuntimeError('model loader must stay inert')\n"
        "def evaluate_sequence(*args):\n    return rollout(*args)\n"
        "def rollout(*args):\n    return 4\n"
    )
    assert load_official_loops(source, initial_state)() == 4
    source.write_text(
        "@bad()\ndef evaluate_sequence():\n    pass\ndef rollout():\n    pass\n"
    )
    with pytest.raises(ValueError, match="executable definitions"):
        load_official_loops(source, initial_state)


@pytest.mark.parametrize("identity_field", ["version", "options", "content"])
def test_shards_from_different_models_are_never_aggregated(tmp_path, identity_field):
    benchmark = VidManCalvin({"limit": 2, "shard_size": 1, "max_steps": 2})
    cases = list(benchmark.cases(None))
    predictions = []
    for index, case in enumerate(cases):
        value = result((2,), first=index)
        value["policy"][identity_field] = (
            str(index) if identity_field == "version" else {"checkpoint": str(index)}
        )
        path = tmp_path / f"{index}.json"
        write_json(path, value)
        predictions.append(
            SimpleNamespace(
                case_id=case.id, outputs={"episodes": SimpleNamespace(uri=path)}
            )
        )
    with pytest.raises(ValueError, match="different models or versions"):
        benchmark.evaluate(cases, predictions, None)


def test_unequal_shards_are_pooled_by_chain_and_report_diagnostic_coverage(tmp_path):
    benchmark = VidManCalvin({"limit": 3, "shard_size": 2, "max_steps": 2})
    cases = list(benchmark.cases(None))
    predictions = []
    for index, counts in enumerate(((2, 5), (0,))):
        value = result(counts, first=cases[index].metadata["first"])
        path = tmp_path / f"{index}.json"
        write_json(path, value)
        predictions.append(
            SimpleNamespace(
                case_id=cases[index].id, outputs={"episodes": SimpleNamespace(uri=path)}
            )
        )
    evaluation = benchmark.evaluate(
        cases, predictions, SimpleNamespace(run_dir=tmp_path)
    )
    assert evaluation.metrics["average_length"] == 7 / 3
    assert evaluation.metrics["success_rate_5"] == 1 / 3
    assert evaluation.metadata["coverage"] == 3 / 1000
    assert evaluation.metadata["protocol_complete"] is False
    assert evaluation.metadata["official_comparable"] is False


def test_calvin_egl_mapping_override_and_official_fallback(monkeypatch):
    class ProbeFailure(Exception):
        pass

    calls = []

    def probe(cuda_device):
        calls.append(cuda_device)
        if cuda_device == 3:
            raise ProbeFailure()
        return 5

    monkeypatch.setitem(
        sys.modules,
        "calvin_env.utils.utils",
        SimpleNamespace(EglDeviceNotFoundError=ProbeFailure, get_egl_device_id=probe),
    )
    monkeypatch.setenv("EGL_VISIBLE_DEVICES", "old")
    assert configure_egl(1) == 5
    assert os.environ["EGL_VISIBLE_DEVICES"] == "5"
    assert configure_egl(2, 7) == 7
    assert os.environ["EGL_VISIBLE_DEVICES"] == "7"
    assert calls == [1]
    assert configure_egl(3) == 0
    assert os.environ["EGL_VISIBLE_DEVICES"] == "0"


def test_reset_gripper_replanning_and_step_audit(tmp_path):
    exercise_loop(tmp_path, reference_loop)


def test_model_failure_closes_simulator_and_never_becomes_a_zero(tmp_path):
    context = SimpleNamespace(
        recorder=None, report_progress=lambda *args, **kwargs: None
    )
    env = Environment()
    channel = Channel()
    channel.invoke = lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError("model failed")
    )
    manifest = sequence_manifest()[0]
    with pytest.raises(RuntimeError, match="model failed"):
        evaluate_shard(
            env,
            channel,
            Oracle(),
            {task: [task] for task in manifest["tasks"]},
            [(dict(manifest["initial_condition"]), manifest["tasks"])],
            {"first": 0, "last": 1, "max_steps": 2},
            reference_loop,
            context,
            "shard",
        )
    assert env.closed


def test_kit_native_channel_scoring_trace_and_cache(tmp_path):
    registry = Registry()
    registry.register_model(Policy, source="CPU fixture")
    registry.register_benchmark(Benchmark, source="CPU fixture")
    runner = EvaluationRunner(
        model=Policy.id,
        benchmark=Benchmark.id,
        registry=registry,
        output_dir=tmp_path,
        benchmark_options={"limit": 3, "shard_size": 2, "max_steps": 2},
    )
    result = runner.run()
    assert result["success"], result["stages"]
    assert result["metrics"]["average_length"] == 2
    data = json.loads((runner.run_dir / "result.json").read_text())
    assert data["metadata"]["protocol_complete"] is False
    assert data["metadata"]["official_comparable"] is False
    assert data["metadata"]["coverage"] == 0.003
    assert len(data["samples"]) == 3
    trace_artifacts = data["artifacts"]["traces"]
    assert len(trace_artifacts) == 2
    import zipfile
    from pathlib import Path

    events = []
    for artifact in trace_artifacts:
        with zipfile.ZipFile(artifact["uri"]) as archive:
            events.extend(
                json.loads(line) for line in archive.read("events.jsonl").splitlines()
            )
    assert sum(event["kind"] == "calvin.chain.completed" for event in events) == 3
    inputs = next(event for event in events if event["kind"] == "calvin.policy.input")
    assert set(inputs["payload"]) == {"image", "wrist_image", "robot_obs", "prompt"}
    assert "scenario" not in inputs["payload"]
    trace_bytes = {a["uri"]: Path(a["uri"]).read_bytes() for a in trace_artifacts}
    reused = runner.run()
    assert reused["metrics"] == result["metrics"]
    assert reused["stages"]["cases"]["status"] == "cached"
    assert reused["stages"]["predict"]["status"] == "cached"
    assert {
        a["uri"]: Path(a["uri"]).read_bytes() for a in trace_artifacts
    } == trace_bytes


def test_service_without_action_ports_is_rejected_before_inference():
    benchmark = VidManCalvin({"limit": 1})
    model = SimpleNamespace(endpoint=SimpleNamespace(kind="service"))
    with pytest.raises(ValueError, match="call endpoint with declared"):
        benchmark.rollout(None, model, None)


@pytest.mark.parametrize("max_steps, complete", [(360, True), (2, False)])
def test_complete_population_still_requires_official_horizon(
    tmp_path, max_steps, complete
):
    benchmark = VidManCalvin({"shard_size": 1000, "max_steps": max_steps})
    cases = tuple(benchmark.cases(None))
    value = result((0,) * 1000, max_steps=max_steps)
    path = tmp_path / "result.json"
    write_json(path, value)
    predictions = [
        SimpleNamespace(
            case_id=cases[0].id,
            outputs={"episodes": SimpleNamespace(uri=path)},
        )
    ]
    evaluated = benchmark.evaluate(
        cases, predictions, SimpleNamespace(run_dir=tmp_path)
    )
    assert evaluated.metadata["protocol_complete"] is complete
    assert evaluated.metadata["official_comparable"] is False
    assert (
        evaluated.metadata["expected_sequences"]
        == evaluated.metadata["observed_sequences"]
        == 1000
    )
    assert evaluated.metadata["missing_sequences"] == 0
    assert evaluated.metadata["coverage"] == 1
    assert evaluated.metrics["average_length"] == 0
