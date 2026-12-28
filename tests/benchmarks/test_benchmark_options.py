"""Check configuration at construction, before any GPU or external service starts."""
from pathlib import Path

import pytest

from worldaakit import Artifact, ArtifactBundle
from worldaakit.benchmarks.robodojo import RoboDojo, RoboDojoRoboProbe
from worldaakit.registry import Registry
from worldaakit.suite import SuiteRunner, load_suite


@pytest.fixture(scope="module")
def registry():
    return Registry.discover(strict=True)


@pytest.mark.parametrize(("name", "key"), [
    ("physics-iq-original", "allow_partial"),
    ("physics-iq-verified", "allow_partial"),
    ("vbench2", "test_mode"),
    ("vbench2", "test_diversity"),
])
def test_boolean_flags_require_actual_booleans(registry, name, key):
    cls = registry.benchmark(name)
    for value in ("false", "flase", 0, 1, None):
        with pytest.raises(TypeError, match=key):
            cls({key: value})
    for value in (True, False):
        assert cls({key: value}).option(key) is value


@pytest.mark.parametrize(("name", "example", "total"), [
    ("libero", "pi05_libero_unified", 40),
    ("robotwin2", "pi05_robotwin2", 50),
    ("robodojo", "pi05_robodojo", 54),
])
def test_harness_limits_apply_to_tasks_and_preserve_episodes(registry, name, example, total):
    path = Path(__file__).resolve().parents[2] / "examples" / name / f"{example}.yaml"
    config = load_suite(path, registry=registry, test_mode=True)
    cell, = SuiteRunner(config, registry)._cells()
    bench = cell.benchmark
    full = list(bench.task_definitions())
    assert len(full) == total
    cases = list(bench.cases(None))
    assert [case.id for case in cases] == full[:8]
    assert cases[0].metadata["episodes"] == bench.task_definitions()[full[0]]["episodes"]
    bench.validate_case_ids(full[:8])
    with pytest.raises(ValueError, match="limit"):
        bench.validate_case_ids(full)
    one = type(bench)({"tasks": [full[2], full[0]], "limit": 1})
    assert [case.id for case in one.cases(None)] == [full[2]]
    with pytest.raises(ValueError, match="unknown tasks"):
        type(bench)({"tasks": [full[2], "typo"], "limit": 1}).selected_tasks()


@pytest.mark.parametrize(("key", "value"), [
    ("roboprobe_source", "/reference"),
    ("roboprobe_manifest", "/manifest.json"),
    ("diagnostic_programs", "/programs"),
    ("execution_profile", "reference"),
])
def test_robodojo_only_accepts_roboprobe_options_on_chat_route(key, value):
    for protocol in ("robot.robodojo.joint", "robot.robodojo.eef"):
        with pytest.raises(ValueError, match=key):
            RoboDojo.implementation_for(protocol)({key: value})
    chat = RoboDojo.implementation_for("chat")({key: value})
    assert chat.option(key) == value


def test_roboprobe_execution_profiles():
    with pytest.raises(ValueError, match="execution_profile"):
        RoboDojoRoboProbe({"execution_profile": "bounded_joint_path_vl"})
    with pytest.raises(ValueError, match="diagnostic_programs"):
        RoboDojoRoboProbe({"execution_profile": "diagnostic_half_step"})
    for profile in ("reference", "bounded_joint_path_v1", "diagnostic_half_step"):
        assert RoboDojoRoboProbe({"execution_profile": profile, "diagnostic_programs": "/fixtures"}).option(
            "execution_profile"
        ) == profile


def test_robodojo_failure_scope_distinguishes_task_variants():
    with pytest.raises(ValueError, match="cover_blocks_random"):
        RoboDojo({"simulator_failure_tasks": ["stack_bowls", "cover_blocks_random"]})
    bench = RoboDojo({"simulator_failure_tasks": ["stack_bowls_random"],
                      "simulator_failure_classes": ["vulkan_device_lost"]})
    assert bench.accounted_classes("stack_bowls_random") == ["vulkan_device_lost"]
    assert bench.accounted_classes("stack_bowls") == []


@pytest.mark.parametrize("route", [RoboDojo, RoboDojoRoboProbe])
def test_robodojo_failure_scope_survives_rounds_with_fewer_tasks(route):
    options = {
        "episodes": 10,
        "simulator_failure_tasks": ["stack_bowls", "stack_bowls_random", "cover_blocks"],
        "simulator_failure_classes": ["vulkan_device_lost"],
    }
    early = route({**options, "start_episode": 20}).selected_tasks()
    assert early["stack_bowls"]["episodes"] == early["stack_bowls_random"]["episodes"] == 5
    later = route({**options, "start_episode": 25})
    tasks = later.selected_tasks()
    assert len(tasks) == 30
    assert "stack_bowls" not in tasks and "stack_bowls_random" not in tasks
    assert tasks["cover_blocks"]["episodes"] == 10
    assert later.accounted_classes("cover_blocks") == ["vulkan_device_lost"]
    with pytest.raises(ValueError, match="stack_bowlz"):
        route({**options, "start_episode": 25, "simulator_failure_tasks": ["stack_bowlz"]})


@pytest.mark.parametrize("prefix", ["", "wan-", "cosmos-", "matrix-"])
def test_manipulation_passes_configured_planner_to_solver(registry, prefix):
    cls = registry.benchmark(prefix + "world-in-world-manipulation")
    options = {"eval_sets": ["push_buttons"], "vllm_hosts": ["localhost:8000"]}
    bench = cls({**options, "planner_model": "custom-planner"})
    case = next(bench.cases(None))
    args = bench.solver_command(case, "exp", Path("/ws"), "localhost:7000")
    assert ("model_name=custom-planner" if prefix else "custom-planner") in args
    assert case.metadata["planner_model"] == "custom-planner"
    outputs = {name: Artifact("core.json", data={}) for name in bench.rollout_outputs}
    bench.validate_prediction(ArtifactBundle(case.id, outputs, provenance={"instruments": bench.instruments()}))
    with pytest.raises(ValueError, match="planner_model"):
        bench.validate_prediction(ArtifactBundle(case.id, outputs, provenance={"instruments": cls(options).instruments()}))
    with pytest.raises(ValueError, match="unknown option.*model_name"):
        cls({**options, "model_name": "custom-planner"})
    with pytest.raises(ValueError, match="planner_model"):
        cls({**options, "planner_model": " "})
