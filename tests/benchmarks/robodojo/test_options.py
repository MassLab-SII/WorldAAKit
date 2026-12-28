"""RoboDojo policy, chat and simulator failure options."""
import pytest

from worldaakit.benchmarks.robodojo import RoboDojo, RoboDojoRoboProbe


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
