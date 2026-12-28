"""Plug-in contract, route and transport regressions; no weights or external service."""

from pathlib import Path

import pytest

from worldaakit import Artifact, BenchmarkAdapter, ModelAdapter, Protocol, Request
from worldaakit._engine.planner import bind
from worldaakit.protocols import CHAT, GENERATION_CAMERA_TO_VIDEO, ROBOT_ROBODOJO_JOINT
from worldaakit.registry import Registry, RegistryConflictError
from worldaakit.runner import EvaluationRunner


def test_new_plugins_match_without_core_changes_and_explicit_route_is_recorded(tmp_path):
    a = Protocol("extension.alpha", {"prompt": "core.text"}, {"answer": "core.text"})
    b = Protocol("extension.beta", a.inputs, a.outputs)

    class Both(ModelAdapter):
        id = "external-model"
        protocols = (a, b)

        def predict(self, request):
            return {"answer": self.bound_protocol}

    class Either(BenchmarkAdapter):
        id = "external-bench"
        protocols = (a, b)

        def cases(self, context):
            yield self.case("one", inputs={"prompt": "hello"})

        def evaluate(self, cases, predictions, context):
            assert predictions[0].outputs["answer"].data == context.protocol == self.bound_protocol
            return {"score": 0.0}

    registry = Registry()
    registry.register_model(Both, source="separate-model-package")
    registry.register_benchmark(Either, source="separate-bench-package")
    with pytest.raises(ValueError, match="--protocol"):
        bind(Both.spec(), Either.spec())
    for p in (a, b):
        runner = EvaluationRunner(
            model=Both.id, benchmark=Either.id, registry=registry, output_dir=tmp_path, protocol=p.name
        )
        result = runner.run()
        assert result["success"] and result["metrics"] == {"score": 0.0}
        assert result["stages"]["predict"]["status"] == "completed"
        assert result["protocol"] == p.name
    assert registry.matrix()[Either.id] == {Both.id: [a.name, b.name]}


def test_conflicting_contracts_and_unknown_flags_fail_early():
    one = Protocol("external.shared", {"x": "core.text"}, {"y": "core.text"})

    class Model(ModelAdapter):
        id = "first"
        protocol = one

    class Other(BenchmarkAdapter):
        id = "second"
        protocol = Protocol(one.name, one.inputs, {"video": "core.video"})

    registry = Registry()
    registry.register_model(Model, source="model")
    with pytest.raises(RegistryConflictError, match=one.name):
        registry.register_benchmark(Other, source="bench")
    with pytest.raises(ValueError, match="unknown flags"):
        CHAT.flags("unsupported")


@pytest.mark.parametrize("legacy_first", [True, False])
def test_string_declarations_must_satisfy_shared_contract_in_either_order(legacy_first):
    contract = Protocol("extension.typed", {"x": "core.text"}, {"y": "core.text"})

    class Legacy(ModelAdapter):
        id = "legacy"
        protocol = contract.name
        inputs = contract.inputs
        outputs = {"y": "core.text?"}

    class Consumer(BenchmarkAdapter):
        id = "consumer"
        protocol = contract

    registry = Registry()
    register = [(registry.register_model, Legacy), (registry.register_benchmark, Consumer)]
    first, second = register if legacy_first else reversed(register)
    first[0](first[1], source="plugin")
    with pytest.raises(RegistryConflictError, match="extension.typed: y"):
        second[0](second[1], source="plugin")


def test_service_uses_explicit_protocol_for_multi_route_model(tmp_path):
    from worldaakit.api.server import ModelService

    service = ModelService("pi05", {"checkpoint": "/user/weights"}, protocol="robot.robotwin.joint",
                           output_dir=tmp_path)
    assert service.info()["bound_protocol"] == "robot.robotwin.joint"
    assert service.info()["identity"]["id"] == "pi05"
    assert service.model.bound_protocol == service.context.protocol
    with pytest.raises(ValueError, match="--protocol"):
        ModelService("pi05", output_dir=tmp_path)
    with pytest.raises(ValueError, match="offers"):
        ModelService("pi05", output_dir=tmp_path, protocol="chat")


def test_only_registered_ids_and_declared_endpoints_are_accepted(tmp_path):
    registry = Registry.discover(strict=True)
    for name in ("pi05-robotwin", "openwam-alpha-robotwin-clean2random"):
        with pytest.raises(KeyError, match="unknown model"):
            registry.model(name)
    for name in ("libero-unified", "libero-unified-rot6d-step", "robodojo-roboprobe"):
        with pytest.raises(KeyError, match="unknown benchmark"):
            registry.benchmark(name)
    for endpoint in ("default", "interleaved"):
        runner = EvaluationRunner(model="openai-chat", benchmark="cv-bench", endpoint=endpoint,
                                  model_options={"model": "fixture", "base_url": "http://localhost:8000/v1"},
                                  benchmark_options={"prompt_style": "benchmark-v2"},
                                  registry=registry, output_dir=tmp_path)
        assert runner.match.status == "not_applicable"
        assert "unknown endpoint" in " ".join(runner.match.reasons)


def test_libero_accepts_osc_joints_and_chat_models():
    registry = Registry.discover(strict=True)
    bench = registry.benchmark("libero")
    assert bind(registry.model("pi05").spec(), bench.spec()).protocol == "robot.libero.osc_pose"
    assert bind(registry.model("internw0-delta").spec(), bench.spec()).protocol == "robot.libero.osc_pose_joints"
    assert bind(registry.model("hf-chat").spec(), bench.spec()).protocol == "chat"
    assert bind(registry.model("openai-chat").spec(), bench.spec()).protocol == "chat"
    assert bench.implementation_for("chat").id == "libero"
    assert bench.implementation_for("robot.libero.osc_pose") is bench


def test_robodojo_accepts_different_controllers_and_blocks_unimplemented_tools():
    registry = Registry.discover(strict=True)
    bench = registry.benchmark("robodojo").spec()
    model = registry.model("pi05")
    assert bind(model.spec(), bench).protocol == "robot.robodojo.joint"
    assert bind(registry.model("openwam-alpha-robodojo").spec(), bench).protocol == "robot.robodojo.eef"
    assert bind(registry.model("openai-chat").spec(), bench).protocol == "chat"
    with pytest.raises(ValueError, match="tools"):
        bind(registry.model("hf-chat").spec(), bench)


@pytest.mark.parametrize(("benchmark", "key", "value"), [
    ("robodojo", "roboprobe_source", "/reference"),
    ("libero", "max_calls", 5),
])
def test_bound_policy_routes_still_reject_chat_options(benchmark, key, value, tmp_path):
    with pytest.raises(ValueError, match=key):
        EvaluationRunner(model="pi05", benchmark=benchmark, benchmark_options={key: value}, output_dir=tmp_path)


def test_robodojo_slot_order_and_nonempty_action_fields():
    from worldaakit.contracts import ArtifactBundle, Endpoint, normalize_artifacts

    contract = ROBOT_ROBODOJO_JOINT
    endpoint = Endpoint.from_value(contract, id="policy")
    step = {
        f"{s}_{k}": [i] * n
        for i, s in enumerate(("left", "right"))
        for k, n in (("arm_joint_state", 6), ("ee_joint_state", 1))
    }
    state = {**step, **{f"{s}_ee_pose": [0, 0, 0, 1, 0, 0, 0] for s in ("left", "right")}}
    inputs = {
        "state": [state, state],
        "instruction": ["pick", "place"],
        "env_idx": [3, 5],
        **{k: [Path("a.png"), Path("b.png")] for k in contract.inputs if k.startswith("cam_")},
    }
    request = Request(
        case_id="episode",
        endpoint="policy",
        inputs=normalize_artifacts(inputs, endpoint.inputs, owner="test"),
        outputs=("joint_actions",),
    )
    endpoint.validate_request(request)

    def result(chunks):
        return ArtifactBundle("episode", outputs={"joint_actions": Artifact.value("core.action", chunks)})

    endpoint.validate_bundle(request, result([[step], [step]]))
    with pytest.raises(ValueError, match="slot"):
        endpoint.validate_bundle(request, result([[step]]))
    with pytest.raises(ValueError, match="right_arm_joint_state"):
        endpoint.validate_bundle(
            request, result([[{k: v for k, v in step.items() if k != "right_arm_joint_state"}], [step]])
        )


def test_scoring_can_replay_pre_protocol_metadata_and_rejects_a_different_wire(tmp_path):
    from worldaakit.io import read_json, write_json

    pair = dict(model="mock", benchmark="mock")
    generate = EvaluationRunner(**pair, output_dir=tmp_path / "cpu", stop_after="predict")
    assert generate.run()["success"]
    path = generate.run_dir / "evidence" / "provenance.json"
    archive = read_json(path)
    archive.pop("display_name")
    archive.pop("protocol")
    archive["plan"]["metadata"]["binding"].pop("protocol")
    write_json(path, archive)

    def score(output):
        run = EvaluationRunner(**pair, output_dir=tmp_path / output, predictions_from=generate.run_dir)
        assert run.model is None
        return run.run()

    assert score("score")["metrics"] == {"exact_match": 1.0}
    archive["model"]["endpoints"]["default"]["protocol"] = "other.wire"
    write_json(path, archive)
    wrong = score("other")
    assert not wrong["success"]
    assert "protocol differs" in wrong["stages"]["predict"]["error"]


def test_second_camera_backend_can_consume_geometry_without_matrix_format(tmp_path):
    import json

    class JsonCamera(ModelAdapter):
        id = "json-camera"
        protocol = GENERATION_CAMERA_TO_VIDEO

        def predict(self, request):
            path = tmp_path / "native.json"
            path.write_text(json.dumps(request.inputs["camera"].data["intrinsics"]))
            return {"video": Path("test.mp4")}

    registry = Registry.discover(strict=True)
    registry.register_model(JsonCamera, source="external")
    binding = bind(JsonCamera.spec(), registry.benchmark("stevo-camera").spec())
    camera = {
        "extrinsics_c2w": [[[float(i == j) for j in range(4)] for i in range(4)]],
        "intrinsics": [[256, 256, 128, 128]],
    }
    request = Request(
        case_id="one",
        endpoint=binding.endpoint,
        outputs=("video",),
        inputs={
            "image": Artifact.file("core.image", "frame.png"),
            "camera": Artifact.value("control.camera_trajectory", camera),
        },
    )
    JsonCamera().invoke(request)
    assert json.loads((tmp_path / "native.json").read_text()) == camera["intrinsics"]

