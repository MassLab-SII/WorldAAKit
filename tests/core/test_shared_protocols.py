from dataclasses import replace

import pytest

from worldaakit import BenchmarkAdapter, ModelAdapter
from worldaakit._engine.planner import bind
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO, TEXT_TO_IMAGE, TEXT_TO_VIDEO


class VideoBenchmark(BenchmarkAdapter):
    id = "protocol-video-benchmark"
    protocol = IMAGE_TEXT_TO_VIDEO
    targets = {"reference": "core.video"}


class VideoModel(ModelAdapter):
    id = "protocol-video-model"
    endpoints = {
        "t2v": TEXT_TO_VIDEO,
        "i2v": IMAGE_TEXT_TO_VIDEO.endpoint(parameters={
            "type": "object", "properties": {"seed": {"type": "integer"}}, "additionalProperties": False,
        }),
    }


class ImageModel(ModelAdapter):
    id = "protocol-image-model"
    protocol = TEXT_TO_IMAGE


def test_a_benchmark_protocol_supplies_its_ports():
    spec = VideoBenchmark.spec()
    assert spec.protocol == "generation.image_text_to_video"
    assert set(spec.inputs) == {"prompt", "image"} and set(spec.outputs) == {"video"}
    assert set(spec.targets) == {"reference"}


def test_model_endpoints_use_protocols_with_their_own_parameters():
    spec = VideoModel.spec()
    assert spec.endpoint("t2v").protocol == "generation.text_to_video"
    assert spec.endpoint("i2v").parameters["properties"] == {"seed": {"type": "integer"}}
    assert bind(spec, VideoBenchmark.spec()).endpoint == "i2v"
    assert ImageModel.spec().endpoint("default").protocol == "generation.text_to_image"


def test_droid_policies_bind_by_action_semantics_and_conflicts_fail_at_planning():
    from worldaakit.protocols import ROBOT_DROID_JOINT_POSITION as DROID_STEP

    class DroidBench(BenchmarkAdapter):
        id = "protocol-droid-bench"
        protocol = DROID_STEP

    class Policy(ModelAdapter):
        id = "protocol-droid-policy"
        endpoints = {"default": DROID_STEP}

    assert Policy.spec().endpoint("default").stateful
    assert DroidBench.spec().outputs["action"].schema["maxItems"] == 8
    bind(Policy.spec(), DroidBench.spec())
    from worldaakit.registry import Registry, RegistryConflictError

    action = DroidBench.spec().outputs["action"]
    invalid = (replace(action, schema={**action.schema, "minItems": 6, "maxItems": 9}),
               replace(action, constraints={**action.constraints, "reference": "delta"}),
               replace(action, required=False))
    for port in invalid:
        class BadPolicy(ModelAdapter):
            id = "invalid-droid-policy"
            endpoints = {"default": DROID_STEP.endpoint(outputs={"action": port})}

        with pytest.raises(RegistryConflictError, match="action"):
            Registry().register_model(BadPolicy, source="fixture")
