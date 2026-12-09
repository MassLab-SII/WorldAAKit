"""Cache identity must preserve user data even when its names resemble telemetry."""

from copy import deepcopy
from dataclasses import replace

from worldaakit.contracts import Artifact, ArtifactBundle, Case, EvaluationResult
from worldaakit._engine.cache import semantic_outputs
from worldaakit.io import digest_file


NAMES = ("source", "provenance", "timings", "usage", "sha256", "size_bytes")


def test_named_ports_and_arbitrary_inline_json_keep_every_field():
    data = {name: {"source": index} for index, name in enumerate(NAMES)}
    # This is ordinary JSON content, not a nested Artifact or ArtifactBundle.
    data["nested"] = {
        "type_id": "core.video", "uri": "/unavailable", "source": "payload",
        "case_id": "json", "outputs": {}, "status": "completed", "provenance": "payload",
    }
    outputs = {name: Artifact.value("core.json", data).to_dict() for name in NAMES}
    before = deepcopy(outputs)
    result = semantic_outputs(outputs)
    assert set(result) == set(NAMES)
    assert all(row["data"] == data for row in result.values())
    assert outputs == before


def test_file_identity_ignores_location_and_artifact_origin_but_keeps_metadata(tmp_path):
    first, second = tmp_path / "one.bin", tmp_path / "two.bin"
    first.write_bytes(b"same content")
    second.write_bytes(first.read_bytes())
    original = replace(Artifact.file("core.binary", first), source={"machine": "one"},
                       metadata={"source": "sensor", "timings": {"fps": 16}})
    relocated = replace(original, uri=str(second), source={"machine": "two"},
                        sha256=digest_file(second), size_bytes=second.stat().st_size)
    assert semantic_outputs(original.to_dict()) == semantic_outputs(relocated.to_dict())
    changed = replace(relocated, metadata={"source": "other sensor"})
    assert semantic_outputs(original.to_dict()) != semantic_outputs(changed.to_dict())


def test_bundle_telemetry_is_ignored_without_dropping_named_outputs():
    original = ArtifactBundle("case", outputs={name: Artifact.value("core.text", name) for name in NAMES},
                              timings={"total": 1}, usage={"tokens": 2}, provenance={"run": "one"})
    repeated = replace(original, timings={"total": 20}, usage={"tokens": 50}, provenance={"run": "two"})
    assert semantic_outputs(original.to_dict()) == semantic_outputs(repeated.to_dict())
    changed = replace(original, outputs={**original.outputs, "source": Artifact.value("core.text", "changed")})
    assert semantic_outputs(original.to_dict()) != semantic_outputs(changed.to_dict())


def test_cases_preserve_metadata_and_controls_while_normalizing_artifact_inputs(tmp_path):
    path = tmp_path / "image.bin"
    path.write_bytes(b"pixels")
    metadata = {"source": "dataset", "timings": {"type_id": "core.text", "data": "ordinary JSON"}}
    case = Case("case", inputs={"source": Artifact.file("core.binary", path)},
                targets={"provenance": Artifact.value("core.text", "answer")},
                parameters={"usage": 4}, metadata=metadata)
    row = semantic_outputs(Artifact.value("core.cases", [case.to_dict()]).to_dict())["data"][0]
    assert row["inputs"]["source"]["uri"] == digest_file(path)
    assert row["targets"]["provenance"]["data"] == "answer"
    assert row["metadata"] == metadata
    assert row["parameters"] == {"usage": 4}


def test_metrics_preserve_metric_names_and_result_metadata(tmp_path):
    path = tmp_path / "details.json"
    path.write_text('{"score": 1}')
    evaluation = EvaluationResult(metrics={name: 1 for name in NAMES},
        artifacts={"source": Artifact.file("core.json", path)}, metadata={"usage": "measurement"})
    result = semantic_outputs(Artifact.value("core.metrics", evaluation.to_dict()).to_dict())["data"]
    assert result["metrics"] == {name: 1 for name in NAMES}
    assert result["metadata"] == {"usage": "measurement"}
    assert result["artifacts"]["source"]["uri"] == digest_file(path)


def test_episode_trace_normalizes_only_record_fields(tmp_path):
    path = tmp_path / "frame.bin"
    path.write_bytes(b"frame")
    turn = {"turn": 0, "inputs": {"source": Artifact.file("core.binary", path).to_dict()},
            "outputs": {"source": Artifact.value("core.json", {"usage": 1}).to_dict()},
            "source": "turn data"}
    normalized = semantic_outputs(Artifact.value("core.episode_trace", [turn]).to_dict())["data"][0]
    assert normalized["inputs"]["source"]["uri"] == digest_file(path)
    assert "size_bytes" not in normalized["inputs"]["source"]
    assert normalized["outputs"]["source"]["data"] == {"usage": 1}
    assert normalized["source"] == "turn data"
    assert normalized["turn"] == 0


def test_raw_json_telemetry_names_are_never_removed():
    value = {name: {"source": index} for index, name in enumerate(NAMES)}
    assert semantic_outputs(value) == value
