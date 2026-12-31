import json
import os
import subprocess
import sys

import pytest

from repo_paths import EXAMPLES, SRC
from worldaakit import Artifact, ArtifactBundle
from worldaakit._engine.planner import Planner
from worldaakit.benchmarks._backends.pio.geometry import declared_bbox_answer
from worldaakit.benchmarks._shared.answer_scoring import final_answer
from worldaakit.benchmarks.physbench import PhysBench
from worldaakit.benchmarks.pio import Pio
from worldaakit.runtime import gpu_ids
from worldaakit.suite import SuiteRunner, load_suite

IDS = (
    "video-mme-v2",
    "physbench",
    "cv-bench",
    "embspatial-bench",
    "pio",
    "clevrer",
    "mmsi-bench",
    "vsi-bench",
    "vlabench-static",
)


@pytest.mark.parametrize("id", IDS)
def test_common_options_and_mode_conflicts(registry, id):
    cls = registry.benchmark(id)
    cls({"sample_ratio": 0.1, "sample_seed": 17})
    schema = cls.option_schema()
    for key in ("sample_ratio", "sample_seed", "selection"):
        assert schema[key].scope == "cases"
    with pytest.raises(ValueError):
        cls.test_options({"sample_ratio": 0.1})
    with pytest.raises(ValueError):
        cls({"selection": "unknown"})


def test_edge_examples_use_full_splits_and_eight_single_gpu_replicas(registry):
    for name in IDS:
        path = EXAMPLES / name / "cosmos3-edge.yaml"
        config = load_suite(path, registry=registry)
        cell, = SuiteRunner(config, registry)._cells()
        assert cell.model.id == "cosmos3-edge" and cell.protocol == "chat"
        spec = cell.model.execution["predict"]
        assert spec.shard and spec.gpus_per_replica == 1
        assert gpu_ids(spec.gpus) == tuple(map(str, range(8)))
        assert cell.benchmark.id == name
        assert cell.benchmark.option("selection") == "full"
        assert cell.benchmark.option("sample_ratio") == 1.0
        assert not cell.benchmark.option("test_subset")
        assert "limit" not in cell.benchmark.options
        if name == "cv-bench":
            assert cell.benchmark.option("prompt_style") == "benchmark-v2"
        if name == "vlabench-static":
            assert cell.model.option("image_transport") == "original-png"
            assert cell.model.option("max_image_edge") is None
        test = load_suite(path, registry=registry, test_mode=True)
        assert test.runs[0].benchmark.options["test_subset"]


def test_pairings_and_physbench(registry):
    assert "physbench-curated" not in registry.benchmark_ids()
    for model in (
        "cosmos3-edge",
        "cosmos3-nano",
        "cosmos3-super",
        "hy-embodied-vlm-1.0-a3b",
        "hf-chat",
    ):
        for bench in IDS:
            p = Planner().plan(registry.model(model).spec(), registry.benchmark(bench).spec())
            assert p.status != "not_applicable" and p.binding.protocol == "chat"
    api_plan = Planner().plan(registry.model("openai-chat").spec(), registry.benchmark("physbench").spec())
    assert api_plan.status == "not_applicable"


def test_order():
    q = {
        "question": "Before <video>, compare <image>.",
        "media": [{"type": "video", "index": 0}, {"type": "image", "index": 0}],
        "options": None,
        "metadata": {},
    }
    c = PhysBench().content(q, "short_answer")
    assert [p["type"] for p in c] == ["text", "video", "text", "image", "text", "text"]
    assert c[1]["frame_labels"] is True


PROTOCOL_OPTIONS = {
    "cv-bench": "choice_score_protocol",
    "embspatial-bench": "choice_score_protocol",
    "mmsi-bench": "mmsi_score_protocol",
    "vsi-bench": "vsi_score_protocol",
    "pio": "bbox_output_space",
    "vlabench-static": "scoring_protocol",
}


def test_scoring_options_belong_to_the_task(registry):
    protocols = set(PROTOCOL_OPTIONS.values())
    for name in IDS:
        expected = {PROTOCOL_OPTIONS[name]} if name in PROTOCOL_OPTIONS else set()
        assert registry.benchmark(name).option_schema().keys() & protocols == expected
    with pytest.raises(ValueError, match="unknown option"):
        registry.benchmark("cv-bench")({"mmsi_score_protocol": "author_regex_v2"})


@pytest.mark.parametrize(
    ("benchmark", "text"),
    [
        ("cv-bench", "Which?\nA. first\nB. second\nAnswer with the option letter directly."),
        (
            "vsi-bench",
            "These are frames of a video.\nWhich?\nA. first\nB. second\n"
            "Answer with the option's letter from the given choices directly.",
        ),
        (
            "mmsi-bench",
            "Which?\nAnswer with the option's letter from the given choices directly. "
            "Enclose the option's letter within ``.",
        ),
    ],
)
def test_benchmark_prompt_preserves_released_wording(benchmark, text, registry):
    task = registry.benchmark(benchmark)({"prompt_style": "benchmark-v2"})
    question = {
        "question": "Which?",
        "media": [{"type": "video", "index": 0}],
        "options": ["first", "second"],
    }
    assert task.content(question, "short_answer") == [
        {"type": "video", "index": 0, "frame_labels": False},
        {"type": "text", "text": text},
    ]


def test_manifest_files_use_selected_split_and_private_scoring_sources(tmp_path, registry):
    (tmp_path / "configs").mkdir()
    config = tmp_path / "configs/benchmark.json"
    config.write_text(
        json.dumps(
            {
                "default_split": "test",
                "output_protocol": "short_answer",
                "splits": {
                    k: {"questions": k + ".q", "answers": k + ".a"} for k in ("test", "other")
                },
            }
        )
    )
    for name, source in (
        ("cv-bench", None),
        ("physbench", "data/source/answers.json"),
        ("video-mme-v2", "data/source/test.parquet"),
    ):
        task = registry.benchmark(name)({"data": str(tmp_path), "split": "other"})
        expected = {
            "config": config,
            "questions": tmp_path / "other.q",
            "answers": tmp_path / "other.a",
        }
        if source:
            expected["source"] = tmp_path / source
        assert task.case_files() == expected


def test_bbox_and_reasoning():
    assert declared_bbox_answer(
        '[{"bbox_2d":[100,200,700,800]}]', "per_axis_1000", 640, 480
    ) == [0.1, 0.2, 0.7, 0.8]
    with pytest.raises(ValueError):
        declared_bbox_answer("[1,2,3,4]", "normalized", 640, 480)
    assert final_answer("<think>Maybe A") == ""
    assert final_answer("<think>A</think>B") == "B"
    assert final_answer("<think>A</think><think>B") == ""
    assert final_answer("<think>A</think><think>B</think> C") == "C"
    assert final_answer("A</think>B") == "B"


def test_cv_scoring_membership():
    pytest.importorskip("pandas")
    from worldaakit.benchmarks.cv_bench import CvBench

    qs = [
        {
            "id": str(i),
            "metadata": {"type": "2D" if i < 2 else "3D", "task": "count", "source": s},
        }
        for i, s in enumerate(["ADE20K", "COCO", "Omni3D"])
    ]
    ans = {q["id"]: {"answer": "A"} for q in qs}
    pred = [{"id": q["id"], "prediction": "A"} for q in qs]
    assert (
        CvBench.score(
            qs, ans, pred, {"choice_score_protocol": "explicit_final_choice_v2"}
        )["official_combined_accuracy"]
        == 100
    )
    with pytest.raises(ValueError):
        CvBench.score(qs, ans, pred + [pred[0]], {})
    with pytest.raises(ValueError):
        CvBench.score(qs, ans, pred[:1], {})
    unfinished = [{"id": q["id"], "prediction": "<think>B</think><think>\nA"} for q in qs]
    assert CvBench.score(qs, ans, unfinished, {})["official_combined_accuracy"] == 0


@pytest.mark.parametrize(("name", "key"), PROTOCOL_OPTIONS.items())
def test_score_protocol_checked_before_inference(name, key, registry):
    cls = registry.benchmark(name)
    with pytest.raises(ValueError, match=key):
        cls({key: "pixel" if name == "pio" else "typo"})
    option = cls.option_schema()[key]
    # PIO also changes the generated instruction.
    assert option.scope == ("cases" if name == "pio" else "evaluate")
    assert option.choices
    for choice in option.choices:
        assert cls({key: choice}).option(key) == choice


def test_mmsi_extraction_requires_a_protocol_and_preserves_historical_scoring():
    from worldaakit.benchmarks._backends.mmsi_bench.mmsi_utils import extract

    with pytest.raises(TypeError):
        extract("A. {B}")
    assert extract("A. {B}", "author_regex_v2") == "B"
    assert extract("A. {B}", "legacy_author_regex_v1") == "A"


def test_vsi_multiple_choice_also_rejects_invalid_protocol():
    from worldaakit.benchmarks._backends.vsi_bench.vsi_scoring import raw_score

    with pytest.raises(ValueError, match="protocol"):
        raw_score("route_planning", "A", "A", "typo")
    for protocol, expected in (("nvidia_source_10pt_le", 1 / 10),
                               ("official_code_11pt_le", 1 / 11),
                               ("paper_formula_10pt_lt", 0)):
        assert raw_score("object_counting", "5", 10, protocol) == expected
        assert raw_score("route_planning", "A", "A", protocol) == 1


@pytest.mark.parametrize(
    ("space", "raw"),
    [
        ("per_axis_1000", '[{"bbox_2d": [100, 200, 700, 800]}]'),
        ("normalized", "[0.1, 0.2, 0.7, 0.8]"),
        ("pixels", "[10, 10, 70, 40]"),
    ],
)
def test_pio_bbox_output_spaces(space, raw):
    task = Pio({"bbox_output_space": space})
    question = {"metadata": {"width": 100, "height": 50}}
    assert task.prediction_value(raw, question) == [0.1, 0.2, 0.7, 0.8]
    assert task.prediction_value("not a box", question) is None


def test_pio_invalid_zero():
    pytest.importorskip("numpy")

    q = [{"id": "a", "metadata": {"s1_or_s2": "s1", "subclasses": "x"}}]
    out = Pio.score(
        q,
        {
            "a": {
                "answer": {
                    "polygon": [[0, 0, 10, 0, 10, 10, 0, 10]],
                    "width": 10,
                    "height": 10,
                }
            }
        },
        [{"id": "a", "prediction": None}],
        {},
    )
    assert out["mean_iou_normalized"] == 0 and out["invalid_predictions"] == 1


@pytest.mark.slow
def test_static_parser_score():
    pytest.importorskip("networkx")
    pytest.importorskip("matplotlib")
    from worldaakit.benchmarks._backends.vlabench_static.adapter import parse
    from worldaakit.benchmarks._backends.vlabench_static.correction import corrected_score
    from worldaakit.benchmarks._backends.vlabench_static.official import get_final_score

    seq = [
        {"name": "pick", "params": {"target_entity_name": 7}},
        {"name": "place", "params": {"target_container_name": 1}},
    ]
    assert parse("```json\n" + json.dumps(seq) + "\n```") == seq
    out = corrected_score(get_final_score, seq, seq, "Sequential")
    assert out["total_score"] == sum(
        out[k] * v
        for k, v in {
            "skill_match_score": 0.4,
            "entity_match_score": 0.4,
            "skill_with_entity_match_score": 0.1,
            "exact_match_score": 0.1,
        }.items()
    )
    assert parse("not a plan") is None


def test_vlabench_data_cli(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "WORLDAAKIT_DATA"}
    env["PYTHONPATH"] = str(SRC)
    result = subprocess.run(
        [sys.executable, "-m", "worldaakit.benchmarks._backends.vlabench_static.data", "validate"],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "Expected 4500 static episodes, found 0" in result.stderr


def test_physbench_manifest_cases_and_scoring(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "data/source").mkdir(parents=True)
    (tmp_path / "data/media/images").mkdir(parents=True)
    (tmp_path / "data/media/videos").mkdir(parents=True)
    (tmp_path / "data/manifests").mkdir(parents=True)
    (tmp_path / "data/media/images/0.png").write_bytes(b"png")
    (tmp_path / "data/media/videos/1.mp4").write_bytes(b"mp4")
    questions = [
        {
            "id": "10",
            "question": "Watch <video> then inspect <image>.\nA. yes\nB. no",
            "options": None,
            "media": [
                {"type": "video", "path": "data/media/videos/1.mp4", "order": 0},
                {"type": "image", "path": "data/media/images/0.png", "order": 1},
            ],
            "metadata": {"task_type": "dynamics", "sub_type": "motion", "ability_type": "basic", "mode": "image&video", "split": "val"},
        },
        {
            "id": "11",
            "question": "Inspect <image>.\nA. left\nB. right",
            "options": None,
            "media": [{"type": "image", "path": "data/media/images/0.png", "order": 0}],
            "metadata": {"task_type": "property", "sub_type": "mass", "ability_type": "basic", "mode": "image-only", "split": "test"},
        },
    ]
    answers = [{"id": "10", "answer": "A"}, {"id": "11", "answer": "B"}]
    source_answers = [
        {"idx": 10, "answer": "A", "task_type": "dynamics", "sub_type": "motion", "ability_type": "basic", "mode": "image&video"},
        {"idx": 11, "answer": "B", "task_type": "property", "sub_type": "mass", "ability_type": "basic", "mode": "image-only"},
    ]
    (tmp_path / "data/manifests/full.questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in questions))
    (tmp_path / "data/manifests/full.answers.jsonl").write_text("".join(json.dumps(a) + "\n" for a in answers))
    (tmp_path / "data/source/answers.json").write_text(json.dumps(source_answers))
    (tmp_path / "configs/benchmark.json").write_text(
        json.dumps(
            {
                "benchmark": "physbench",
                "default_split": "full",
                "output_protocol": "short_answer",
                "splits": {
                    "full": {"questions": "data/manifests/full.questions.jsonl", "answers": "data/manifests/full.answers.jsonl", "count": 2},
                    "val": {"questions": "data/manifests/full.questions.jsonl", "answers": "data/manifests/full.answers.jsonl", "count": 1, "filter": {"split": "val"}},
                },
            }
        )
    )
    bench = PhysBench({"data": str(tmp_path)})
    cases = tuple(bench.cases(None))
    assert [c.id for c in cases] == ["10", "11"]
    assert all("answer" not in c.inputs for c in cases)
    first_content = cases[0].inputs["messages"].data[0]["content"]
    assert [part["type"] for part in first_content] == ["text", "video_url", "text", "image_url", "text", "text"]
    assert first_content[1].get("frame_labels") is True
    predictions = tuple(
        ArtifactBundle(c.id, outputs={"message": Artifact.value("core.json", {"role": "assistant", "content": reply})})
        for c, reply in zip(cases, ("A.", "I think B"))
    )
    result = bench.evaluate(cases, predictions, None)
    assert result.metrics["metrics.official_accuracy"] == 50.0
    assert result.metrics["metrics.strict_accuracy"] == 50.0
    with pytest.raises(ValueError, match="Prediction coverage mismatch"):
        bench.evaluate(cases, predictions[:1], None)
