import json
import random

import pytest

from worldaakit import Artifact, ArtifactBundle
from worldaakit.registry import Registry
from worldaakit.benchmarks._shared.sampling import (
    select_rows,
    validate_options,
    id_hash,
)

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


@pytest.mark.parametrize("ratio", [0, -1, 1.1, float("nan"), float("inf"), True, "0.1"])
def test_invalid_ratio(ratio):
    with pytest.raises((ValueError, TypeError)):
        validate_options({"sample_ratio": ratio})


@pytest.mark.parametrize("seed", [-1, True, 1.5])
def test_invalid_seed(seed):
    with pytest.raises(ValueError):
        validate_options({"sample_seed": seed})


@pytest.mark.parametrize("id", IDS)
def test_common_options_and_mode_conflicts(id):
    cls = Registry.discover(strict=True).benchmark(id)
    cls({"sample_ratio": 0.1, "sample_seed": 17})
    for key in ("sample_ratio", "sample_seed", "selection"):
        assert cls.option_schema()[key].scope == "cases"
    with pytest.raises(ValueError):
        cls.test_options({"sample_ratio": 0.1})
    with pytest.raises(ValueError):
        cls({"selection": "unknown"})


def test_reproducibility_and_original_physbench_sample_algorithm():
    rows = [{"id": str(i), "answer": "private"} for i in range(100)]
    opts = {"sample_ratio": 0.17, "sample_seed": 2024}
    chosen, info = select_rows(rows, rows, opts)
    expected = set(random.Random(2024).sample([str(i) for i in range(100)], 17))
    assert [x["id"] for x in chosen] == [x["id"] for x in rows if x["id"] in expected]
    assert select_rows(rows, rows, opts)[0] == chosen
    assert select_rows(rows, rows, {**opts, "sample_seed": 3})[0] != chosen
    assert info["selected_ids_sha256"] == id_hash([x["id"] for x in chosen])
    assert info["partial_dataset"] and info["selected_units"] == 17
    other = [dict(x, answer="different") for x in rows]
    assert [x["id"] for x in select_rows(other, other, opts)[0]] == [
        x["id"] for x in chosen
    ]
    assert select_rows(rows, rows, {"sample_ratio": 1})[0] == rows
    assert len(select_rows(rows, rows, {"sample_ratio": 0.00001})[0]) == 1


def test_whole_groups_rounding_and_limit():
    rows = [{"id": f"{g}-{q}", "group": g} for g in range(10) for q in range(4)]
    def key(row):
        return row["group"]
    picked, info = select_rows(rows, rows, {"sample_ratio": 0.25}, key, "video")
    assert len(picked) == 8 and info["selected_units"] == 2
    assert all(
        sum(r["group"] == g for r in picked) == 4 for g in {r["group"] for r in picked}
    )
    limited, info = select_rows(
        rows, rows, {"sample_ratio": 0.5, "limit": 1}, key, "scene"
    )
    assert len(limited) == 4 and info["selected_units"] == 1
    with pytest.raises(ValueError):
        select_rows([], [], {})
    with pytest.raises(ValueError):
        validate_options({"limit": 0})


def test_sampling_result_is_marked_and_membership_saved(tmp_path):
    pytest.importorskip("pandas")
    from worldaakit.benchmarks.cv_bench import CvBench

    qs = [
        {
            "id": str(i),
            "question": "Which?",
            "options": ["A. one", "B. two"],
            "media": [],
            "metadata": {"type": "2D", "task": "count", "source": "ADE20K"},
        }
        for i in range(20)
    ]
    (tmp_path / "configs").mkdir()
    (tmp_path / "q.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qs))
    (tmp_path / "a.jsonl").write_text(
        "".join(json.dumps({"id": q["id"], "answer": "A"}) + "\n" for q in qs)
    )
    (tmp_path / "configs/benchmark.json").write_text(
        json.dumps(
            {
                "default_split": "test",
                "output_protocol": "short_answer",
                "splits": {
                    "test": {"questions": "q.jsonl", "answers": "a.jsonl", "count": 20}
                },
            }
        )
    )
    bench = CvBench({"data": str(tmp_path), "sample_ratio": 0.5, "sample_seed": 3})
    cases = tuple(bench.cases(None))
    assert len(cases) == 10
    assert all("answer" not in c.inputs for c in cases)
    pred = tuple(
        ArtifactBundle(c.id, outputs={"message": Artifact.value("core.json", {"role": "assistant", "content": "A"})})
        for c in cases
    )
    result = bench.evaluate(cases, pred, None)
    assert result.metadata["partial_dataset"]
    selection = result.metadata["selection"]
    assert selection["scored_case_ids"] == [c.id for c in cases]
    assert selection["selected_questions"] == 10 and selection["split_questions"] == 20
    assert result.metrics["accuracy"] == 100


def test_cached_results_follow_ratio_and_seed(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    from worldaakit import ModelAdapter
    from worldaakit.protocols import CHAT
    from worldaakit.runner import EvaluationRunner
    from worldaakit.benchmarks.cv_bench import CvBench

    class AnswerModel(ModelAdapter):
        id = "qa-sampling-cache-fixture"
        version = "1"
        protocol = CHAT.flags("image", "multi_image", "interleaved", "video", "frame_labels")
        outputs = {"message": CHAT.outputs["message"]}
        calls = 0

        def predict(self, request):
            assert "answer" not in request.inputs and "selection" not in request.inputs
            type(self).calls += 1
            return {"message": {"role": "assistant", "content": "A"}}

    data = tmp_path / "dataset"
    (data / "configs").mkdir(parents=True)
    qs = [
        {
            "id": str(i),
            "question": "Which?",
            "options": ["A. yes", "B. no"],
            "media": [],
            "metadata": {"type": "2D", "task": "count", "source": "ADE20K"},
        }
        for i in range(20)
    ]
    (data / "q.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qs))
    (data / "a.jsonl").write_text(
        "".join(json.dumps({"id": q["id"], "answer": "A"}) + "\n" for q in qs)
    )
    (data / "configs/benchmark.json").write_text(
        json.dumps(
            {
                "default_split": "test",
                "output_protocol": "short_answer",
                "splits": {
                    "test": {"questions": "q.jsonl", "answers": "a.jsonl", "count": 20}
                },
            }
        )
    )
    reg = Registry()
    reg.register_model(AnswerModel, source="test")
    reg.register_benchmark(CvBench, source="test")

    def run(ratio, seed):
        return EvaluationRunner(
            model=AnswerModel.id,
            benchmark="cv-bench",
            model_options={},
            benchmark_options={
                "data": str(data),
                "sample_ratio": ratio,
                "sample_seed": seed,
            },
            registry=reg,
            output_dir=tmp_path / "runs",
        ).run()

    first = run(0.5, 3)
    calls = AnswerModel.calls
    cached = run(0.5, 3)
    assert first["success"] and cached["success"] and AnswerModel.calls == calls == 10
    smaller = run(0.25, 3)
    different = run(0.5, 7)

    def selection(result):
        return json.loads((tmp_path / "runs" / result["run_id"] / "result.json").read_text())[
            "metadata"
        ]["selection"]

    assert (
        selection(first)["selected_ids_sha256"]
        == selection(cached)["selected_ids_sha256"]
    )
    assert smaller["cases"] == 5 and different["cases"] == 10
    assert (
        selection(smaller)["selected_ids_sha256"]
        != selection(first)["selected_ids_sha256"]
    )
    assert (
        selection(different)["selected_ids_sha256"]
        != selection(first)["selected_ids_sha256"]
    )
