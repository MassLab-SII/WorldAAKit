"""CV-Bench runs from the official Parquet layout as well as from prepared manifests."""

import os
import subprocess
import sys
from io import BytesIO
import json
from pathlib import Path

import pytest

from worldaakit import ModelAdapter
from worldaakit.benchmarks.cv_bench import CvBench
from worldaakit.protocols import CHAT
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner


@pytest.fixture
def release(tmp_path):
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    from PIL import Image

    directory = tmp_path / "cv-bench/download"
    directory.mkdir(parents=True)
    images = []
    for color in range(3):
        buffer = BytesIO()
        Image.new("RGB", (2, 3), (color, 30, 40)).save(buffer, format="PNG")
        images.append(buffer.getvalue())
    for dim, ids in (("2D", range(1438)), ("3D", range(1438, 2638))):
        rows = []
        for index in ids:
            rows.append(
                {
                    "idx": index,
                    "question": f"Where is object {index}?",
                    "choices": ["left", "right"],
                    "answer": "(A)" if index < 2 else "(B)",
                    "type": dim,
                    "task": "count",
                    "source": ("ADE20K", "COCO", "Omni3D")[index % 3],
                    "source_dataset": "fixture",
                    "filename": f"{index}.png",
                    "source_filename": f"{index}.png",
                    "image": {"bytes": images[index % 3], "path": f"{index}.png"},
                }
            )
        parquet.write_table(
            arrow.Table.from_pylist(rows),
            directory / f"test_{dim.lower()}.parquet",
            row_group_size=128,
        )
    return directory


def test_raw_and_prepared_cases_match(release, tmp_path):
    prepared = tmp_path / "legacy/cv-bench"
    source = prepared / "download"
    source.mkdir(parents=True)
    for shard in release.glob("*.parquet"):
        (source / shard.name).write_bytes(shard.read_bytes())
    src = Path(__file__).resolve().parents[2] / "src"
    for action in ("prepare", "validate"):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "worldaakit.benchmarks._backends.cv_bench.data",
                action,
                "--data-root",
                str(prepared.parent),
            ],
            cwd=Path(__file__).resolve().parents[2],
            env={**os.environ, "PYTHONPATH": str(src)},
            check=True,
            capture_output=True,
            text=True,
        )

    cache = tmp_path / "cache"
    for split, ids in (("test", ["0", "1"]), ("2D", ["0", "1"]), ("3D", ["1438", "1439"])):
        options = {
            "split": split,
            "limit": 2,
            "cache_dir": str(cache),
            "prompt_style": "benchmark-v2",
        }
        raw = CvBench({**options, "data": str(release)})
        legacy = CvBench({**options, "data": str(prepared)})
        assert raw.case_files().keys() == ({"2D", "3D"} if split == "test" else {split})
        assert set(legacy.case_files()) == {"config", "questions", "answers"}
        raw_cases = tuple(raw.cases(None))
        prepared_cases = tuple(legacy.cases(None))
        assert [case.id for case in raw_cases] == ids
        for left, right in zip(raw_cases, prepared_cases, strict=True):
            assert left.metadata == right.metadata and left.targets == right.targets
            assert (
                left.parameters == right.parameters
                and left.inputs["messages"] == right.inputs["messages"]
            )
            a, b = (Path(case.inputs["images"][0].uri) for case in (left, right))
            assert a.name == b.name and a.read_bytes() == b.read_bytes()
            assert a.is_relative_to(cache)


@pytest.fixture
def registry():
    class PickA(ModelAdapter):
        id = "pick-a"
        version = "1"
        protocol = CHAT.flags("image", "multi_image", "interleaved", "video", "frame_labels")
        outputs = {"message": CHAT.outputs["message"]}

        def predict(self, request):
            assert set(request.inputs) <= {"messages", "images"}
            return {"message": {"role": "assistant", "content": "A"}}

    registry = Registry()
    registry.register_model(PickA, source="fixture")
    registry.register_benchmark(CvBench, source="fixture")
    return registry


def test_download_layout_runs_read_only_and_retains_selected_images(release, registry, tmp_path):
    outputs = tmp_path / "runs"
    root = release.parent
    files_before = {item.relative_to(root) for item in root.rglob("*")}
    try:
        root.chmod(0o555)
        release.chmod(0o555)
        result = EvaluationRunner(
            model="pick-a",
            benchmark=CvBench.id,
            registry=registry,
            output_dir=outputs,
            benchmark_options={"data": str(root), "limit": 1},
        ).run()
    finally:
        root.chmod(0o755)
        release.chmod(0o755)
    assert result["success"] and result["metrics"]["accuracy"] == 100
    assert result["cases"] == result["predictions"] == 1
    assert files_before == {item.relative_to(root) for item in root.rglob("*")}
    assert len(list((outputs / ".state/cv-bench").rglob("*.png"))) == 1


@pytest.mark.parametrize("layout", ["raw", "prepared"])
def test_score_moved_predictions_without_source_data(
    release, layout, registry, monkeypatch, tmp_path
):
    root = release.parent
    if layout == "prepared":
        (root / "configs").mkdir()
        (root / "configs/benchmark.json").write_text(
            json.dumps(
                {
                    "default_split": "test",
                    "output_protocol": "short_answer",
                    "splits": {"test": {"count": 1, "questions": "q", "answers": "a"}},
                }
            )
        )
        question = {
            "id": "one",
            "question": "Which?",
            "options": ["first", "second"],
            "media": [],
            "metadata": {"source": "COCO", "task": "count", "type": "2D"},
        }
        (root / "q").write_text(json.dumps(question))
        (root / "a").write_text(json.dumps({"id": "one", "answer": "A"}))
    monkeypatch.setenv("WORLDAAKIT_DATA", str(root.parent))
    options = dict(
        model="pick-a", benchmark="cv-bench", benchmark_options={"limit": 1}, registry=registry
    )
    generation = EvaluationRunner(**options, output_dir=tmp_path / "gen", stop_after="predict")
    plan = generation.plan()
    assert plan.status == "runnable" and "cases-cv-bench" in plan.plan.requirements
    assert generation.run()["success"]
    archive = tmp_path / "archive"
    generation.run_dir.rename(archive)
    root.rename(tmp_path / "removed")
    monkeypatch.delenv("WORLDAAKIT_DATA")

    monkeypatch.chdir(tmp_path)  # Use an empty default data root after moving the release.
    cold = EvaluationRunner(**options, output_dir=tmp_path / "new").doctor()
    assert not cold["ok"] and str(tmp_path / "worldaakit_data/cv-bench") in json.dumps(cold)
    scoring = EvaluationRunner(
        **options, output_dir=tmp_path / "score", predictions_from=archive, reuse_results=False
    )
    assert scoring.doctor()["ok"]
    assert "cases-cv-bench" not in scoring.plan().plan.requirements
    card = scoring.run()
    assert card["success"] and card["metrics"]["accuracy"] == 100
    assert {k: v["status"] for k, v in card["stages"].items()} == {
        "cases": "cached",
        "predict": "cached",
        "evaluate": "completed",
    }


def test_raw_shard_membership_and_unknown_split(release):
    with pytest.raises(ValueError, match="split must be"):
        CvBench({"data": str(release), "split": "validation"}).case_files()
    (release / "test_2d.parquet").write_bytes((release / "test_3d.parquet").read_bytes())
    with pytest.raises(ValueError, match="expects 1438 rows"):
        tuple(CvBench({"data": str(release)}).cases(None))
