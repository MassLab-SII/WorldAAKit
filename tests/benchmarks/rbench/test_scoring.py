"""RBench: official inputs and export, group-wise scoring, score-table adoption, and the judge,
motion and aggregation backends driving stand-ins of the pinned upstream scripts (same entry
points, arguments and output layout)."""
import csv
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from worldaakit.benchmarks._backends.rbench import official, scores
from worldaakit.benchmarks.rbench import RBenchCombined, RBenchI2V, RBenchMotion, RBenchQwen
from worldaakit.models.recorded_i2v import RecordedI2V

from .support import judged, options, predictions


@pytest.mark.slow
def test_cases_are_the_official_inputs_and_export_uses_the_official_layout(bench):
    benchmark = RBenchI2V(options(bench))
    cases = list(benchmark.cases(None))
    assert len(cases) == 650 and {c.metadata["group"] for c in cases} == set(official.GROUP_COUNTS)
    assert cases[0].inputs["prompt"].data == "detailed common_manipulation 0"
    original = list(RBenchI2V({**options(bench), "prompt_setting": "original"}).cases(None))
    assert original[0].inputs["prompt"].data == "short 0"
    context = bench.context("export")
    result = benchmark.evaluate(cases[:3], predictions(cases[:3], bench.root), context)
    assert result.metrics == {"generated_videos": 3, "coverage": 3 / 650}
    exported = official.video(context.run_dir / "official/rbench", "Model-1.0", "common_manipulation", cases[0].id)
    assert exported.read_bytes() == b"video" + cases[0].id.encode()
    with pytest.raises(ValueError, match="export_name"):
        RBenchI2V({**options(bench), "export_name": "../escape"}).export_name()
    rows = json.loads((bench.data / "prompts/quad_prompts.json").read_text())
    rows[0]["image_path"] = "../outside.png"
    (bench.data / "prompts/quad_prompts.json").write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="outside imgs"):
        list(benchmark.cases(None))


def test_generation_limit_selects_two_inputs_but_scoring_rejects_partial_group(bench):
    selected = list(RBenchI2V(options(bench, limit=2)).cases(None))
    assert [case.id for case in selected] == ["common_manipulation_000", "common_manipulation_001"]
    with pytest.raises(ValueError, match="every video"):
        RBenchQwen(judged(bench)).scored_groups(selected)


@pytest.mark.slow
def test_a_group_is_scored_only_when_all_its_videos_exist(bench):
    cases = list(RBenchQwen(judged(bench)).cases(None))
    rejected = cases[0].id  # a provider refused one common_manipulation video
    unscored = RBenchQwen.scoring_exclusions(cases, {rejected})
    assert set(unscored) == {c.id for c in cases if c.metadata["group"] == "common_manipulation"} - {rejected}
    with pytest.raises(ValueError, match="every video"):
        RBenchQwen(judged(bench)).scored_groups(cases[:10])
    with pytest.raises(ValueError, match="groups must be distinct"):
        RBenchMotion({**options(bench), "groups": ["common_manipulation"]}).groups()


@pytest.mark.slow
def test_judging_scores_every_table_once_and_resumes_from_the_state(bench):
    benchmark = RBenchQwen(judged(bench))
    cases = list(benchmark.cases(None))
    videos = predictions(cases, bench.root)
    first = benchmark.evaluate(cases, videos, bench.context("first"))
    assert first.metrics["common_manipulation_qwen_score"] == 0.5  # (3 - 1) / 4
    assert first.metrics["all_tasks_qwen_score"] == 0.5
    assert first.metrics["quad_1_robot_subject_stability_raw_mean"] == 9
    assert (first.metrics["judged_videos"], first.metrics["vlm_score_rows"]) == (650, 1450)
    assert first.metadata["vlm_complete"] is True
    assert bench.calls == [("judge", benchmark.runtime_id)]
    # A rerun finds every table in the judge state: nothing is judged or loaded again.
    with patch.dict(sys.modules, {"transformers": None}):  # importing the judge would fail
        second = benchmark.evaluate(cases, videos, bench.context("second"))
    assert second.metrics == first.metrics
    evidence = json.loads((bench.root / "second/official/rbench/judge_evidence.json").read_text())
    assert evidence["judge_revision"] and len(evidence["tables"]) == 9
    # Other videos are other tables: the changed group is judged, never adopted.
    third = RBenchQwen({**judged(bench), "groups": ["quad"]})
    quad = [c for c in cases if c.metadata["group"] == "quad"]
    changed = predictions(quad, bench.root / "other", content=b"other")
    third.evaluate(quad, changed, bench.context("third"))
    assert bench.calls.count(("judge", benchmark.runtime_id)) == 3


@pytest.mark.slow
def test_tables_judged_elsewhere_are_adopted_only_for_the_same_videos_and_judge(bench):
    benchmark = RBenchQwen(judged(bench))
    cases = list(benchmark.cases(None))
    videos = predictions(cases, bench.root)
    benchmark.evaluate(cases, videos, bench.context("judged"))
    source = bench.root / "judged/official/rbench"
    shards = {group: source for group in official.GROUP_COUNTS}  # e.g. nine shards merged
    adopted = RBenchQwen(judged(bench, results_sources=shards))
    calls = len(bench.calls)
    result = adopted.evaluate(cases, videos, bench.context("adopted"))
    assert len(bench.calls) == calls and result.metrics["all_tasks_qwen_score"] == 0.5
    assert adopted.runtime_for_run().assets == tuple(a for a in benchmark.runtime_for_run().assets
                                                     if not a.startswith("{judge_model}"))
    for change, message in (({"max_new_tokens": 512}, "max_new_tokens"), ({"judge_revision": "other"}, "judge_revision")):
        with pytest.raises(ValueError, match=message):
            RBenchQwen(judged(bench, results_sources=str(source), **change)).evaluate(cases, videos, bench.context(message))
    other = predictions(cases, bench.root / "other", content=b"x")
    with pytest.raises(ValueError, match="videos differ"):
        RBenchQwen(judged(bench, results_sources=str(source))).evaluate(cases, other, bench.context("other-videos"))
    script = official.script(bench.repo, "quad", official.STABILITY)
    script.write_text(script.read_text() + "\n# changed\n")
    with pytest.raises(ValueError, match="another eval/4_embodiments/1_robot_subject_stability.py"):
        RBenchQwen(judged(bench, results_sources=str(source))).evaluate(cases, videos, bench.context("other-script"))


def test_historical_sources_name_their_videos_in_an_inventory(bench, tmp_path):
    group = "quad"
    names = [row["name"] for row in official.prompts(bench.data, group)]
    videos = {name: f"{i:064x}" for i, name in enumerate(names)}
    expected = scores.identity(bench.data, bench.repo, group, videos, {"judge_revision": "r", "max_new_tokens": 1024,
                                                                       "seed": 42})
    source = tmp_path / "historical/official"
    record = scores.evidence(expected)
    del record["input_videos_sha256"]
    source.mkdir(parents=True)
    (source / "judge_evidence.json").write_text(json.dumps(record))
    (source.parent / "input_manifest.json").write_text(json.dumps([{"name": n, "sha256": d} for n, d in videos.items()]))
    for metric in official.EMBODIMENT_METRICS:
        path = official.table(source, "Model-1.0", group, metric)
        path.parent.mkdir(parents=True)
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["name", "score", "option"])
            writer.writeheader()
            for name in official.expected_names(metric, names):
                writer.writerow({"name": name, "score": 2, "option": "A"})
    tables = scores.adopt(source, expected, tmp_path / "work", export="Model-1.0")
    assert [t["metric"] for t in tables] == list(official.EMBODIMENT_METRICS)


@pytest.mark.slow
def test_motion_runs_the_official_scripts_and_the_combination_aggregates_them(bench):
    motion = RBenchMotion(options(bench, checkpoints=str(bench.root)))
    cases = list(RBenchQwen(judged(bench)).cases(None))
    videos = predictions(cases, bench.root)
    embodied = [c for c in cases if c.metadata["group"] in official.EMBODIMENTS]
    by_case = {p.case_id: p for p in videos}
    result = motion.evaluate(embodied, [by_case[c.id] for c in embodied], bench.context("motion"))
    assert result.metrics["quad_motion_amplitude_mean"] == 0.5 and result.metrics["motion_videos"] == 400
    combined = RBenchCombined(judged(bench, motion_results=str(bench.root / "motion/official/rbench")))
    full = combined.evaluate(cases, videos, bench.context("combined"))
    assert full.metrics["quad_official_qwen_score"] == 0.5  # (0.75 + 0.25) / 2
    assert full.metrics["leaderboard_nine_category_avg"] == pytest.approx(0.5)
    assert full.metadata["replicates"] == 1 and full.metadata["protocol_complete"] is False
    # Motion scored on other videos cannot be combined with these.
    other = predictions(cases, bench.root / "other", content=b"y")
    with pytest.raises(ValueError, match="motion was scored on another"):
        RBenchCombined(judged(bench, motion_results=str(bench.root / "motion/official/rbench"))).evaluate(
            cases, other, bench.context("mismatch"))


def test_recorded_videos_answer_only_their_own_inputs(tmp_path):
    image = tmp_path / "frame.png"
    image.write_bytes(b"frame")
    video = tmp_path / "case-1" / "vision.mp4"
    video.parent.mkdir()
    video.write_bytes(b"mp4")
    (video.parent / "input.json").write_text(json.dumps({"prompt": "go", "image": str(image)}))
    request = SimpleNamespace(id="r", case_id="case-1", inputs={"prompt": SimpleNamespace(data="go"),
                                                               "image": SimpleNamespace(uri=str(image))})
    for source in (tmp_path, tmp_path / "manifest.json"):
        (tmp_path / "manifest.json").write_text(json.dumps([{"case_id": "case-1", "prompt": "go", "image": str(image),
                                                             "video": str(video)}]))
        model = RecordedI2V({"source": str(source), "source_model": "Wan2.2-A14B"})
        model.start(SimpleNamespace(run_dir=tmp_path))
        bundle = model.predict(request)
        assert bundle.outputs["video"].uri == str(video.resolve())
        assert bundle.provenance["source_model"] == "Wan2.2-A14B"
    request.inputs["prompt"] = SimpleNamespace(data="other")
    with pytest.raises(ValueError, match="another prompt"):
        model.predict(request)
    with pytest.raises(ValueError, match="source_model"):
        RecordedI2V({"source": str(tmp_path)}).start(SimpleNamespace(run_dir=tmp_path))
