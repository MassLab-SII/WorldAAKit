"""RBench: official inputs and export, group-wise scoring, score-table adoption, and the judge,
motion and aggregation backends driving stand-ins of the pinned upstream scripts (same entry
points, arguments and output layout)."""
import csv
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

from worldaakit.benchmarks._backends.rbench import official, scores
from worldaakit.benchmarks.rbench import RBenchCombined, RBenchI2V, RBenchMotion, RBenchQwen
from worldaakit.contracts import Artifact, ArtifactBundle, Request
from worldaakit.context import state_dir
from worldaakit.models.recorded_i2v import RecordedI2V

TASK_SCRIPT = '''
import csv, json, os
AutoProcessor = AutoModelForImageTextToText = None
class Video_preprocess:
    def convert_video_to_grid(self, video_path, num_image=6):
        out = os.path.join(os.path.dirname(video_path), f"image_grid_{num_image}frame")
        os.makedirs(out, exist_ok=True)
        for v in sorted(os.listdir(video_path)):
            open(os.path.join(out, v.split(".")[0] + ".jpg"), "w").write("grid")
        return out
def run_qwen_local():
    AutoProcessor.from_pretrained(args.qwen_model_path); AutoModelForImageTextToText.from_pretrained(args.qwen_model_path)
    prompts = json.load(open(args.read_prompt_file))
    os.makedirs(args.output_path, exist_ok=True)
    with open(os.path.join(args.output_path, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "score", "prompt", "details"]); w.writeheader()
        for grid in sorted(os.listdir(args.image_grid_path)):
            row = prompts[int(grid[:4]) - 1]
            w.writerow({"name": row["name"], "score": 3, "prompt": row["prompt"], "details": "{}"})
'''
EMBODIMENT_SCRIPT = '''
import csv, json, os
AutoProcessor = AutoModelForImageTextToText = None
STABILITY = {stability}
class Video_preprocess:
    def convert_video_to_grid(self, video_path, num_image=6):
        out = os.path.join(os.path.dirname(video_path), "image_grid_2frame" if STABILITY else f"image_grid_{{num_image}}frame")
        os.makedirs(out, exist_ok=True)
        for v in sorted(os.listdir(video_path)):
            open(os.path.join(out, v.split(".")[0] + (".jpeg" if STABILITY else ".jpg")), "w").write("grid")
        return out
def main():
    AutoModelForImageTextToText.from_pretrained(args.qwen_model_path)
    prompts = json.load(open(args.read_prompt_file))
    os.makedirs(args.output_path, exist_ok=True)
    with open(os.path.join(args.output_path, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "score", "option", "prompt"]); w.writeheader()
        for grid in sorted(os.listdir(args.image_grid_path)):
            row = prompts[int(grid[:4]) - 1]
            w.writerow({{"name": grid if STABILITY else row["name"], "score": 9 if STABILITY else 4,
                        "option": "A, B" if STABILITY else "", "prompt": row["prompt"]}})
'''
MOTION_SCRIPTS = {
    "4_create_meta_info.py": '''
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("-v"); p.add_argument("-i"); p.add_argument("-o"); a = p.parse_args()
rows = [{"index": r["name"], "filepath": os.path.join(a.v, r["name"] + ".mp4")} for r in json.load(open(a.i))
        if os.path.exists(os.path.join(a.v, r["name"] + ".mp4"))]
os.makedirs(os.path.dirname(a.o), exist_ok=True); json.dump(rows, open(a.o, "w"))
''',
    "5_motion_amplitude.py": '''
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--meta_info_path"); a, _ = p.parse_known_args()
assert os.path.isdir("pkgs") and os.path.isdir("checkpoints")
rows = json.load(open(a.meta_info_path)); [r.update(perceptible_amplitude_robotic_manipulator=0.5) for r in rows]
json.dump(rows, open(a.meta_info_path, "w"))
''',
    "6_motion_smoothness.py": '''
import argparse, json
p = argparse.ArgumentParser(); p.add_argument("--meta_info_path"); a, _ = p.parse_known_args()
rows = json.load(open(a.meta_info_path)); [r.update(motion_smoothness_score=0.9) for r in rows]
json.dump(rows, open(a.meta_info_path, "w"))
''',
    "7_motion_total_score.py": "print('total')\n",
}
SUMMARIZE = '''
import argparse, csv, json, os
p = argparse.ArgumentParser()
for name in ("--i2v_model_name", "--robot_type", "--qwen_eval_name"): p.add_argument(name)
a = p.parse_args()
root = os.path.join("results/4_embodiments", a.i2v_model_name, a.robot_type)
names = sorted(r["index"] for r in json.load(open(os.path.join(root, "motion/results.json"))))
for metric in ("1_robot_subject_stability", "2_physical_plausibility", "3_task_adherence_consistency"):
    staged = {r["name"] for r in csv.DictReader(open(os.path.join(root, "VQA", a.qwen_eval_name, metric, "results.csv")))}
    assert {os.path.splitext(n)[0] for n in staged} == set(names), metric
cols = ["name", "PSS", "TAC", "RSS", "MS", "MA", "Task_Completion", "Visual_Quality"]
with open(os.path.join(root, "score_summary_penalized_qwen.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(cols)
    for n in names + ["MEAN"]:
        w.writerow([n, 0.75, 0.75, 0.5, 0.9, 0.5, 0.75, 0.25])
'''


def release(root):
    """A fake RBench release: the official counts per group, one shared image."""
    (root / "imgs").mkdir(parents=True)
    (root / "imgs/frame.png").write_bytes(b"frame")
    (root / "prompts").mkdir()
    for group, count in official.GROUP_COUNTS.items():
        rows = [{"name": f"{group}_{i:03d}".replace("-", "_"), "image_path": "frame.png", "prompt": f"short {i}",
                 "prompt detailed": f"detailed {group} {i}", "robotic manipulator": "arm",
                 "manipulated object": "cube", "view": "front"} for i in range(count)]
        (root / "prompts" / f"{group}_prompts.json").write_text(json.dumps(rows))
    return root


def upstream(root):
    """Stand-ins of the pinned ReVidgen scripts at their upstream paths."""
    for task in official.TASKS:
        (root / "eval/5_tasks").mkdir(parents=True, exist_ok=True)
        (root / "eval/5_tasks" / f"{task}.py").write_text(TASK_SCRIPT)
    embodiments = root / "eval/4_embodiments"
    embodiments.mkdir(parents=True)
    for metric in official.EMBODIMENT_METRICS:
        (embodiments / f"{metric}.py").write_text(EMBODIMENT_SCRIPT.format(stability=metric == official.STABILITY))
    for name, text in MOTION_SCRIPTS.items():
        (embodiments / name).write_text(text)
    (embodiments / "8_summarize_robot_results.py").write_text(SUMMARIZE)
    (root / "pkgs").mkdir()
    return root


def predictions(cases, root, *, content=b"video"):
    root.mkdir(parents=True, exist_ok=True)
    out = []
    for case in cases:
        path = root / f"{case.id}.mp4"
        path.write_bytes(content + case.id.encode())
        out.append(ArtifactBundle(request_id="r-" + case.id, case_id=case.id,
                                  outputs={"video": Artifact.file("core.video", path)}, provenance={"model": "m"}))
    return out


@pytest.fixture
def bench(tmp_path):
    data, repo = release(tmp_path / "rbench"), upstream(tmp_path / "revidgen")
    calls = []

    def call(target, payload, **kwargs):
        calls.append((target.__name__, kwargs["runtime"]))
        return target(payload)

    def context(name):
        run = tmp_path / name
        run.mkdir()
        return SimpleNamespace(run_dir=run, reuse_results=True, call=call,
                               state_dir=lambda key: state_dir(tmp_path / ".state", key))

    torch = ModuleType("torch")
    torch.__version__ = "2.x"
    torch.manual_seed = lambda seed: None
    torch.cuda = SimpleNamespace(device_count=lambda: 1)
    model = SimpleNamespace(eval=lambda: None, generation_config=SimpleNamespace(to_dict=lambda: {"do_sample": False}),
                            hf_device_map={"": 0})
    transformers = ModuleType("transformers")
    transformers.__version__ = "4.x"
    transformers.AutoProcessor = SimpleNamespace(from_pretrained=lambda *a, **k: "processor")
    transformers.AutoModelForImageTextToText = SimpleNamespace(from_pretrained=lambda *a, **k: model)
    with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
            patch.object(RBenchI2V, "source_path", lambda self, name: repo):
        yield SimpleNamespace(data=data, repo=repo, root=tmp_path, context=context, calls=calls)


def options(bench, **extra):
    return {"data": str(bench.data), "export_name": "Model-1.0", **extra}


def judged(bench, **extra):
    return options(bench, judge_model=str(bench.root / "judge"), **extra)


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


def test_a_group_is_scored_only_when_all_its_videos_exist(bench):
    cases = list(RBenchQwen(judged(bench)).cases(None))
    rejected = cases[0].id  # a provider refused one common_manipulation video
    unscored = RBenchQwen.scoring_exclusions(cases, {rejected})
    assert set(unscored) == {c.id for c in cases if c.metadata["group"] == "common_manipulation"} - {rejected}
    with pytest.raises(ValueError, match="every video"):
        RBenchQwen(judged(bench)).scored_groups(cases[:10])
    with pytest.raises(ValueError, match="groups must be distinct"):
        RBenchMotion({**options(bench), "groups": ["common_manipulation"]}).groups()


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
    changed = predictions(cases, bench.root / "other", content=b"other")
    third = RBenchQwen({**judged(bench), "groups": ["quad"]})
    quad = [c for c in cases if c.metadata["group"] == "quad"]
    third.evaluate(quad, [p for p in changed if p.case_id in {c.id for c in quad}], bench.context("third"))
    assert bench.calls.count(("judge", benchmark.runtime_id)) == 3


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


def test_the_example_suites_name_only_options_their_adapters_accept(monkeypatch):
    import re

    import jsonschema

    from worldaakit.registry import default_registry
    from worldaakit.suite import load_suite

    examples = Path(__file__).resolve().parents[2] / "examples"
    registry = default_registry()
    for name in ("rbench-generation", "rbench-scoring", "rbench-combined"):
        text = (examples / "rbench" / f"{name}.yaml").read_text()
        for variable in set(re.findall(r"\$\{(\w+)\}", text)):
            monkeypatch.setenv(variable, "http://127.0.0.1:8000" if variable.endswith("URL") else f"/data/{variable}")
        runs = load_suite(examples / "rbench" / f"{name}.yaml").to_dict()["runs"]
        assert runs
        for run in runs:
            model, bench = run["model"], run["benchmark"]
            registry.model(model["id"])(model.get("options") or {})
            assert registry.benchmark(bench["id"])(bench.get("options") or {}).id.startswith("rbench")
            schema = registry.model(model["id"]).spec().endpoints[model.get("endpoint", "i2v")].parameters
            if schema:
                jsonschema.validate(model.get("parameters") or {}, schema)


def full_entry():
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "examples/rbench/run_full.py"
    spec = importlib.util.spec_from_file_location("rbench_full_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def full_config(bench, monkeypatch):
    import yaml

    for key in ("RBENCH_JUDGE_MODEL", "RBENCH_VLM_ENV", "RBENCH_MOTION_CHECKPOINTS", "RBENCH_MOTION_ENV"):
        (bench.root / key).mkdir()
        monkeypatch.setenv(key, str(bench.root / key))
    monkeypatch.setenv("RBENCH_SCORE_OUTPUT_DIR", str(bench.root / "evaluation"))
    config = bench.root / "full.yaml"
    config.write_text(yaml.safe_dump({"name": "full-example", "output_dir": str(bench.root / "generation"),
        "runs": [{"model": {"id": "recorded-i2v", "endpoint": "i2v"},
                  "benchmark": {"id": "rbench-i2v", "options": options(bench)}}]}))
    return config


@pytest.mark.parametrize("prepare", [False, True])
def test_full_entry_passes_the_same_650_videos_through_both_judges_and_aggregation(bench, monkeypatch, prepare):
    entry = full_entry()
    config = full_config(bench, monkeypatch)
    stages = []
    classes = {c.id: c for c in (RBenchI2V, RBenchQwen, RBenchMotion, RBenchCombined)}

    class Runner:
        # Exercise the real benchmark evaluators and their existing upstream stand-ins.
        # The suite launcher and model inference are replaced, so no GPU/API is used.
        def __init__(self, suite):
            self.suite = suite

        def setup(self):
            return {"success": True}

        doctor = setup

        def run(self):
            cells = []
            for run in self.suite.runs:
                benchmark = classes[run.benchmark.id](run.benchmark.options)
                cases = list(benchmark.cases(None))
                context = bench.context(f"{benchmark.id}-{len(stages)}")
                if benchmark.id == "rbench-i2v":
                    bundles = predictions(cases, bench.root / "videos")
                else:
                    rows = json.loads(Path(run.model.options["source"]).read_text())
                    assert len(rows) == 650
                    assert run.model.options["source_model"] == "Model-1.0"
                    replay = RecordedI2V(run.model.options)
                    replay.start(context)
                    bundles = [replay.predict(Request(id=case.id, case_id=case.id, endpoint="i2v",
                               inputs=case.inputs, outputs=("video",))) for case in cases]
                result = benchmark.evaluate(cases, bundles, context)
                stages.append(benchmark.id)
                cells.append({"benchmark": benchmark.id, "run_dir": str(context.run_dir), "metrics": result.metrics})
            return {"success": True, "cells": cells}

    monkeypatch.setattr(entry, "SuiteRunner", Runner)
    prepared = []
    def prepare_video(manifest, output):
        prepared.append(manifest)
        target = output / "manifest.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(manifest.read_text())
        return target
    monkeypatch.setitem(sys.modules, "prepare_videos", SimpleNamespace(prepare=prepare_video, preflight=lambda: None))
    result = entry.run_full(config, setup=True, preflight=True, first_five_seconds=prepare)
    assert bool(prepared) == prepare
    if prepare:
        assert Path(result["manifest"]).parent.name == "prepared-videos"
    assert stages == ["rbench-i2v", "rbench-qwen-local", "rbench-motion-local", "rbench-qwen-combined"]
    assert result["metrics"]["judged_videos"] == 650
    assert result["metrics"]["vlm_score_rows"] == 1450
    assert result["metrics"]["leaderboard_nine_category_avg"] == 0.5
    assert Path(result["motion_results"], "motion_summary.json").is_file()
    assert json.loads((bench.root / "evaluation/rbench-full.json").read_text()) == result
    assert [name for name, _ in bench.calls] == ["judge", "score", "aggregate"]
    with patch.dict(sys.modules, {"transformers": None}):
        resumed = entry.run_full(config)
    assert resumed["metrics"] == result["metrics"]
    # Reuse completed Qwen tables; motion keeps its existing per-group rerun behavior.
    assert [name for name, _ in bench.calls] == ["judge", "score", "aggregate", "judge", "score", "aggregate"]


def test_full_entry_stops_before_scoring_an_incomplete_generation(bench, monkeypatch):
    entry = full_entry()
    config = full_config(bench, monkeypatch)
    directory = bench.root / "partial/official/rbench"
    directory.mkdir(parents=True)
    (directory / "manifest.json").write_text("[]")
    calls = []

    class Runner:
        def __init__(self, suite):
            calls.append(suite.name)

        def run(self):
            return {"success": True, "cells": [{"run_dir": str(bench.root / "partial")} ]}

    monkeypatch.setattr(entry, "SuiteRunner", Runner)
    with pytest.raises(ValueError, match="generation is incomplete"):
        entry.run_full(config)
    assert calls == ["full-example"]


def test_full_entry_checks_scoring_variables_before_generating(bench, monkeypatch):
    entry = full_entry()
    config = full_config(bench, monkeypatch)
    monkeypatch.delenv("RBENCH_VLM_ENV")
    monkeypatch.setattr(entry, "SuiteRunner", lambda suite: pytest.fail("generation started before config validation"))
    with pytest.raises(ValueError, match="RBENCH_VLM_ENV"):
        entry.run_full(config)


def test_full_entry_does_not_aggregate_after_a_scoring_failure(bench, monkeypatch):
    entry = full_entry()
    config = full_config(bench, monkeypatch)
    directory = bench.root / "complete/official/rbench"
    directory.mkdir(parents=True)
    rows = [{"case_id": f"{group}-{index}", "group": group}
            for group, count in official.GROUP_COUNTS.items() for index in range(count)]
    (directory / "manifest.json").write_text(json.dumps(rows))
    calls = []

    class Runner:
        def __init__(self, suite):
            calls.append(suite.name)

        def run(self):
            if len(calls) == 1:
                return {"success": True, "cells": [{"run_dir": str(bench.root / "complete")} ]}
            return {"success": False, "cells": [{"error": "judge worker failed"}]}

    monkeypatch.setattr(entry, "SuiteRunner", Runner)
    with pytest.raises(RuntimeError, match="judge worker failed"):
        entry.run_full(config)
    assert calls == ["full-example", "rbench-scoring"]
    assert not (bench.root / "evaluation/rbench-full.json").exists()
