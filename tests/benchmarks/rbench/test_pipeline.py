"""Exercise the RBench example pipeline from generation to aggregation."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from repo_paths import EXAMPLES

from worldaakit.benchmarks._backends.rbench import official
from worldaakit.benchmarks.rbench import RBenchCombined, RBenchI2V, RBenchMotion, RBenchQwen
from worldaakit.contracts import Request
from worldaakit.models.recorded_i2v import RecordedI2V

from .support import options, predictions


def test_the_example_suites_name_only_options_their_adapters_accept(monkeypatch, registry):
    import re

    import jsonschema

    from worldaakit.suite import load_suite

    for name in ("rbench-generation", "rbench-scoring", "rbench-combined"):
        text = (EXAMPLES / "rbench" / f"{name}.yaml").read_text()
        for variable in set(re.findall(r"\$\{(\w+)\}", text)):
            monkeypatch.setenv(variable, "http://127.0.0.1:8000" if variable.endswith("URL") else f"/data/{variable}")
        runs = load_suite(EXAMPLES / "rbench" / f"{name}.yaml").to_dict()["runs"]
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

    path = EXAMPLES / "rbench/run_full.py"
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


@pytest.mark.slow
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


def stub_generation(entry, monkeypatch, run_dir, rows):
    directory = run_dir / "official/rbench"
    directory.mkdir(parents=True)
    (directory / "manifest.json").write_text(json.dumps(rows))
    calls = []

    class Runner:
        def __init__(self, suite):
            calls.append(suite.name)

        def run(self):
            if len(calls) == 1:
                return {"success": True, "cells": [{"run_dir": str(run_dir)}]}
            return {"success": False, "cells": [{"error": "judge worker failed"}]}

    monkeypatch.setattr(entry, "SuiteRunner", Runner)
    return calls


def test_full_entry_stops_before_scoring_an_incomplete_generation(bench, monkeypatch):
    entry = full_entry()
    config = full_config(bench, monkeypatch)
    calls = stub_generation(entry, monkeypatch, bench.root / "partial", [])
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
    rows = [{"case_id": f"{group}-{index}", "group": group}
            for group, count in official.GROUP_COUNTS.items() for index in range(count)]
    calls = stub_generation(entry, monkeypatch, bench.root / "complete", rows)
    with pytest.raises(RuntimeError, match="judge worker failed"):
        entry.run_full(config)
    assert calls == ["full-example", "rbench-scoring"]
    assert not (bench.root / "evaluation/rbench-full.json").exists()
