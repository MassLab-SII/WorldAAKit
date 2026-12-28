"""CPU-only snapshots that guard the refactor: adapter specs, pairings, mock run.

Regenerate after an intended change with:
    WORLDAAKIT_UPDATE_GOLDEN=1 python -m pytest tests/core/test_golden.py
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _digest(value) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def catalog() -> dict:
    from worldaakit.registry import Registry

    registry = Registry.discover(strict=True)
    models = {item: _digest(registry.model(item).spec().to_dict()) for item in registry.model_ids()}
    benchmarks = {
        item: _digest(registry.benchmark(item).spec().to_dict()) for item in registry.benchmark_ids()
    }
    return {"models": models, "benchmarks": benchmarks}


def compat() -> dict:
    from worldaakit._engine.planner import Planner
    from worldaakit.registry import Registry

    registry = Registry.discover(strict=True)
    planner = Planner()
    benchmarks = {name: registry.benchmark(name).spec() for name in registry.benchmark_ids()}
    result = {}
    for model in registry.model_ids():
        model_spec = registry.model(model).spec()
        for benchmark, spec in benchmarks.items():
            decision = planner.plan(model_spec, spec)
            if decision.status == "not_applicable":
                continue
            result[f"{model} x {benchmark}"] = {
                "status": decision.status,
                "endpoint": decision.binding.endpoint if decision.binding else None,
            }
    return result


def mock_suite() -> dict:
    from worldaakit.registry import Registry
    from worldaakit.suite import SuiteRunner, load_suite

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        samples = root / "samples.json"
        samples.write_text(json.dumps([
            {"id": "a", "prompt": "hello", "answer": "hello"},
            {"id": "b", "prompt": "world", "answer": "planet"},
        ]))
        config = root / "suite.yaml"
        config.write_text(
            "name: golden\noutput_dir: results\nmodels: [mock]\n"
            "benchmarks:\n  - id: mock\n    options:\n      dataset: ./samples.json\n"
        )
        result = SuiteRunner(load_suite(config), Registry.discover(strict=True)).run()
        cell = result["cells"][0]
        evaluation = json.loads((Path(cell["run_dir"]) / "result.json").read_text())
        return {
            "success": result["success"],
            "metrics": cell["metrics"],
            "stages": {name: value["status"] for name, value in cell["stages"].items()},
            "samples": evaluation["samples"],
        }


SNAPSHOTS = {"catalog": catalog, "compat": compat, "mock_suite": mock_suite}


def check(name: str) -> tuple[dict, dict]:
    current = SNAPSHOTS[name]()
    path = ROOT / f"{name}.json"
    if os.environ.get("WORLDAAKIT_UPDATE_GOLDEN"):
        path.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
    elif not path.exists():
        raise FileNotFoundError(
            f"Missing golden snapshot {path}. Re-record explicitly with WORLDAAKIT_UPDATE_GOLDEN=1."
        )
    return json.loads(path.read_text()), json.loads(json.dumps(current))
