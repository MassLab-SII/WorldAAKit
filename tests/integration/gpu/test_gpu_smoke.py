"""Opt-in CUDA smoke tests for local generation and robotics suites."""

import json
import os
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import pytest

from worldaakit.cli import main
from worldaakit.io import read_json, read_jsonl
from worldaakit.paths import load_env
from worldaakit.registry import Registry
from worldaakit.suite import load_suite

pytestmark = pytest.mark.gpu


def _missing_gpu_requirement(message):
    if os.environ.get("WORLDAAKIT_REQUIRE_GPU") == "1":
        pytest.fail(message)
    pytest.skip(message)


def _require_cuda():
    if not any(os.environ.get(flag) == "1" for flag in (
        "WORLDAAKIT_RUN_GPU_TESTS", "WORLDAAKIT_REQUIRE_GPU",
    )):
        pytest.skip("set WORLDAAKIT_RUN_GPU_TESTS=1 to run GPU smoke tests")
    try:
        import torch
    except (ImportError, OSError) as error:
        _missing_gpu_requirement(f"GPU smoke tests require working PyTorch: {error}")
    if not torch.cuda.is_available():
        _missing_gpu_requirement("GPU smoke tests require CUDA visible to PyTorch")
    return torch


def _run_smoke(config_var, *arguments):
    value = os.environ.get(config_var)
    if not value:
        _missing_gpu_requirement(f"set {config_var} to a one-sample GPU suite YAML")
    config = Path(value).expanduser().resolve()
    if not config.is_file():
        _missing_gpu_requirement(f"{config_var} does not point to a suite YAML: {config}")

    load_env()
    suite = load_suite(config)
    assert len(suite.runs) == 1, f"{config_var} must select one model and benchmark pair"
    assert str(suite.runs[0].benchmark.options.get("limit")) == "1", (
        f"{config_var} must set benchmark.options.limit to 1"
    )
    with redirect_stdout(StringIO()) as stdout:
        exit_status = main([
            "suite", "run", "--config", str(config), "--test", "--no-cache", *arguments,
        ])
    assert exit_status == 0, stdout.getvalue()
    report = json.loads(stdout.getvalue())
    assert report["success"] and report["status"] == "completed", report
    cell, = report["cells"]
    assert cell["success"], cell
    return Path(cell["run_dir"])


def test_generation_smoke():
    _require_cuda()
    run_dir = _run_smoke("WORLDAAKIT_GPU_GEN_CONFIG", "--skip-score")
    prediction, = read_jsonl(run_dir / "artifacts/predictions.jsonl")
    media_paths = []
    for output in prediction["outputs"].values():
        for artifact in output if isinstance(output, list) else [output]:
            if artifact["type_id"] in {"core.image", "core.video"} and artifact.get("uri"):
                media_paths.append(Path(artifact["uri"]))
    assert media_paths, prediction["outputs"]
    assert all(path.is_file() and path.stat().st_size > 0 for path in media_paths), media_paths


def test_robotics_smoke():
    _require_cuda()
    run_dir = _run_smoke("WORLDAAKIT_GPU_ROBOT_CONFIG")
    result = read_json(run_dir / "result.json")
    assert result["metrics"], result
    assert len(result["samples"]) == 1, "configure the robotics suite to run one episode"
    coverage = result.get("metadata", {}).get("coverage")
    if coverage is None:
        coverage = result["metrics"].get("coverage")
    assert isinstance(coverage, (int, float)) and 0 < coverage <= 1, {
        "metadata": result.get("metadata"),
        "metrics": result["metrics"],
    }


def test_cuda_environment():
    assert _require_cuda().cuda.is_available()
    registry = Registry.discover(strict=True)
    assert not registry.issues
    assert registry.model_ids() and registry.benchmark_ids()
