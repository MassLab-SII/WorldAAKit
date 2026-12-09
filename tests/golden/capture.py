"""Record or compare GPU baselines for real model x benchmark runs (run on a GPU host).

    python tests/golden/capture.py record  examples/suites/generation-benchmarks.yaml --out /tmp/golden-runs
    python tests/golden/capture.py compare examples/suites/generation-benchmarks.yaml --out /tmp/golden-runs

Each suite runs twice in test mode. A cell is deterministic when both runs produce
the same artifact digests; compare then requires identical digests, otherwise metrics
within --tolerance.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "runs"
_VOLATILE = re.compile(r"(_at|_seconds|duration|timestamp|time|path|uri|run_dir|run_id|pid)$")


def _normalize(value):
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in sorted(value.items()) if not _VOLATILE.search(str(k))}
    if isinstance(value, list):
        return [_normalize(item) for item in value]
    if isinstance(value, str) and (value.startswith("/") or "/tmp" in value):
        return "<path>"
    return value


def _digests(run_dir: Path) -> list[str]:
    objects = run_dir / "artifacts" / "objects"
    if not objects.is_dir():
        return []
    return sorted(
        hashlib.sha256(path.read_bytes()).hexdigest() for path in objects.rglob("*") if path.is_file()
    )


def _run(config: Path) -> dict:
    from worldaakit.suite import SuiteRunner, load_suite

    cells = {}
    with tempfile.TemporaryDirectory() as directory:
        suite = replace(load_suite(config, test_mode=True), output_dir=Path(directory))
        result = SuiteRunner(suite).run()
        for cell in result["cells"]:
            name = f"{cell['model']}--{cell['benchmark']}"
            run_dir = Path(cell.get("run_dir", directory))
            evaluation = run_dir / "result.json"
            cells[name] = {
                "success": cell["success"],
                "metrics": cell.get("metrics", {}),
                "stages": sorted(cell.get("stages", {})),
                "result": _normalize(json.loads(evaluation.read_text())) if evaluation.is_file() else None,
                "artifacts": _digests(run_dir),
            }
    return cells


def record(config: Path, out: Path) -> None:
    first, second = _run(config), _run(config)
    out.mkdir(parents=True, exist_ok=True)
    for name, cell in first.items():
        cell["deterministic"] = cell["artifacts"] == second.get(name, {}).get("artifacts")
        (out / f"{name}.json").write_text(json.dumps(cell, indent=2, sort_keys=True) + "\n")
        print(f"recorded {name} deterministic={cell['deterministic']}")


def compare(config: Path, out: Path, tolerance: float) -> int:
    failures = 0
    for name, cell in _run(config).items():
        path = out / f"{name}.json"
        if not path.is_file():
            print(f"MISSING baseline {name}")
            failures += 1
            continue
        expected = json.loads(path.read_text())
        problems = []
        if cell["success"] != expected["success"]:
            problems.append("success differs")
        for metric, value in expected["metrics"].items():
            actual = cell["metrics"].get(metric)
            if actual is None or not math.isclose(actual, value, rel_tol=0, abs_tol=tolerance):
                problems.append(f"{metric}: {value} -> {actual}")
        if expected.get("deterministic") and cell["artifacts"] != expected["artifacts"]:
            problems.append("artifact digests differ")
        print(f"{'OK  ' if not problems else 'FAIL'} {name} {'; '.join(problems)}")
        failures += bool(problems)
    return failures


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("record", "compare"))
    parser.add_argument("configs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--tolerance", type=float, default=0.0)
    args = parser.parse_args(argv)
    failures = 0
    for config in args.configs:
        if args.action == "record":
            record(config, args.out)
        else:
            failures += compare(config, args.out, args.tolerance)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
