"""Run one model's complete RBench evaluation using the existing suite stages."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path

from worldaakit.benchmarks._backends.rbench.official import GROUP_COUNTS
from worldaakit.io import read_json, write_json
from worldaakit.suite import SuiteRunner, load_suite


EXAMPLES = Path(__file__).resolve().parent


def run_full(config, *, setup=False, preflight=False, first_five_seconds=False):
    generation = load_suite(config)
    if len(generation.runs) != 1 or generation.runs[0].benchmark.id != "rbench-i2v":
        raise ValueError("select one model's rbench-i2v generation config")
    selected = generation.runs[0].benchmark.options
    if selected.get("limit") is not None or selected.get("groups") is not None:
        raise ValueError("full RBench needs all nine groups; remove limit and groups")
    if not selected.get("data"):
        raise ValueError("the generation config must set benchmark.options.data")
    required = ("RBENCH_JUDGE_MODEL", "RBENCH_VLM_ENV", "RBENCH_MOTION_CHECKPOINTS", "RBENCH_MOTION_ENV")
    missing = [key for key in required if not os.environ.get(key)]
    if missing:
        raise ValueError("set scoring environment variables before generation: " + ", ".join(missing))
    if first_five_seconds:
        from prepare_videos import preflight as video_preflight
        video_preflight()
    export = selected.get("export_name", "GeneratedVideo")
    output = Path(os.environ.get("RBENCH_SCORE_OUTPUT_DIR", generation.output_dir / "evaluation")).resolve()
    # Resolve all required judge/motion environment variables before generating any videos.
    os.environ.update(
        RBENCH_DATA=str(selected["data"]), RBENCH_EXPORT_NAME=export,
        RBENCH_SCORE_OUTPUT_DIR=str(output), RBENCH_VIDEOS=str(output / "pending-manifest.json"),
        RBENCH_QWEN_RESULTS=str(output / "pending-qwen"), RBENCH_MOTION_RESULTS=str(output / "pending-motion"),
    )
    scoring = load_suite(EXAMPLES / "rbench-scoring.yaml")
    combined = load_suite(EXAMPLES / "rbench-combined.yaml")

    def checked(runner, suite, action):
        report = getattr(runner, action)()
        if not report["success"]:
            raise RuntimeError(f"{suite.name}: {action} failed; {json.dumps(report, ensure_ascii=False)}")
        return report

    # doctor inspects requirements without opening the future recorded-video manifest.
    # Check both scoring environments before an expensive generation starts.
    if setup or preflight:
        for suite in (generation, scoring, combined):
            runner = SuiteRunner(suite)
            if setup:
                checked(runner, suite, "setup")
            if preflight:
                checked(runner, suite, "doctor")

    def execute(suite):
        return checked(SuiteRunner(suite), suite, "run")

    generated = execute(generation)
    directory = Path(generated["cells"][0]["run_dir"])
    manifest = directory / "official/rbench/manifest.json"
    rows = read_json(manifest)
    if (len(rows) != 650 or len({row["case_id"] for row in rows}) != 650
            or Counter(row["group"] for row in rows) != GROUP_COUNTS):
        raise ValueError(f"generation is incomplete; need 650 distinct videos in nine groups: {manifest}")
    if first_five_seconds:
        from prepare_videos import prepare
        manifest = prepare(manifest, output / "prepared-videos")
    os.environ["RBENCH_VIDEOS"] = str(manifest)
    scoring = load_suite(EXAMPLES / "rbench-scoring.yaml")
    # Preserve the generating config's prompt choice when replaying the same inputs.
    def prompt_setting(suite):
        return replace(suite, runs=tuple(replace(run, benchmark=replace(run.benchmark, options={
            **run.benchmark.options, "prompt_setting": selected.get("prompt_setting", "detailed"),
        })) for run in suite.runs))

    judged = execute(prompt_setting(scoring))
    paths = {cell["benchmark"]: str(Path(cell["run_dir"]) / "official/rbench") for cell in judged["cells"]}
    os.environ.update(RBENCH_QWEN_RESULTS=paths["rbench-qwen-local"],
                      RBENCH_MOTION_RESULTS=paths["rbench-motion-local"])
    combined = load_suite(EXAMPLES / "rbench-combined.yaml")
    aggregated = execute(prompt_setting(combined))
    result = {
        "success": True, "manifest": str(manifest),
        "qwen_results": paths["rbench-qwen-local"], "motion_results": paths["rbench-motion-local"],
        "run_dir": aggregated["cells"][0]["run_dir"], "metrics": aggregated["cells"][0]["metrics"],
    }
    write_json(output / "rbench-full.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="one model's full rbench-i2v YAML")
    parser.add_argument("--setup", action="store_true", help="prepare each stage's declared sources before running")
    parser.add_argument("--preflight", action="store_true", help="doctor each stage before running")
    parser.add_argument("--first-five-seconds", action="store_true",
                        help="keep five-second videos and prepare first five seconds of ten-second returns")
    args = parser.parse_args()
    try:
        result = run_full(args.config, setup=args.setup, preflight=args.preflight, first_five_seconds=args.first_five_seconds)
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"RBench stopped: {error}\nRerun the same command after fixing the error; suite caches are retained.\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
