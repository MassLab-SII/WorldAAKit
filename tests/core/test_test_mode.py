from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from worldaakit.cli import build_parser, main
from worldaakit.io import read_json, write_json
from worldaakit.registry import Registry
from worldaakit.suite import SuiteRunner, load_suite


class TestModeTest(unittest.TestCase):
    def test_all_generation_pairs_keep_first_minimum_eight_cases(self):
        registry = Registry.discover(strict=True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            (data / "first_images").mkdir(parents=True)
            config_path = root / "suite.json"
            for count in (3, 8, 10):
                write_json(
                    data / "worldmodelbench.json",
                    [
                        {
                            "domain": "physics",
                            "subdomain": "gravity",
                            "text_first_frame": f"frame {i}",
                            "text_instruction": f"prompt {i}",
                            "first_frame": f"first_images/{i}.png",
                        }
                        for i in range(count)
                    ],
                )
                write_json(
                    data / "prompts" / "phyground.json",
                    [
                        {"id_stem": str(i), "prompt": f"prompt {i}"}
                        for i in range(count)
                    ],
                )
                for i in range(count):
                    (data / "first_images" / f"{i}.png").write_bytes(b"fixture")
                pairs = (
                    ("wan2.2-ti2v-5b", "worldmodelbench-t2v", "t2v"),
                    ("wan2.2-ti2v-5b", "worldmodelbench-i2v", "i2v"),
                    ("wan2.2-ti2v-5b", "phyground", "i2v"),
                )
                write_json(
                    config_path,
                    {
                        "name": "fixtures",
                        "runs": [
                            {
                                "model": {"id": model, "endpoint": endpoint},
                                "benchmark": {"id": benchmark, "options": {
                                    "data": str(data), "expected_samples": count,
                                }},
                            }
                            for model, benchmark, endpoint in pairs
                        ],
                    },
                )
                normal = SuiteRunner(load_suite(config_path), registry)
                testing = SuiteRunner(load_suite(config_path, test_mode=True), registry)
                for full, limited in zip(
                    normal._cells(), testing._cells(), strict=True
                ):
                    with self.subTest(count=count, benchmark=full.benchmark_spec.id):
                        full_cases = tuple(full.benchmark.cases(None))
                        cases = tuple(limited.benchmark.cases(None))
                        self.assertEqual(len(full_cases), count)
                        self.assertEqual(cases, full_cases[:8])
                        self.assertNotEqual(
                            full.config_fingerprint, limited.config_fingerprint
                        )
                        # Test mode must not hide a truncated official dataset.
                        limited.benchmark.options["expected_samples"] = count + 1
                        with self.assertRaisesRegex(ValueError, "expected"):
                            tuple(limited.benchmark.cases(None))

    def test_limits_apply_to_explicit_pairs_and_matrix_without_changing_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "suite.json"
            for limit in (None, 2, 8, 20, "3"):
                benchmark = {"id": "mock", "options": {"limit": limit}}
                for shape in (
                    {"models": ["mock"], "benchmarks": [benchmark]},
                    {"runs": [{"model": "mock", "benchmark": benchmark}]},
                ):
                    with self.subTest(limit=limit, shape=tuple(shape)):
                        write_json(path, {"name": "limits", **shape})
                        before = path.read_bytes()
                        config = load_suite(path, test_mode=True)
                        self.assertEqual(
                            config.runs[0].benchmark.options["limit"],
                            min(int(limit), 8) if limit is not None else 8,
                        )
                        self.assertTrue(config.to_dict()["test_mode"])
                        self.assertEqual(config.name, "limits-test")
                        self.assertEqual(path.read_bytes(), before)
                        self.assertEqual(
                            load_suite(path).runs[0].benchmark.options["limit"], limit
                        )
                        self.assertNotIn("test_mode", load_suite(path).to_dict())
            for limit, error in (
                (0, ValueError), (-1, ValueError),
                (True, TypeError), (1.5, TypeError), ("bad", TypeError), ("", TypeError),
            ):
                with self.subTest(invalid_limit=limit):
                    write_json(
                        path,
                        {
                            "models": ["mock"],
                            "benchmarks": [{"id": "mock", "options": {"limit": limit}}],
                        },
                    )
                    with self.assertRaisesRegex(error, "limit"):
                        load_suite(path, test_mode=True)

    def test_cli_runs_subset_and_full_with_separate_cache_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(
                root / "samples.json",
                [{"id": str(i), "prompt": str(i), "answer": str(i)} for i in range(10)],
            )
            config_path = root / "suite.json"
            write_json(
                config_path,
                {
                    "name": "debug",
                    "output_dir": "results",
                    "models": ["mock"],
                    "benchmarks": [
                        {"id": "mock", "options": {"dataset": "./samples.json"}}
                    ],
                },
            )
            for flags, count, cached in (
                (["--test"], 8, False),
                ([], 10, False),
                (["--test"], 8, True),
                (["--test", "--no-cache"], 8, False),
            ):
                with self.subTest(flags=flags, cached=cached):
                    output = io.StringIO()
                    with redirect_stdout(output), redirect_stderr(io.StringIO()):
                        self.assertEqual(
                            main(
                                ["suite", "run", "--config", str(config_path), *flags]
                            ),
                            0,
                        )
                    summary = json.loads(output.getvalue())
                    cell = summary["cells"][0]
                    run_dir = Path(cell["run_dir"])
                    scorecard = read_json(run_dir / "scorecard.json")
                    self.assertEqual(scorecard["cases"], count)
                    self.assertEqual(scorecard["predictions"], count)
                    self.assertEqual(cell["metrics"], {"exact_match": 1.0})
                    self.assertEqual(
                        {stage["status"] for stage in cell["stages"].values()},
                        {"cached" if cached else "completed"},
                    )
                    saved = read_json(run_dir.parent.parent / "config.json")["config"]
                    self.assertEqual(saved.get("test_mode", False), bool(flags))
                    self.assertEqual(summary.get("test_mode", False), bool(flags))
                    if flags:
                        self.assertIn("-test-", run_dir.parent.parent.name)
                        self.assertEqual(
                            saved["runs"][0]["benchmark"]["options"]["limit"], 8
                        )

    def test_suite_maintenance_commands_accept_test_mode(self):
        parser = build_parser()
        for action in ("plan", "setup", "doctor", "run"):
            self.assertTrue(
                parser.parse_args(
                    ["suite", action, "--config", "suite.yaml", "--test"]
                ).test
            )

    def test_launcher_forwards_switch_and_cache_option(self):
        script = (
            Path(__file__).resolve().parents[2]
            / "examples"
            / "suites"
            / "run_generation_benchmarks.sh"
        )
        with tempfile.TemporaryDirectory() as directory:
            # Capture argv without launching Conda, Python, models, or judges.
            stub = Path(directory) / "conda"
            stub.write_text(
                "#!/usr/bin/env bash\nprintf '%s\\n' \"$@\"\n", encoding="utf-8"
            )
            stub.chmod(0o755)
            for mode, reuse in (("0", "1"), ("1", "1"), ("1", "0"), ("bad", "1")):
                with self.subTest(mode=mode, reuse=reuse):
                    result = subprocess.run(
                        ["bash", str(script)],
                        env={
                            **os.environ,
                            **dict.fromkeys(
                                (
                                    "VILA_WMB_JUDGE",
                                    "WAN22_CHECKPOINT",
                                    "QWEN35_9B_CHECKPOINT",
                                    "PHYJUDGE_9B_LORA",
                                ),
                                "/fixture/unused",
                            ),
                            "PATH": directory + os.pathsep + os.environ["PATH"],
                            "TEST_MODE": mode,
                            "REUSE_RESULTS": reuse,
                        },
                        text=True,
                        capture_output=True,
                        check=False,
                    )
                    if mode == "bad":
                        self.assertEqual(result.returncode, 2)
                        self.assertIn("TEST_MODE must be 0 or 1", result.stderr)
                        self.assertFalse(result.stdout)
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr)
                        arguments = result.stdout.splitlines()
                        self.assertEqual("--test" in arguments, mode == "1")
                        self.assertEqual("--no-cache" in arguments, reuse == "0")
                        self.assertIn("worldaakit", arguments)


if __name__ == "__main__":
    unittest.main()
