from __future__ import annotations

import tempfile
import unittest
import os
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yaml

from worldaakit.cli import main, unset_variable
from worldaakit.registry import Registry
from worldaakit.suite import SuiteRunner, load_suite


class SuiteTest(unittest.TestCase):
    def test_yaml_and_cli_roots_apply_before_nested_variable_expansion(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "WORLDAAKIT_DATA": "/ambient/data", "WORLDAAKIT_MODELS": "/ambient/models",
        }):
            root = Path(directory).resolve()
            config = root / "suite.yaml"
            config.write_text(yaml.safe_dump({
                "data_root": "./yaml-data", "models_root": "./yaml-models",
                "output_dir": "${WORLDAAKIT_DATA}/out",
                "models": [{"id": "mock", "options": {"prefix": "$WORLDAAKIT_MODELS/weights"}}],
                "benchmarks": [{"id": "mock", "options": {"dataset": "${WORLDAAKIT_DATA}/rows.json"}}],
            }))
            loaded = load_suite(config)
            self.assertEqual(loaded.output_dir, root / "yaml-data/out")
            self.assertEqual(loaded.runs[0].benchmark.options["dataset"], str(root / "yaml-data/rows.json"))
            self.assertEqual(loaded.runs[0].model.options["prefix"], str(root / "yaml-models/weights"))
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["suite", "plan", "--config", str(config),
                                       "--data-root", str(root / "cli-data")]), 0)
                self.assertTrue(Path(json.loads(output.getvalue())["cells"][0]["run_dir"])
                                .is_relative_to(root / "cli-data/out"))
            self.assertEqual(os.environ["WORLDAAKIT_DATA"], "/ambient/data")

    def test_ambiguous_and_misspelled_settings_are_rejected_at_their_location(self):
        pair = {"model": "mock", "benchmark": "mock"}
        invalid = [
            ({"runs": [pair], "ouput_dir": "ignored"}, "suite.ouput_dir"),
            ({"models": "mock", "benchmarks": ["mock"]}, "suite.models"),
            ({"models": ["mock"], "benchmarks": ["mock"], "runs": [pair]}, "conflicts"),
            *[({"runs": [{**pair, key: "unused"}]}, f"runs[0].{key}")
              for key in ("model_options", "benchmark_options", "endpoint", "protocol", "parameters", "display_name")],
            ({"runs": [{**pair, "model": {"id": "mock", "options": []}}]}, "runs[0].model.options"),
            ({"runs": [{**pair, "paramters": {"seed": 7}}]}, "runs[0].paramters"),
            ({"runs": [{"model": "mock"}]}, "runs[0].benchmark"),
            ({"runs": [pair], "test_mode": True}, "--test"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "suite.yaml"
            for value, location in invalid:
                with self.subTest(value=value):
                    config.write_text(yaml.safe_dump(value))
                    with self.assertRaises((ValueError, TypeError)) as error:
                        load_suite(config)
                    self.assertIn(location, str(error.exception))
            config.write_text("models: [mock]\nbenchmarks: [mock]\nmodels: [other]\n")
            with self.assertRaisesRegex(ValueError, "duplicate suite field 'models'"):
                load_suite(config)
            config.write_text("defaults: &options {limit: 2}\nmodels: [mock]\nbenchmarks:\n"
                              "  - id: mock\n    options: {<<: *options, limit: 1}\n")
            self.assertEqual(load_suite(config).runs[0].benchmark.options, {"limit": 1})

    def test_all_skipped_and_mixed_suites_report_coverage_and_cli_status(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "suite.yaml"
            for benches, code, completed in [(["vbench2"], 1, 0), (["vbench2", "mock"], 0, 1)]:
                with self.subTest(benches=benches):
                    config.write_text(yaml.safe_dump({"models": ["mock"], "benchmarks": benches}))
                    output = io.StringIO()
                    with redirect_stdout(output):
                        self.assertEqual(main(["suite", "run", "--config", str(config)]), code)
                    result = json.loads(output.getvalue())
                    self.assertEqual(result["status"], "completed" if completed else "not_applicable")
                    self.assertEqual(result["summary"], {"total": len(benches), "applicable": completed,
                                                         "skipped": 1, "completed": completed, "failed": 0})
                    self.assertEqual(result["success"], bool(completed))

    def test_matrix_skips_unbound_routes_before_validating_chat_options(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "matrix.yaml"
            config.write_text(yaml.safe_dump({
                "models": ["mock", {"id": "openai-chat", "options": {"model": "fixture"}}],
                "benchmarks": [
                    {"id": "robodojo", "options": {"roboprobe_source": "/reference"}},
                    {"id": "libero", "options": {"max_calls": 5}},
                ],
            }))
            cells = list(SuiteRunner(load_suite(config))._cells())
            self.assertEqual([cell.match.status for cell in cells], ["not_applicable"] * 2 + ["runnable"] * 2)
            for cell in cells[:2]:
                self.assertIsNone(cell.model)
                self.assertIsNone(cell.benchmark)
            for cell in cells[2:]:
                self.assertEqual(cell.benchmark.bound_protocol, "chat")

    def test_a_missing_file_named_by_an_unset_variable_points_at_the_variable(self):
        missing = FileNotFoundError(2, "No such file or directory", "/work/${WEK_TEST_UNSET}/manifest.json")
        with patch.dict(os.environ, {"WEK_TEST_UNSET": ""}):
            os.environ.pop("WEK_TEST_UNSET")
            self.assertEqual(unset_variable(missing), "WEK_TEST_UNSET")
            self.assertIsNone(unset_variable(FileNotFoundError(2, "No such file", "/work/manifest.json")))
            self.assertIsNone(unset_variable(ValueError("/work/${WEK_TEST_UNSET}")))
            with patch("worldaakit.cli.load_suite", side_effect=missing), \
                    patch("sys.stderr", new_callable=io.StringIO) as stderr:
                self.assertEqual(main(["suite", "plan", "--config", "suite.yaml"]), 2)
            self.assertIn("the path names ${WEK_TEST_UNSET}, which is not set", stderr.getvalue())
        with patch.dict(os.environ, {"WEK_TEST_UNSET": "/set"}):
            self.assertIsNone(unset_variable(missing))

    def test_environment_defaults_in_explicit_runs_and_matrices(self):
        for layout in ("runs", "matrix"):
            for environment, expected in (({}, "vbench2"), ({"WEK_ENV": ""}, "vbench2"),
                                          ({"WEK_ENV": "custom-env"}, "custom-env"),
                                          ({"WEK_ENV": "0"}, "0")):
                with self.subTest(layout=layout, environment=environment), \
                        tempfile.TemporaryDirectory() as directory, \
                        patch.dict(os.environ, environment, clear=True):
                    config = Path(directory) / "suite.yaml"
                    model = {"id": "${WEK_MODEL:-mock}", "options": {
                        "environment": "${WEK_ENV:-vbench2}",
                        "nested": ["${WEK_ENV:-vbench2}", {"gpu": "${WEK_GPU:-0}"}],
                        "combined": "${WEK_ENV:-vbench2}:${WEK_EMPTY:-}",
                        "unset": "${WEK_UNSET}",
                    }}
                    value = ({"runs": [{"model": model, "benchmark": "${WEK_BENCHMARK:-mock}"}]}
                             if layout == "runs" else {"models": [model], "benchmarks": ["${WEK_BENCHMARK:-mock}"]})
                    config.write_text(yaml.safe_dump(value))
                    loaded = load_suite(config)
                    self.assertEqual(loaded.runs[0].model.id, "mock")
                    self.assertEqual(loaded.runs[0].benchmark.id, "mock")
                    options = loaded.runs[0].model.options
                    self.assertEqual(options["environment"], expected)
                    self.assertEqual(options["nested"], [expected, {"gpu": "0"}])
                    self.assertEqual(options["combined"], expected + ":")
                    self.assertEqual(options["unset"], "${WEK_UNSET}")

    def test_environment_defaults_resolve_directories_and_role_options(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            root = Path(directory)
            config = root / "suite.yaml"
            config.write_text(yaml.safe_dump({
                "output_dir": "${WEK_OUTPUT:-./outputs}",
                "data_root": "${WEK_DATA:-../data}",
                "models_root": "${WEK_MODELS:-./weights}",
                "models": ["mock"],
                "benchmarks": [{"id": "phyground", "options": {"judge": {"model": "mock", "options": {
                    "environment": "${WEK_JUDGE:-judge-env}",
                    "checkpoint": "${WEK_CHECKPOINT:-../weights/judge}",
                    "logical": "$WORLDAAKIT_MODELS/judge", "dataset": "$WORLDAAKIT_DATA/examples.json",
                }}}}],
            }))
            loaded = load_suite(config)
            self.assertEqual(loaded.output_dir, (root / "outputs").resolve())
            self.assertEqual(loaded.data_root, (root / "../data").resolve())
            self.assertEqual(loaded.models_root, (root / "weights").resolve())
            options = loaded.runs[0].benchmark.options["judge"]["options"]
            self.assertEqual(options["environment"], "judge-env")
            self.assertEqual(options["checkpoint"], str((root / "../weights/judge").resolve()))
            self.assertEqual(options["logical"], str(loaded.models_root / "judge"))
            self.assertEqual(options["dataset"], str(loaded.data_root / "examples.json"))

    def test_environment_values_are_not_expanded_again(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "WEK_VALUE": "$WEK_OTHER/${WEK_OTHER}", "WEK_OTHER": "must-not-expand",
            "WEK_EMPTY": "",
        }, clear=True):
            config = Path(directory) / "suite.yaml"
            config.write_text(yaml.safe_dump({"runs": [{
                "benchmark": "mock", "model": {"id": "mock", "options": {
                    "bare": "$WEK_VALUE", "braced": "${WEK_VALUE}",
                    "default": "${WEK_VALUE:-fallback}", "empty": "${WEK_EMPTY}",
                    "literal": "$(printf unsafe)",
                }},
            }]}))
            options = load_suite(config).runs[0].model.options
            for key in ("bare", "braced", "default"):
                self.assertEqual(options[key], "$WEK_OTHER/${WEK_OTHER}")
            self.assertEqual(options["empty"], "")
            self.assertEqual(options["literal"], "$(printf unsafe)")

    def test_blocked_cell_does_not_pass_preflight(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "suite.yaml"
            config.write_text("name: blocked\nmodels: [mock]\nbenchmarks: [mock]\n")
            suite = SuiteRunner(load_suite(config))
            result = suite._write("doctor", [{"status": "blocked", "ok": False}])
            self.assertFalse(result["success"])

    def test_simple_suite_config_runs_a_matrix(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "suite.yaml"
            config.write_text(
                "\n".join(
                    (
                        "name: smoke",
                        "output_dir: results",
                        "models:",
                        "  - mock",
                        "benchmarks:",
                        "  - mock",
                    )
                ),
                encoding="utf-8",
            )
            suite = SuiteRunner(load_suite(config), Registry.discover(strict=True))
            self.assertTrue(suite.setup()["success"])
            result = suite.run()
            self.assertTrue(result["success"])
            self.assertEqual(result["cells"][0]["metrics"], {"exact_match": 1.0})
            self.assertTrue((suite.run_dir / "run.json").is_file())

    def test_runs_select_only_explicit_pairs_and_expand_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "suite.yaml"
            config.write_text(
                "\n".join(
                    (
                        "name: explicit",
                        "output_dir: results",
                        "runs:",
                        "  - model:",
                        "      id: mock",
                        "      options: {prefix: test-}",
                        "    benchmark:",
                        "      id: mock",
                        "      options: {dataset: ./samples.json}",
                    )
                ),
                encoding="utf-8",
            )
            loaded = load_suite(config)
            self.assertEqual(len(loaded.runs), 1)
            self.assertEqual(loaded.runs[0].model.options["prefix"], "test-")
            self.assertEqual(
                loaded.runs[0].benchmark.options["dataset"],
                str((root / "samples.json").resolve()),
            )

    def test_cli_exposes_only_the_single_architecture(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(main(["catalog", "list"]), 0)
            self.assertEqual(
                main(
                    [
                        "setup",
                        "--model",
                        "mock",
                        "--benchmark",
                        "mock",
                        "--output-dir",
                        directory,
                    ]
                ),
                0,
            )

            self.assertEqual(
                main(
                    [
                        "run",
                        "--model",
                        "mock",
                        "--benchmark",
                        "mock",
                        "--output-dir",
                        directory,
                    ]
                ),
                0,
            )

    def test_json_catalog_filters_kinds_and_keeps_discovery_issues(self):
        for selected, omitted in (("models", "benchmarks"), ("benchmarks", "models")):
            with self.subTest(selected=selected), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["catalog", "list", "--json", "--kind", selected]), 0)
                catalog = json.loads(output.getvalue())
                self.assertIn("mock", {item["id"] for item in catalog[selected]})
                self.assertEqual(catalog[omitted], [])
                self.assertIn("issues", catalog)

    def test_successful_preflight_prints_one_json_result(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "suite.yaml"
            config.write_text("models: [mock]\nbenchmarks: [mock]\n")
            for arguments in (["suite", "run", "--config", str(config)], [
                "run", "--model", "mock", "--benchmark", "mock", "--output-dir", directory,
            ]):
                with self.subTest(arguments=arguments), redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(main([*arguments, "--preflight"]), 0)
                    self.assertTrue(json.loads(output.getvalue())["success"])


if __name__ == "__main__":
    unittest.main()
