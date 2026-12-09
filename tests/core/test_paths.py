from __future__ import annotations

import os
import json
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from worldaakit import BenchmarkAdapter, ModelAdapter, Option, Runtime
from worldaakit.benchmarks.mock import MockBenchmark
from worldaakit.paths import configure, logical, process_environment, requirement, resolve
from worldaakit.registry import Registry
from worldaakit.suite import SuiteRunner, load_suite


class Rooted(BenchmarkAdapter):
    id = "rooted"
    protocol = "test.rooted"
    options = {"data": Option(path=True, default="$DATA/rooted"),
               "judge": Option(path=True, default="$MODELS/org/judge")}


class WeightReader(ModelAdapter):
    id = "weight-reader"
    protocol = "demo.echo"
    inputs = {"prompt": "core.text"}
    outputs = {"answer": "core.text"}
    options = {"checkpoint": Option(path=True, default="$MODELS/weight.txt")}
    runtime = Runtime(environment=sys.executable, assets=("{checkpoint}",))

    def predict(self, request):
        assert self.path("checkpoint").parent == Path(os.environ["WORLDAAKIT_MODELS"])
        return {"answer": self.path("checkpoint").read_text() + request.inputs["prompt"].data}


class PathsTest(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("WORLDAAKIT_DATA", "WORLDAAKIT_MODELS"):
            os.environ.pop(name, None)

    def test_defaults_resolve_below_roots_and_options_win(self):
        configure(data_root="/data", models_root="/weights")
        adapter = Rooted({"judge": "~/judge"})
        self.assertEqual(adapter.path("data"), Path("/data/rooted"))
        self.assertEqual(adapter.path("judge"), Path("~/judge").expanduser())

    def test_unset_roots_use_launch_directory(self):
        self.assertEqual(Rooted().path("data"), Path.cwd() / "worldaakit_data/rooted")
        self.assertEqual(resolve("$WORLDAAKIT_MODELS"), Path.cwd() / "worldaakit_models")
        self.assertEqual(process_environment()["WORLDAAKIT_DATA"], str(Path.cwd() / "worldaakit_data"))
        self.assertNotIn("WORLDAAKIT_DATA", os.environ)

    def test_dotenv_roots_follow_env_file_and_respect_shell_and_suite(self):
        from worldaakit.cli import load_env

        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / ".env"
            env.write_text("WORLDAAKIT_DATA=./data files\nWORLDAAKIT_MODELS=/unused\n")
            os.environ["WORLDAAKIT_MODELS"] = "/mounted/weights"
            load_env(str(env))
            self.assertEqual(resolve("${WORLDAAKIT_DATA}/q"), env.parent / "data files/q")
            self.assertEqual(resolve("$WORLDAAKIT_MODELS/model"), Path("/mounted/weights/model"))
            cfg = Path(tmp) / "nested/suite.yaml"
            cfg.parent.mkdir()
            cfg.write_text("data_root: ./suite-data\nmodels: [mock]\nbenchmarks: [mock]\n")
            suite = load_suite(cfg)
            from worldaakit.paths import PathRoots
            with PathRoots.capture(data_root=suite.data_root).activate():
                self.assertEqual(resolve("$WORLDAAKIT_DATA/q"), cfg.parent.resolve() / "suite-data/q")
                self.assertEqual(resolve("$DATA/q"), resolve("$WORLDAAKIT_DATA/q"))

    def test_optional_undeclared_path_is_none(self):
        self.assertIsNone(Rooted().path("other", required=False))
        with self.assertRaisesRegex(ValueError, "requires option 'other'"):
            Rooted().path("other")

    def test_suite_root_variable_respects_launch_directory_and_yaml_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp).resolve() / "suite.yaml"
            cfg.write_text("data_root: ${WORLDAAKIT_DATA:-./local}\n"
                           "models_root: $WORLDAAKIT_MODELS\nmodels: [mock]\nbenchmarks: [mock]\n")
            suite = load_suite(cfg)
            self.assertEqual(suite.data_root, cfg.parent / "local")
            self.assertEqual(suite.models_root, Path.cwd() / "worldaakit_models")
            os.environ["WORLDAAKIT_DATA"] = "./from-shell"
            self.assertEqual(load_suite(cfg).data_root, Path.cwd() / "from-shell")

    def test_logical_paths_survive_moving_roots(self):
        configure(data_root="/one")
        self.assertEqual(logical("/one/vbench2/data.jsonl"), "$DATA/vbench2/data.jsonl")
        self.assertEqual(logical("/elsewhere/x"), "/elsewhere/x")
        self.assertEqual(resolve("$DATA"), Path("/one"))

    def test_requirement_lists_default_roots(self):
        configure(models_root="/weights")
        (entry,) = requirement(Rooted()).values()
        self.assertEqual(entry["kind"], "core")
        self.assertIn("/weights/org/judge", entry["paths"])
        self.assertIn(str(Path.cwd() / "worldaakit_data/rooted"), entry["paths"])

    def test_suite_roots_resolve_relative_to_the_config_and_keep_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "suite.yaml"
            config.write_text(
                "name: rooted\ndata_root: ./data\nmodels: [mock]\n"
                "benchmarks:\n  - id: mock\n    options:\n      dataset: $DATA/mock.json\n"
            )
            suite = load_suite(config, registry=Registry.discover(strict=True))
            self.assertEqual(suite.data_root, (Path(directory) / "data").resolve())
            self.assertEqual(suite.runs[0].benchmark.options["dataset"], "$DATA/mock.json")

    def test_concurrent_suites_read_their_own_data_and_worker_weights(self):
        registry = Registry()
        registry.register_model(WeightReader, source="fixture")
        registry.register_benchmark(MockBenchmark, source="fixture")
        with tempfile.TemporaryDirectory() as directory:
            suites = []
            for label in ("a", "b"):
                root = Path(directory) / label
                root.mkdir()
                (root / "weight.txt").write_text(label)
                (root / "rows.json").write_text(json.dumps(
                    [{"id": label, "prompt": label, "answer": 2 * label}]))
                config = root / "suite.yaml"
                config.write_text("data_root: .\nmodels_root: .\nmodels: [weight-reader]\n"
                                  "benchmarks:\n  - id: mock\n    options: {dataset: $DATA/rows.json}\n")
                suites.append(SuiteRunner(load_suite(config), registry))
            configure(data_root="/ambient/data", models_root="/ambient/models")
            with ThreadPoolExecutor(max_workers=2) as pool:
                reports = list(pool.map(lambda suite: suite.run(), suites))
            for label, report in zip(("a", "b"), reports, strict=True):
                cell = report["cells"][0]
                self.assertEqual(cell["metrics"], {"exact_match": 1.0})
                records = Path(cell["run_dir"]) / "artifacts/predictions.jsonl"
                prediction = json.loads(records.read_text())
                self.assertEqual(prediction["case_id"], label)
                self.assertEqual(prediction["outputs"]["answer"]["data"], 2 * label)
            self.assertEqual(resolve("$DATA"), Path("/ambient/data"))
            self.assertEqual(resolve("$MODELS"), Path("/ambient/models"))


if __name__ == "__main__":
    unittest.main()
