"""Declared options: unknown names are rejected, scopes derive the cache identity."""
from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

from worldaakit import AsyncModelAdapter, BenchmarkAdapter, ModelAdapter, Option
from worldaakit._engine.cache import explicit_options, identity_options
from worldaakit.api.remote import RemoteModel
from worldaakit.options import COMMON_OPTIONS


class Base(ModelAdapter):
    id = "options-base"
    version = "1"
    protocol = "test.options"
    inputs = {"prompt": "core.text"}
    outputs = {"answer": "core.text"}
    options = {"steps": Option(int, default=50), "checkpoint": Option(path=True, default="$WORLDAAKIT_MODELS/org/base"),
               "port": Option(scope="runtime")}


class Derived(Base):
    id = "options-derived"
    options = {"checkpoint": Option(path=True), "extra": Option(str)}


class Bench(BenchmarkAdapter):
    id = "options-bench"
    version = "1"
    protocol = "test.options"
    inputs = {"prompt": "core.text"}
    outputs = {"answer": "core.text"}
    options = {"data": Option(path=True, default="$WORLDAAKIT_DATA/bench"), "judge": Option(scope="evaluate"),
               "port": Option(scope="runtime")}


class OptionsTest(unittest.TestCase):
    def test_constraints_survive_scope_resolution_and_check_defaults_and_overrides(self):
        class Configured(Bench):
            options = {
                "format": Option(str, default="pixels", choices=("pixels", "normalized")),
                "count": Option(int, minimum=1, maximum=3),
                "weight": Option((int, float), minimum=0),
            }

        schema = Configured.option_schema()
        self.assertEqual(schema["format"].to_dict()["choices"], ["pixels", "normalized"])
        self.assertEqual(schema["count"].to_dict()["maximum"], 3)
        self.assertEqual(schema["count"].scope, "cases")
        for count in (1, 3):
            Configured({"count": count, "format": "normalized"})
        for options in ({"count": 0}, {"count": 4}, {"format": "pixel"},
                        {"weight": float("nan")}, {"weight": float("inf")}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, next(iter(options))):
                Configured(options)
        with self.assertRaises(ValueError):
            Option(str, default="pixel", choices=("pixels",))
        with self.assertRaises(ValueError):
            Option(int, minimum=1, default=0)
        with self.assertRaises(ValueError):
            Option(int, minimum=3, maximum=1)
        with self.assertRaises(TypeError):
            Option(str, minimum=1)

    def test_limit_is_a_positive_integer_in_normal_and_test_runs(self):
        for configure in (Bench, Bench.test_options):
            for limit in (True, False, 1.5, "-1", "bad", ""):
                with self.subTest(limit=limit, configure=configure), self.assertRaisesRegex(TypeError, "limit.*int"):
                    configure({"limit": limit})
            for limit in (0, -1, "0"):
                with self.subTest(limit=limit, configure=configure), self.assertRaisesRegex(ValueError, "limit.*>= 1"):
                    configure({"limit": limit})
        options = {"limit": "2"}
        self.assertEqual(Bench(options).option("limit"), 2)
        self.assertEqual(Bench.test_options(options), {"limit": 2})
        self.assertEqual(options, {"limit": "2"})
        self.assertIsNone(Bench({"limit": None}).option("limit"))

    def test_unknown_options_are_rejected_with_the_declared_names(self):
        with self.assertRaisesRegex(ValueError, r"options-base: unknown option\(s\) stpes; declared options: .*steps"):
            Base({"stpes": 1})
        Base({"steps": 10, "gpus": [0], "endpoint_url": "http://127.0.0.1:1"})   # common options are implicit

    def test_required_options_reject_missing_and_null_values(self):
        class Required(Bench):
            options = {"data": Option(path=True, required=True)}

        for options in ({}, {"data": None}):
            with self.assertRaisesRegex(ValueError, "data.*required"):
                Required(options)
        Required({"data": "/data"})

    def test_normalized_identity_excludes_injected_options(self):
        supplied = {"limit": "2", "gpu": 0}
        benchmark = Bench(supplied)
        benchmark.options["judge"] = "automatic"
        configured = explicit_options(benchmark, supplied)
        self.assertEqual(configured, {"limit": 2, "gpu": 0})
        self.assertEqual(identity_options(benchmark, configured), {"limit": 2})

    def test_declared_types_are_checked_and_bool_is_not_an_int(self):
        with self.assertRaisesRegex(TypeError, "steps.*must be int"):
            Base({"steps": "ten"})
        with self.assertRaisesRegex(TypeError, "steps.*must be int"):
            Base({"steps": True})
        with self.assertRaises(ValueError):
            Option(scope="identity")
        with self.assertRaises(TypeError):
            Option(int, default="x")

    def test_scopes_resolve_per_kind_and_subclasses_override(self):
        schema = Derived.option_schema()
        self.assertEqual(schema["steps"].scope, "predict")
        self.assertEqual(schema["port"].scope, "runtime")
        self.assertIsNone(schema["checkpoint"].default)           # overridden without a default
        self.assertEqual(schema["extra"].type, str)
        self.assertEqual(list(schema)[: len(COMMON_OPTIONS)], list(COMMON_OPTIONS))
        bench = Bench.option_schema()
        self.assertEqual((bench["data"].scope, bench["judge"].scope, bench["limit"].scope), ("cases", "evaluate", "cases"))
        with self.assertRaisesRegex(ValueError, "scope 'cases'"):
            class Wrong(ModelAdapter):
                id = "wrong"
                protocol = "test.options"
                outputs = {"answer": "core.text"}
                options = {"split": Option(scope="cases")}
            Wrong.option_schema()

    @patch.dict("os.environ", {"WORLDAAKIT_MODELS": ""})
    def test_runtime_options_leave_the_identity_and_paths_resolve_defaults(self):
        self.assertEqual(identity_options(Base, {"steps": 5, "port": 8000, "gpus": [1]}), {"steps": 5})
        self.assertEqual(identity_options(Bench, {"judge": "/j", "port": 1, "data": "/d"}), {"judge": "/j", "data": "/d"})
        self.assertEqual(Base({"checkpoint": "/weights"}).path("checkpoint").as_posix(), "/weights")
        self.assertEqual(Base().path("checkpoint"), Path.cwd() / "worldaakit_models/org/base")

    def test_remote_form_keeps_the_target_schema(self):
        remote = RemoteModel.of(Derived)
        driver = set(AsyncModelAdapter.option_schema())            # a remote model runs through the async driver
        self.assertEqual(set(remote.option_schema()) - driver, {"steps", "checkpoint", "port", "extra"})
        with self.assertRaisesRegex(ValueError, "unknown option"):
            remote({"endpoint_url": "http://127.0.0.1:1", "nope": 1})


if __name__ == "__main__":
    unittest.main()
