"""Declared options: unknown names are rejected, scopes derive the cache identity."""
from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

from worldaakit import AsyncModelAdapter, BenchmarkAdapter, ModelAdapter, Option
from worldaakit._engine.cache import identity_options
from worldaakit.api.remote import RemoteModel
from worldaakit.options import COMMON_OPTIONS


class Base(ModelAdapter):
    id = "options-base"
    version = "1"
    protocol = "test.options"
    inputs = {"prompt": "core.text"}
    outputs = {"answer": "core.text"}
    options = {"steps": Option(int, default=50), "checkpoint": Option(path=True, default="$MODELS/org/base"),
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
    options = {"data": Option(path=True, default="$DATA/bench"), "judge": Option(scope="evaluate"),
               "port": Option(scope="runtime")}


class OptionsTest(unittest.TestCase):
    def test_unknown_options_are_rejected_with_the_declared_names(self):
        with self.assertRaisesRegex(ValueError, r"options-base: unknown option\(s\) stpes; declared options: .*steps"):
            Base({"stpes": 1})
        Base({"steps": 10, "gpus": [0], "endpoint_url": "http://127.0.0.1:1"})   # common options are implicit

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
