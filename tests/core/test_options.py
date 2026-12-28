"""Declared options: unknown names are rejected, scopes derive the cache identity."""
from __future__ import annotations

from pathlib import Path

import pytest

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


class Configured(Bench):
    options = {
        "format": Option(str, default="pixels", choices=("pixels", "normalized")),
        "count": Option(int, minimum=1, maximum=3),
        "weight": Option((int, float), minimum=0),
    }


def test_constraints_survive_scope_resolution_and_check_defaults_and_overrides():
    schema = Configured.option_schema()
    assert schema["format"].to_dict()["choices"] == ["pixels", "normalized"]
    assert schema["count"].to_dict()["maximum"] == 3
    assert schema["count"].scope == "cases"
    for count in (1, 3):
        Configured({"count": count, "format": "normalized"})


@pytest.mark.parametrize(("key", "value"), [
    ("count", 0), ("count", 4), ("format", "pixel"),
    ("weight", float("nan")), ("weight", float("inf")),
])
def test_invalid_override_names_the_option(key, value):
    with pytest.raises(ValueError, match=key):
        Configured({key: value})


@pytest.mark.parametrize(("kind", "kwargs", "error"), [
    (str, {"default": "pixel", "choices": ("pixels",)}, ValueError),
    (int, {"minimum": 1, "default": 0}, ValueError),
    (int, {"minimum": 3, "maximum": 1}, ValueError),
    (str, {"minimum": 1}, TypeError),
    (int, {"default": "x"}, TypeError),
    (None, {"scope": "identity"}, ValueError),
])
def test_invalid_declarations(kind, kwargs, error):
    with pytest.raises(error):
        Option(kind, **kwargs)


@pytest.mark.parametrize("configure", [Bench, Bench.test_options], ids=["normal", "test"])
@pytest.mark.parametrize("limit", [True, False, 1.5, "-1", "bad", ""])
def test_invalid_limit_types(configure, limit):
    with pytest.raises(TypeError, match="limit.*int"):
        configure({"limit": limit})


@pytest.mark.parametrize("configure", [Bench, Bench.test_options], ids=["normal", "test"])
@pytest.mark.parametrize("limit", [0, -1, "0"])
def test_nonpositive_limits(configure, limit):
    with pytest.raises(ValueError, match="limit.*>= 1"):
        configure({"limit": limit})


def test_limits_are_normalized_without_mutating_input():
    options = {"limit": "2"}
    assert Bench(options).option("limit") == 2
    assert Bench.test_options(options) == {"limit": 2}
    assert options == {"limit": "2"}
    assert Bench({"limit": None}).option("limit") is None


def test_unknown_options_are_rejected_with_the_declared_names():
    with pytest.raises(ValueError, match=r"options-base: unknown option\(s\) stpes; declared options: .*steps"):
        Base({"stpes": 1})
    Base({"steps": 10, "gpus": [0], "endpoint_url": "http://127.0.0.1:1"})


def test_required_options_reject_missing_and_null_values():
    class Required(Bench):
        options = {"data": Option(path=True, required=True)}

    for options in ({}, {"data": None}):
        with pytest.raises(ValueError, match="data.*required"):
            Required(options)
    Required({"data": "/data"})


def test_normalized_identity_excludes_injected_options():
    supplied = {"limit": "2", "gpu": 0}
    benchmark = Bench(supplied)
    benchmark.options["judge"] = "automatic"
    configured = explicit_options(benchmark, supplied)
    assert configured == {"limit": 2, "gpu": 0}
    assert identity_options(benchmark, configured) == {"limit": 2}


@pytest.mark.parametrize("steps", ["ten", True])
def test_declared_types_are_checked_and_bool_is_not_an_int(steps):
    with pytest.raises(TypeError, match="steps.*must be int"):
        Base({"steps": steps})


def test_scopes_resolve_per_kind_and_subclasses_override():
    schema = Derived.option_schema()
    assert schema["steps"].scope == "predict"
    assert schema["port"].scope == "runtime"
    assert schema["checkpoint"].default is None
    assert schema["extra"].type is str
    assert list(schema)[:len(COMMON_OPTIONS)] == list(COMMON_OPTIONS)
    bench = Bench.option_schema()
    assert (bench["data"].scope, bench["judge"].scope, bench["limit"].scope) == ("cases", "evaluate", "cases")

    class Wrong(ModelAdapter):
        id = "wrong"
        protocol = "test.options"
        outputs = {"answer": "core.text"}
        options = {"split": Option(scope="cases")}

    with pytest.raises(ValueError, match="scope 'cases'"):
        Wrong.option_schema()


def test_runtime_options_leave_the_identity_and_paths_resolve_defaults(monkeypatch, models_root):
    assert identity_options(Base, {"steps": 5, "port": 8000, "gpus": [1]}) == {"steps": 5}
    assert identity_options(Bench, {"judge": "/j", "port": 1, "data": "/d"}) == {"judge": "/j", "data": "/d"}
    monkeypatch.setenv("WORLDAAKIT_MODELS", "")
    assert Base({"checkpoint": "/weights"}).path("checkpoint").as_posix() == "/weights"
    assert Base().path("checkpoint") == Path.cwd() / "worldaakit_models/org/base"
    monkeypatch.setenv("WORLDAAKIT_MODELS", str(models_root))
    assert Base().path("checkpoint") == models_root / "org/base"


def test_remote_form_keeps_the_target_schema():
    remote = RemoteModel.of(Derived)
    driver = set(AsyncModelAdapter.option_schema())
    assert set(remote.option_schema()) - driver == {"steps", "checkpoint", "port", "extra"}
    with pytest.raises(ValueError, match="unknown option"):
        remote({"endpoint_url": "http://127.0.0.1:1", "nope": 1})
