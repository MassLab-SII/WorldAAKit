"""Public adapter declarations must work without starting a model or a simulator."""
import json

import pytest

from worldaakit.options import BENCHMARK_SCOPES, MODEL_SCOPES, describe


def _check_declarations(adapter, name, scopes):
    spec = adapter.spec()
    assert spec.id == name
    schema = adapter.option_schema()
    for key, option in schema.items():
        assert option.scope in scopes, (name, key, option.scope)
        if option.default is not None:
            option.validate(f"{name}.{key}", option.default)
    json.dumps(spec.to_dict(), allow_nan=False)
    json.dumps(describe(schema, include_common=True), allow_nan=False)
    if adapter.runtime is not None:
        json.dumps(adapter.runtime.to_dict(), allow_nan=False)
    return schema


def test_model_declarations(registry):
    for name in registry.model_ids():
        _check_declarations(registry.model(name), name, MODEL_SCOPES)


def test_benchmark_declarations(registry):
    for name in registry.benchmark_ids():
        adapter = registry.benchmark(name)
        schema = _check_declarations(adapter, name, BENCHMARK_SCOPES)
        limit = schema["limit"]
        assert (limit.type, limit.minimum, limit.scope) == (int, 1, "cases"), name
        assert adapter.test_options({"limit": "2"})["limit"] == 2, name
        for configure in (adapter, adapter.test_options):
            with pytest.raises(ValueError, match="limit"):
                configure({"limit": 0})


@pytest.mark.parametrize(("name", "key"), [
    ("physics-iq-original", "allow_partial"),
    ("physics-iq-verified", "allow_partial"),
    ("vbench2", "test_mode"),
    ("vbench2", "test_diversity"),
])
def test_boolean_flags_require_actual_booleans(registry, name, key):
    cls = registry.benchmark(name)
    for value in ("false", "flase", 0, 1, None):
        with pytest.raises(TypeError, match=key):
            cls({key: value})
    for value in (True, False):
        assert cls({key: value}).option(key) is value
