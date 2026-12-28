"""The contract between a harness benchmark and a policy model, which never import each other."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from worldaakit.harness.benchmark import HarnessBenchmark, positive_int
from worldaakit.interaction import BoundModel
from worldaakit.protocols import Protocol
from worldaakit.suite import SuiteRunner, load_suite
from worldaakit._engine.invocation import target_name

EXTERNAL = Protocol("external-fixture-v1", kind="service")


class Harness(HarnessBenchmark):
    id = "harness-contract-fixture"
    protocol = EXTERNAL

    def task_definitions(self):
        return {"t-0": {"episodes": 1, "suite": "s", "seed": 3}}

    def materialize(self, context):
        return Path(context.work_dir)

    def execute_task(self, case, service, workspace, attempt_dir, context, timeout_seconds):
        type(self).seen = service
        (Path(attempt_dir) / "simulator_imports.json").write_text("{}")
        result = Path(attempt_dir) / "result.json"
        result.write_text(json.dumps({"episodes": 1}))
        return result

    def validate_result(self, path, case):
        return []

    def evaluate(self, cases, predictions, context):
        return {}


def external(spec):
    """A handle whose model's service endpoint returns ``spec``."""
    model = SimpleNamespace(service_spec=lambda: spec)
    return BoundModel(SimpleNamespace(model=model), endpoint=SimpleNamespace(id="policy", kind="service",
                                                                               constraints={}),
                      binding=SimpleNamespace(inputs={}, outputs={}), benchmark_spec=SimpleNamespace(inputs={}),
                      case=None, parameters={})


def test_a_service_spec_says_only_where_the_external_service_is():
    spec = {"endpoint": "https://api.example.test/v1", "served_model": "m", "api_key_env": "KEY"}
    assert external(spec).service() == spec
    with pytest.raises(ValueError, match="undeclared keys: argv, port"):
        external({**spec, "argv": ["serve.py"], "port": 1}).service()
    for url in (None, "file:///tmp/socket", "https://user:secret@api.example.test/v1"):
        with pytest.raises(ValueError, match="credential-free"):
            external({"endpoint": url}).service()


def test_the_harness_is_handed_the_service_and_records_it(tmp_path):
    benchmark = Harness()
    case = next(benchmark.cases(None))
    context = SimpleNamespace(parameters={}, work_dir=tmp_path, run_dir=tmp_path)
    spec = {"endpoint": "https://api.example.test/v1", "served_model": "m"}
    bundle = benchmark.rollout(case, external(spec), context)
    assert Harness.seen == spec
    attempt = Path(bundle.provenance["attempt"])
    assert json.loads((attempt / "service.json").read_text()) == {
        "ownership": "external", "endpoint": spec["endpoint"], "served_model": "m", "remote_weights_verified": False}
    assert not (attempt / "policy_imports.json").exists()  # nothing of the model runs here


def test_targets_are_module_level_functions():
    assert target_name(positive_int) == "worldaakit.harness.benchmark:positive_int"
    with pytest.raises(ValueError, match="bound method"):
        target_name(json.JSONDecoder().decode)
    with pytest.raises(ValueError, match="module-level"):
        target_name(lambda payload, context: None)


def test_a_policy_that_skips_the_protocol_schema_is_rejected_before_anything_starts(tmp_path):
    constrained = Protocol("constrained-fixture-v1", kind="service",
                           constraints={"type": "object", "required": ["state_dim"]})

    class Strict(Harness):
        id = "strict-harness-fixture"
        protocol = constrained

    class Model:  # e.g. declared with protocols.service("constrained-fixture-v1"), which checks nothing
        endpoint = SimpleNamespace(id="policy", kind="service", constraints={})

        def service(self):
            raise AssertionError("the harness must not be handed the service")

    benchmark = Strict()
    context = SimpleNamespace(parameters={}, work_dir=tmp_path, run_dir=tmp_path)
    with pytest.raises(ValueError, match="'state_dim' is a required property"):
        benchmark.rollout(next(benchmark.cases(None)), Model(), context)


@pytest.mark.parametrize(("name", "example", "total"), [
    ("libero", "pi05_libero_unified", 40),
    ("robotwin2", "pi05_robotwin2", 50),
    ("robodojo", "pi05_robodojo", 54),
])
def test_harness_limits_apply_to_tasks_and_preserve_episodes(registry, examples_root, name, example, total):
    path = examples_root / name / f"{example}.yaml"
    config = load_suite(path, registry=registry, test_mode=True)
    cell, = SuiteRunner(config, registry)._cells()
    bench = cell.benchmark
    definitions = bench.task_definitions()
    full = list(definitions)
    assert len(full) == total
    cases = list(bench.cases(None))
    assert [case.id for case in cases] == full[:8]
    assert all(case.metadata["episodes"] == definitions[case.id]["episodes"] for case in cases)
    bench.validate_case_ids(full[:8])
    with pytest.raises(ValueError, match="limit"):
        bench.validate_case_ids(full)
    one = type(bench)({"tasks": [full[2], full[0]], "limit": 1})
    assert [case.id for case in one.cases(None)] == [full[2]]
    for tasks in ([], ["invented"], [full[0], full[0]]):
        with pytest.raises(ValueError, match="tasks"):
            type(bench)({"tasks": tasks}).selected_tasks()
    with pytest.raises(ValueError, match="unknown tasks"):
        type(bench)({"tasks": [full[2], "typo"], "limit": 1}).selected_tasks()
