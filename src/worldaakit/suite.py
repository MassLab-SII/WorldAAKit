from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import yaml

from .adapter import BenchmarkAdapter
from ._engine.cache import dated_directory
from .io import slugify, stable_hash, write_json
from .paths import LEGACY_ROOTS, PathRoots, expand_environment
from ._engine.progress import progress
from .registry import Registry, default_registry
from .runner import EvaluationRunner

TEST_SAMPLE_LIMIT = 8


class _SuiteLoader(yaml.SafeLoader):
    def compose_mapping_node(self, anchor):
        # Check the explicit fields before PyYAML expands << aliases (overriding an anchor is valid).
        node = super().compose_mapping_node(anchor)
        keys = set()
        for key, _ in node.value:
            if isinstance(key, yaml.ScalarNode):
                field = key.tag, key.value
                if field in keys:
                    raise ValueError(f"duplicate suite field {key.value!r} at {key.start_mark}")
                keys.add(field)
        return node


@dataclass(frozen=True)
class SuiteModel:
    id: str
    options: Mapping[str, Any] = field(default_factory=dict)
    parameters: Mapping[str, Any] = field(default_factory=dict)
    endpoint: str | None = None
    protocol: str | None = None
    display_name: str | None = None


@dataclass(frozen=True)
class SuiteBenchmark:
    id: str
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SuiteRun:
    model: SuiteModel
    benchmark: SuiteBenchmark


@dataclass(frozen=True)
class SuiteConfig:
    name: str
    runs: tuple[SuiteRun, ...]
    output_dir: Path
    test_mode: bool = False
    data_root: Path | None = None
    models_root: Path | None = None

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.runs:
            raise ValueError("suite requires a name and at least one run")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            **({"test_mode": True} if self.test_mode else {}),
            **{key: str(value) for key, value in (("data_root", self.data_root),
               ("models_root", self.models_root)) if value is not None},
            "runs": [
                {
                    "model": {
                        "id": item.model.id,
                        "options": dict(item.model.options),
                        "parameters": dict(item.model.parameters),
                        **{key: getattr(item.model, key) for key in ("endpoint", "protocol", "display_name")
                           if getattr(item.model, key)},
                    },
                    "benchmark": {
                        "id": item.benchmark.id,
                        "options": dict(item.benchmark.options),
                    },
                }
                for item in self.runs
            ],
            "output_dir": str(self.output_dir),
        }


def _resolve_relative(value: Any, base: Path) -> Any:
    if isinstance(value, str):
        if value.split("/", 1)[0] in LEGACY_ROOTS:
            return value  # resolved against the data/model root when the path is used
        expanded = expand_environment(value)
        if expanded.startswith(("./", "../")):
            return str((base / expanded).resolve())
        return expanded
    if isinstance(value, Mapping):
        return {key: _resolve_relative(item, base) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_relative(item, base) for item in value]
    return value


def _check_keys(value: Mapping, allowed, location: str) -> None:
    for key in value:
        if key not in allowed:
            raise ValueError(f"unknown suite field {location}.{key}; expected one of {', '.join(sorted(allowed))}")


def _entry(value: Any, expected: type, base: Path, location: str):
    if isinstance(value, str):
        value = {"id": value}
    if not isinstance(value, Mapping):
        raise TypeError(f"{location} must be an adapter id or mapping")
    _check_keys(value, {item.name for item in fields(expected)}, location)
    data = _resolve_relative(dict(value), base)
    if not isinstance(data.get("id"), str) or not data["id"].strip():
        raise ValueError(f"{location}.id must be a non-empty string")
    for key in ("options", "parameters"):
        if key in data and not isinstance(data[key], Mapping):
            raise TypeError(f"{location}.{key} must be a mapping")
    for key in ("endpoint", "protocol", "display_name"):
        if data.get(key) is not None and (not isinstance(data[key], str) or not data[key].strip()):
            raise ValueError(f"{location}.{key} must be a non-empty string")
    return expected(**data)


def _entries(value: Mapping, key: str) -> list:
    items = value.get(key)
    if not isinstance(items, list) or not items:
        raise ValueError(f"suite.{key} must be a non-empty list")
    return items


def _explicit_run(item, base: Path, index: int) -> SuiteRun:
    location = f"runs[{index}]"
    if not isinstance(item, Mapping):
        raise TypeError(f"{location} must be a mapping")
    _check_keys(item, {"model", "benchmark", "endpoint", "protocol", "display_name", "parameters", "model_options", "benchmark_options"}, location)

    def side(key, expected, legacy):
        value = item.get(key)
        flat = {target: item[source] for source, target in legacy.items() if source in item}
        if isinstance(value, str):
            value = {"id": value, **flat}
        elif flat:
            source = next(source for source in legacy if source in item)
            raise ValueError(f"{location}.{source} requires a string {key}; "
                             f"for a mapping use {location}.{key}.{legacy[source]}")
        return _entry(value, expected, base, f"{location}.{key}")

    return SuiteRun(
        side("model", SuiteModel, {"model_options": "options", "parameters": "parameters", "endpoint": "endpoint", "protocol": "protocol", "display_name": "display_name"}),
        side("benchmark", SuiteBenchmark, {"benchmark_options": "options"}),
    )


def _suite_runs(value, base: Path) -> list[SuiteRun]:
    if "runs" in value:
        if "models" in value or "benchmarks" in value:
            raise ValueError("suite.runs conflicts with the models × benchmarks matrix; choose one layout")
        return [_explicit_run(item, base, i) for i, item in enumerate(_entries(value, "runs"))]
    models = [_entry(item, SuiteModel, base, f"models[{i}]") for i, item in enumerate(_entries(value, "models"))]
    benchmarks = [_entry(item, SuiteBenchmark, base, f"benchmarks[{i}]")
                  for i, item in enumerate(_entries(value, "benchmarks"))]
    return [SuiteRun(model, benchmark) for model in models for benchmark in benchmarks]


def load_suite(
    path: str | Path, *, test_mode: bool = False, registry: Registry | None = None,
    data_root: str | Path | None = None, models_root: str | Path | None = None,
) -> SuiteConfig:
    source = Path(path).expanduser().resolve()
    with source.open("r", encoding="utf-8") as handle:
        value = yaml.load(handle, Loader=_SuiteLoader)
    if not isinstance(value, Mapping):
        raise TypeError("suite config must be a mapping")
    if "test_mode" in value:
        raise ValueError("suite.test_mode is a result field; use --test to select a test subset")
    _check_keys(value, {"name", "output_dir", "data_root", "models_root", "runs", "models",
                        "benchmarks", "defaults"}, "suite")
    # Examples use defaults as a namespace for YAML anchors; only explicit merges apply them.
    if "defaults" in value and not isinstance(value["defaults"], Mapping):
        raise TypeError("suite.defaults must be a mapping for YAML anchors")

    def directory(raw):
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("suite directories must be non-empty paths")
        path = Path(expand_environment(raw)).expanduser()
        return path if path.is_absolute() else (source.parent / path).resolve()

    roots = {}
    for key, override in (("data_root", data_root), ("models_root", models_root)):
        if override is not None:
            roots[key] = Path(override).expanduser().absolute()
        elif value.get(key) is not None:
            roots[key] = directory(value[key])
    selected = PathRoots.capture(**roots)
    with selected.activate():
        output = directory(value.get("output_dir", "outputs"))
        runs = _suite_runs(value, source.parent)
    if test_mode:
        registry = registry or default_registry()
        limited = []
        for run in runs:
            try:
                adapter = registry.benchmark(run.benchmark.id)
            except KeyError:
                adapter = BenchmarkAdapter
            options = adapter.test_options(
                run.benchmark.options, sample_limit=TEST_SAMPLE_LIMIT
            )
            limited.append(
                replace(run, benchmark=replace(run.benchmark, options=options))
            )
        runs = limited
    name = value.get("name", source.stem)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("suite.name must be a non-empty string")
    return SuiteConfig(
        name=f"{name}-test" if test_mode else name,
        runs=tuple(runs),
        output_dir=output,
        test_mode=test_mode,
        data_root=selected.data,
        models_root=selected.models,
    )


class SuiteRunner:
    def __init__(
        self,
        config: SuiteConfig,
        registry: Registry | None = None,
        *,
        reuse_results: bool = True,
        stop_after: str | None = None,
        predictions_from: str | Path | None = None,
    ):
        self.config = config
        self._roots = PathRoots.capture(data_root=config.data_root, models_root=config.models_root)
        self.registry = registry or default_registry()
        self.run_id = slugify(config.name) + "-" + stable_hash(config.to_dict())[:10]
        self.run_dir = config.output_dir / ".setup" / self.run_id
        self.maintenance_dir = self.run_dir
        self.reuse_results = reuse_results
        self.stop_after = stop_after
        self.predictions_from = predictions_from
        self.recording = False

    def _cells(self):
        names = {}
        policies = {}
        for item in self.config.runs:
            name = slugify(f"{item.model.display_name or item.model.id}--{item.benchmark.id}", 96)
            names[name] = names.get(name, 0) + 1
            label = name if names[name] == 1 else f"{name}-{names[name]:02d}"
            runner = EvaluationRunner(
                model=item.model.id,
                benchmark=item.benchmark.id,
                endpoint=item.model.endpoint, protocol=item.model.protocol, display_name=item.model.display_name,
                model_options=item.model.options,
                benchmark_options=item.benchmark.options,
                parameters=item.model.parameters,
                output_dir=self.run_dir / "cells",
                registry=self.registry,
                history_root=self.config.output_dir,
                record_dir=self.run_dir / "cells" / label if self.recording else None,
                reuse_results=self.reuse_results,
                stop_after=self.stop_after,
                predictions_from=self.predictions_from,
            )
            from .adapter import AsyncModelAdapter
            from .api.driver import SubmissionPolicy

            if isinstance(runner.model, AsyncModelAdapter):
                # Model-level limits span its benchmark cells within this suite.
                key = (runner.model.id, stable_hash(runner.model_options))
                if key not in policies:
                    policies[key] = SubmissionPolicy(
                        runner.model_options.get("submit_interval_seconds", 0),
                        runner.model_options.get("max_new_tasks"),
                    )
                runner.submission_policy = policies[key]
            yield runner

    def _write(self, action: str, cells: list[Mapping[str, Any]]) -> Mapping[str, Any]:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        applicable = [cell for cell in cells if cell["status"] != "not_applicable"]
        summary = {"total": len(cells), "applicable": len(applicable), "skipped": len(cells) - len(applicable)}
        success = bool(applicable)
        status = "planned" if success else "not_applicable"
        if action != "plan":
            success_key = {"run": "success", "setup": "ready", "doctor": "ok"}[action]
            completed = sum(bool(cell.get(success_key)) for cell in applicable)
            failed = len(applicable) - completed
            summary.update(completed=completed, failed=failed)
            if applicable:
                status = "completed" if not failed else "partial" if completed else "failed"
                success = not failed
        value = {
            "suite": self.config.name,
            **({"test_mode": True} if self.config.test_mode else {}),
            **({"stop_after": self.stop_after} if self.stop_after and action == "run" else {}),
            "action": action,
            "status": status,
            "summary": summary,
            "success": success,
            "cells": cells,
        }
        write_json(self.run_dir / f"{action}.json", value)
        return value

    def plan(self) -> Mapping[str, Any]:
        return self._inspect("plan")

    def setup(self) -> Mapping[str, Any]:
        return self._inspect("setup")

    def doctor(self) -> Mapping[str, Any]:
        return self._inspect("doctor")

    def _inspect(self, action: str) -> Mapping[str, Any]:
        self.run_dir, self.recording = self.maintenance_dir, False
        cells = []
        with self._roots.activate():
            for runner in self._cells():
                cell = {"model": runner.model_spec.id, "display_name": runner.display_name or runner.model_spec.id,
                        "protocol": runner.protocol, "benchmark": runner.benchmark_spec.id,
                        "run_dir": str(runner.run_dir)}
                if action == "plan":
                    decision = runner.plan()
                    cell.update(status=decision.status, reasons=list(decision.reasons))
                elif action == "setup":
                    result = runner.setup()
                    cell.update(status=result["planning"]["status"], ready=bool(result.get("ready")))
                else:
                    result = runner.doctor()
                    cell.update(status=result["planning"]["status"], ok=bool(result.get("ok")), details=result)
                cells.append(cell)
        return self._write(action, cells)

    def run(self) -> Mapping[str, Any]:
        with self._roots.activate():
            return self._run()

    def _run(self) -> Mapping[str, Any]:
        self.run_dir = dated_directory(self.config.output_dir, self.config.name)
        self.run_id = self.run_dir.name
        self.recording = True
        if self.config.test_mode:
            progress(
                "suite",
                f"TEST mode: selecting benchmark test subsets (default limit {TEST_SAMPLE_LIMIT})",
            )
        progress(
            "suite",
            f"starting {len(self.config.runs)} run(s); output directory: {self.run_dir}",
        )
        config_dict = self.config.to_dict()
        EvaluationRunner._reject_secrets(config_dict)
        write_json(
            self.run_dir / "config.json",
            {
                "created_at": datetime.now().astimezone().isoformat(),
                "config_fingerprint": stable_hash(config_dict),
                "config": config_dict,
            },
        )
        cells = []
        for index, runner in enumerate(self._cells(), 1):
            progress(
                "suite",
                f"run {index}/{len(self.config.runs)}: {runner.model_spec.id} / {runner.benchmark_spec.id}",
            )
            decision = runner.plan(write=False, inspect_readiness=False)
            if decision.status in {"not_applicable", "blocked"}:
                cells.append(
                    {
                        "model": runner.model_spec.id, "display_name": runner.display_name or runner.model_spec.id,
                        "protocol": runner.protocol,
                        "benchmark": runner.benchmark_spec.id,
                        "status": decision.status,
                        "success": False,
                        "reasons": list(decision.reasons),
                    }
                )
                continue
            try:
                result = runner.run()
            except Exception as error:
                progress(
                    "suite", f"run failed: {type(error).__name__}: {str(error)[:200]}"
                )
                cells.append(
                    {
                        "model": runner.model_spec.id, "display_name": runner.display_name or runner.model_spec.id,
                        "protocol": runner.protocol,
                        "benchmark": runner.benchmark_spec.id,
                        "status": "failed",
                        "success": False,
                        "error": f"{type(error).__name__}: {error}",
                        "run_dir": str(runner.run_dir),
                    }
                )
                continue
            cells.append(
                {
                    "model": runner.model_spec.id, "display_name": runner.display_name or runner.model_spec.id,
                    "protocol": runner.protocol,
                    "benchmark": runner.benchmark_spec.id,
                    "status": "completed" if result["success"] else "failed",
                    "success": result["success"],
                    "metrics": result["metrics"],
                    "stages": {
                        name: {
                            "status": value["status"],
                            "cache": value.get("cache", {}),
                        }
                        for name, value in result["stages"].items()
                    },
                    "run_dir": str(runner.run_dir),
                }
            )
        report = self._write("run", cells)
        summary = report["summary"]
        progress(
            "suite",
            f"finished: {summary['completed']} completed, {summary['failed']} failed, "
            f"{summary['skipped']} skipped. Output directory: {self.run_dir}",
        )
        return report


__all__ = ["SuiteConfig", "SuiteRun", "SuiteRunner", "load_suite"]
