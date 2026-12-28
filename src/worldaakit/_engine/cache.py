"""Run records and conservative, self-contained cross-run stage reuse."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import unquote, urlparse

from ..io import digest_file as digest, read_json, slugify, stable_hash
from .stores import object_suffix


def dated_directory(root: Path, name: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    stem = f"{slugify(name)}-{datetime.now().astimezone():%Y%m%d-%H%M%S}"
    index = 0
    while True:
        path = root / (stem if not index else f"{stem}-{index:02d}")
        try:
            path.mkdir()
            return path
        except FileExistsError:
            index += 1


def local_path(uri: str) -> Path:
    parsed = urlparse(uri)
    if parsed.scheme not in {"", "file"}:
        raise ValueError(f"unverifiable remote artifact: {uri}")
    return Path(unquote(parsed.path) if parsed.scheme else uri)


def option_scopes(adapter) -> dict[str, str]:
    """Each declared option's scope, for an adapter class or instance."""
    cls = adapter if isinstance(adapter, type) else type(adapter)
    return {name: option.scope for name, option in cls.option_schema().items()}


def case_file_digests(benchmark) -> dict[str, str]:
    return {name: digest(path) for name, path in benchmark.case_files().items()}


def identity_options(adapter, options, *, roots=None) -> dict:
    """An adapter's options that define its results: runtime-scoped options are dropped, private
    scorers are recorded by the benchmark (``stage_contexts``), and
    paths below a configured data/model root are recorded relative to it."""
    from ..paths import logical

    scopes = option_scopes(adapter)
    roots = roots or getattr(adapter, "_path_roots", None)
    return {
        key: logical(value, roots=roots) if isinstance(value, str) and value.startswith(("/", "~", "$")) else value
        for key, value in options.items()
        if scopes.get(key) != "runtime"
    }


def model_identity(adapter) -> dict:
    """Which model answers, as its handle reports it: id, the options that define its
    results and, once started, what it reports about its content (``content_identity``)."""
    return {"id": adapter.id,
            "options": identity_options(adapter, adapter.options), "content": adapter.content_identity()}


def explicit_options(adapter, supplied: Mapping[str, Any]) -> dict[str, Any]:
    """Use normalized values for supplied keys only, excluding adapter-injected defaults."""
    return {key: adapter.options.get(key, value) for key, value in supplied.items()}


def stage_contexts(runner, provenance: dict) -> dict[str, dict]:
    """The declared identity of each stage: adapter ids, options that define
    results, parameters and binding. Code, environments and machine paths never count."""
    model = {"id": provenance["model"]["id"],
             "options": identity_options(runner.model_type, provenance["model_options"])}
    configured = explicit_options(runner.benchmark, provenance["benchmark_options"])
    benchmark_options = identity_options(runner.benchmark, configured)
    scorers = provenance["plan"].get("metadata", {}).get("scorers", {})
    benchmark_options = {k: v for k, v in benchmark_options.items() if k not in scorers}
    benchmark = {"id": provenance["benchmark"]["id"],
                 "options": benchmark_options}
    binding = provenance["plan"].get("metadata", {}).get("binding")
    endpoint = provenance["model"].get("endpoints", {}).get((binding or {}).get("endpoint"), {})
    archived_binding = {k: v for k, v in binding.items() if k != "protocol"} if binding else binding
    predict = {"model": model, "parameters": provenance["parameters"], "binding": archived_binding,
               "parameter_schema": endpoint.get("parameters", {})}
    scopes = option_scopes(runner.benchmark)
    cases = {**benchmark, "options": {key: value for key, value in benchmark_options.items()
                                      if scopes.get(key) == "cases"}}
    if runner.benchmark.interactive():
        predict = {**predict, "benchmark": cases}  # its turns() or rollout() shapes the episodes
    evaluate = {**benchmark, "scorers": scorers} if scorers else benchmark
    return {"cases": cases, "predict": predict, "evaluate": evaluate,
            "default": {"benchmark": benchmark, **predict}}


def request_identity(request) -> str:
    """Hash request content without physical file roots or artifact provenance."""
    def artifact(value):
        if isinstance(value, tuple):
            return [artifact(item) for item in value]
        row = value.to_dict()
        row.pop("source", None)
        row.pop("sha256", None)
        row.pop("size_bytes", None)
        if value.uri and urlparse(value.uri).scheme in {"", "file"}:
            check_artifacts(value.to_dict())
            row["uri"] = "sha256:" + digest(local_path(value.uri))
        return row

    value = request.to_dict()
    value["inputs"] = {name: artifact(item) for name, item in request.inputs.items()}
    return stable_hash(value)


def relocate(value: Any, origin: str | None, source: Path) -> Any:
    """Rewrite paths recorded below a run directory that has since moved to ``source``."""
    if not origin or Path(origin) == source:
        return value
    prefix = origin.rstrip(os.sep) + os.sep
    if isinstance(value, dict):
        return {key: relocate(item, origin, source) for key, item in value.items()}
    if isinstance(value, list):
        return [relocate(item, origin, source) for item in value]
    if isinstance(value, str) and value.startswith(prefix):
        return str(source / value[len(prefix):])
    return value


def check_artifacts(value: Any, *, allow_remote: bool = False) -> None:
    """Visit nested cases/bundles, not only the top-level inline Artifact."""
    if isinstance(value, dict):
        if value.get("type_id") == "core.bundles":
            for bundle in value.get("data") or ():
                if bundle.get("status") not in {"completed", "cached"}:
                    raise ValueError("incomplete prediction bundle")
        if value.get("uri") and value.get("type_id"):
            remote = urlparse(value["uri"]).scheme not in {"", "file"}
            if not (allow_remote and remote):
                path = local_path(value["uri"])
                if not path.is_file() or path.stat().st_size == 0:
                    raise ValueError(f"missing or empty artifact: {path}")
                if value.get("sha256") and digest(path) != value["sha256"]:
                    raise ValueError(f"artifact checksum mismatch: {path}")
        for item in value.values():
            check_artifacts(item, allow_remote=allow_remote)
    elif isinstance(value, (list, tuple)):
        for item in value:
            check_artifacts(item, allow_remote=allow_remote)


def seal_artifacts(value: Any) -> None:
    """Record checksums for nested evaluator outputs as well as generated media."""
    if isinstance(value, dict):
        if value.get("uri") and value.get("type_id"):
            try:
                path = local_path(value["uri"])
                if path.is_file():
                    value["sha256"] = value.get("sha256") or digest(path)
                    value["size_bytes"] = path.stat().st_size
            except ValueError:
                pass
        for item in value.values():
            seal_artifacts(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            seal_artifacts(item)


def completion_files(directories, *, wrapped=False):
    """Index old completion filenames, including pre-existing content-hashed records, by case."""
    by_case = {}
    for directory in directories:
        for path in directory.glob("*.json"):
            try:
                row = read_json(path)
                bundle = row["bundle"] if wrapped else row
                if bundle.get("status") in {"completed", "cached"}:
                    by_case.setdefault(bundle["case_id"], []).append(path)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
    return by_case


def semantic_outputs(value: Any) -> Any:
    """Normalize artifact locations and record telemetry, preserving actual data."""
    def record_fields(row, names):
        return {key: semantic_outputs(item) if key in names else item
                for key, item in row.items()}

    if isinstance(value, dict):
        if isinstance(value.get("type_id"), str) and ("uri" in value or "data" in value):
            result = {key: item for key, item in value.items()
                      if key not in {"source", "sha256", "size_bytes"}}
            data = value.get("data")
            kind = value["type_id"]
            # Only these framework containers embed records. Arbitrary inline
            # JSON, metadata and schemas are payload, even if their keys happen
            # to look like artifact or bundle fields.
            if data is not None and kind == "core.cases":
                result["data"] = [record_fields(row, {"inputs", "targets"}) for row in data]
            elif data is not None and kind in {"core.bundles", "robot.rollout_bundle"}:
                result["data"] = semantic_outputs(data)
            elif data is not None and kind == "core.metrics":
                result["data"] = record_fields(data, {"artifacts"})
            elif data is not None and kind == "core.episode_trace":
                result["data"] = [record_fields(turn, {"inputs", "outputs"}) for turn in data]
        elif (isinstance(value.get("case_id"), str)
              and isinstance(value.get("outputs"), dict)
              and isinstance(value.get("status"), str)):
            result = {key: item for key, item in value.items()
                      if key not in {"provenance", "timings", "usage"}}
            result["outputs"] = semantic_outputs(value["outputs"])
        else:
            return {key: semantic_outputs(item) for key, item in value.items()}
        if value.get("uri") and isinstance(value.get("type_id"), str):
            try:
                result["uri"] = value.get("sha256") or digest(local_path(value["uri"]))
            except (OSError, ValueError):
                result["uri"] = value["uri"]
        return result
    if isinstance(value, (list, tuple)):
        return [semantic_outputs(item) for item in value]
    return value


class StageHistory:
    """Validated results from previous runs of this model, benchmark and endpoint."""

    def __init__(self, root: Path, destination: Path, *,
                 provenance: dict, case_files: Callable[[], dict[str, str]] | None = None,
                 replay_sources: Mapping[str, Path] | None = None):
        self.destination = destination
        self.case_files = case_files
        self.provenance = provenance
        self.cell = self._cell(provenance)
        # A fixed record_dir may resume one experiment but cannot replace its immutable artifacts.
        existing = destination / "evidence/provenance.json"
        if existing.is_file() and self._cell(read_json(existing)) != self.cell:
            raise ValueError(f"record_dir belongs to another experiment: {destination}. Use a new record_dir.")
        self.reason = "no matching successful stage"
        self.rejections = []
        def newest(paths):
            return sorted((p for p in paths if ".setup" not in p.parts and ".ipynb_checkpoints" not in p.parts
                           and not p.is_relative_to(destination) and p.is_file()),
                          key=lambda p: p.stat().st_mtime, reverse=True)

        # Ordinary resume owns direct runs and suite cells under this output directory.
        self.records = newest(p for pattern in ("*/evidence/stages/*.json", "*/cells/*/evidence/stages/*.json")
                              for p in root.glob(pattern))
        self.replay_records = {}
        for stage, archive in (replay_sources or {}).items():
            pattern = f"evidence/stages/{stage}.json"
            if not (archive / "evidence/stages").is_dir():
                pattern = "**/" + pattern
            self.replay_records[stage] = newest(archive.glob(pattern))
        self.previous = {}
        for run in dict.fromkeys(path.parents[2] for path in self.records):
            try:
                saved = read_json(run / "evidence/provenance.json")
                if self._cell(saved) == self.cell and (
                    run.parent.name != "cells" or destination.parent.name != "cells"
                    or run.name == destination.name
                ):
                    self.previous[run] = saved
            except (OSError, KeyError, TypeError, ValueError):
                continue

    @staticmethod
    def _cell(provenance):
        binding = provenance["plan"]["metadata"]["binding"]
        endpoint = binding["endpoint"]
        protocol = binding.get("protocol") or provenance["model"].get("endpoints", {}).get(endpoint, {}).get("protocol")
        return (provenance["model"]["id"], provenance["benchmark"]["id"], endpoint, protocol,
                provenance.get("display_name") or provenance["model"]["id"])

    def replay_runs(self, stage, context):
        """Candidate runs for an explicitly requested prediction, newest record first."""
        for path in self.replay_records[stage.id]:
            source = path.parents[2]
            # Skip other models before copying what may be a large media dataset.
            # Older archives still match by the stage fingerprints alone.
            try:
                evidence = read_json(source / "evidence" / "provenance.json")
                if self._cell(evidence) != self.cell:
                    continue
                recorded = evidence["cache_contexts"][stage.id]
            except (OSError, ValueError, KeyError, TypeError):
                recorded = None
            if recorded is None or stable_hash(recorded) == stable_hash(context):
                yield source

    def find(self, stage, fingerprint: str, validate, dependencies, *, source_run=None):
        from .execution import StageResult

        self.reason = "no matching successful stage"
        self.rejections = []
        expected_files = None
        records = self.replay_records.get(stage.id, self.records)
        if source_run is not None:
            path = source_run / "evidence" / "stages" / f"{stage.id}.json"
            records = (path,) if path in records else ()
        for path in records:
            if path.stem != stage.id:
                continue
            try:
                saved = read_json(path)
                if saved.get("status") not in {"completed", "cached"}:
                    continue
                source, origin = path.parents[2], saved.get("run_dir")
                strict = bool(self.replay_records)
                if strict:
                    source_evidence = read_json(source / "evidence/provenance.json")
                    if self._cell(source_evidence) != self.cell:
                        self.reason = "archived model, benchmark or protocol differs; generate this route separately"
                        continue
                    if saved.get("fingerprint") != fingerprint:
                        continue
                elif source not in self.previous:
                    continue
                elif stage.uses == "benchmark.cases":
                    prior_cases = self.previous[source]["cache_contexts"]["cases"]
                    if prior_cases["options"] != self.provenance["cache_contexts"]["cases"]["options"]:
                        continue
                saved = relocate(saved, origin, source)
                previous = StageResult.from_dict(saved)
                if previous.uses != stage.uses:
                    continue
                if stage.uses == "model.predict" and previous.fingerprint != fingerprint:
                    predictions = previous.outputs.get("predictions")
                    if predictions and any(not item.get("permanent") for item in predictions.metadata.get("exclusions", ())):
                        continue
                if stage.uses == "benchmark.cases" and stage.id not in self.replay_records and self.case_files:
                    if expected_files is None:
                        expected_files = self.case_files()
                    if previous.data.get("case_files", {}) != expected_files:
                        raise ValueError("case source files differ from the recorded dataset")
                for dependency in dependencies:
                    prior = read_json(path.parent / f"{dependency}.json")
                    prior = relocate(prior, prior.get("run_dir"), source)
                    if prior.get("status") not in {"completed", "cached"}:
                        raise ValueError(f"incomplete cached dependency: {dependency}")
                    check_artifacts(prior.get("outputs", {}))
                    if not strict and saved.get("fingerprint") != fingerprint:
                        if semantic_outputs(prior["outputs"]) != semantic_outputs(
                            dependencies[dependency].to_dict()["outputs"]
                        ):
                            raise ValueError(f"different data for {dependency}")
                check_artifacts(saved.get("outputs", {}))
                for file in previous.files:
                    if not Path(file).is_file():
                        raise ValueError(f"missing stage file: {file}")
                validate(previous.outputs)
                materialized = self.materialize(saved, source, origin)
                materialized.update(
                    status="cached",
                    fingerprint=fingerprint,
                    cache={
                        "source_run": str(path.parents[2]),
                        "source_stage": stage.id,
                        "reused_at": datetime.now().astimezone().isoformat(),
                    },
                )
                check_artifacts(materialized["outputs"])
                result = StageResult.from_dict(materialized)
                validate(result.outputs)
                return result
            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                StopIteration,
                AttributeError,
            ) as error:
                self.rejections.append(
                    {
                        "source_run": str(path.parents[2]),
                        "stage": stage.id,
                        "reason": str(error),
                    }
                )
                self.reason = self.rejections[0]["reason"]
        return None

    def materialize(self, saved: dict, source: Path, origin: str | None = None) -> dict:
        copied: dict[str, str] = {}
        visiting: set[str] = set()

        def copy_file(path: Path, *, structured: bool = False) -> str:
            key = str(path)
            if key in copied:
                return copied[key]
            if key in visiting:
                raise ValueError(f"cyclic structured artifact: {path}")
            if not path.is_file():
                raise ValueError(f"missing reusable file: {path}")
            content = None
            if structured or path.suffix in {".json", ".jsonl"}:
                visiting.add(key)
                if path.suffix == ".jsonl":
                    content = "".join(
                        json.dumps(rewrite(relocate(json.loads(line), origin, source)),
                                   ensure_ascii=False) + "\n"
                        for line in path.read_text().splitlines()
                        if line.strip()
                    ).encode()
                else:
                    content = json.dumps(
                        rewrite(relocate(read_json(path), origin, source)),
                        ensure_ascii=False, sort_keys=True,
                    ).encode()
                visiting.remove(key)
            sha = (
                hashlib.sha256(content).hexdigest()
                if content is not None
                else digest(path)
            )
            name = sha + object_suffix(path)
            target = self.destination / "artifacts" / "objects" / sha[:2] / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                # Only content-addressed objects are immutable enough for hard links.
                if content is not None:
                    target.write_bytes(content)
                elif "objects" in path.parts and path.name == name:
                    try:
                        os.link(path, target)
                    except OSError:
                        shutil.copyfile(path, target)
                else:
                    shutil.copyfile(path, target)
            if digest(target) != sha:
                raise ValueError(f"corrupt materialized artifact: {target}")
            copied[key] = str(target)
            return str(target)

        def rewrite(value):
            if isinstance(value, dict):
                typed_uri = value.get("uri") and value.get("type_id")
                result = {
                    key: rewrite(item)
                    for key, item in value.items()
                    if not (typed_uri and key == "uri")
                }
                if value.get("uri") and value.get("type_id"):
                    result["uri"] = copy_file(
                        local_path(value["uri"]),
                        structured=value["type_id"] == "core.json"
                        or value.get("mime_type") == "application/json",
                    )
                    result["sha256"] = digest(Path(result["uri"]))
                    result["size_bytes"] = Path(result["uri"]).stat().st_size
                return result
            if isinstance(value, list):
                return [rewrite(item) for item in value]
            if isinstance(value, str) and value.startswith(str(source) + os.sep):
                if value.startswith(str(source / ".calls") + os.sep):
                    return value  # a worker call's transport files are evidence, never results
                path = Path(value)
                if path.is_file():
                    return copy_file(path)
                if not path.exists():
                    raise ValueError(f"missing structured file reference: {path}")
            return value

        result = rewrite(saved)
        result["files"] = [copy_file(Path(p)) for p in saved.get("files", [])]
        return result
