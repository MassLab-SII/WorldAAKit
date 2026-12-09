"""RoboDojo's native results: parsing, five-dimension aggregation and simulator-crash failure accounting."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

from worldaakit.harness.benchmark import finite_number, success_value

from .tasks import ROBODOJO_DIMENSIONS

# The checkpoint label of every native run; RoboDojo files results under it.
CKPT_NAME = "worldaakit"


def parse_robodojo_result(path, *, task, expected, dimension, seed, layouts=None):
    """The episodes of a native result. ``layouts`` is the layout range of a round case: each
    outcome must be one of its layouts, and a layout the native harness excluded (unstable,
    invalid or abandoned) has none, so a round may hold fewer than ``expected`` episodes."""
    source = path if isinstance(path, dict) else json.loads(Path(path).read_text())
    if "accounting_policy" in source:
        definition = source.get("definition", {})
        if any(definition.get(key) != value for key, value in
               {"episodes": expected, "dimension": dimension, "seed": seed}.items()):
            raise ValueError("RoboDojo CUDA 700 accounting scope differs")
        return accounted_rows(source, benchmark="robodojo", task=task, definition=definition)
    details = source.get("details")
    count = expected
    if layouts is not None and isinstance(details, dict) and len(details) <= expected:
        count = len(details)
    if not isinstance(details, dict) or len(details) != count or source.get("eval_time") != count:
        raise ValueError(f"{task}: expected {expected} complete RoboDojo episodes")
    rows, ids = [], set()
    for key, item in sorted(details.items(), key=lambda pair: int(pair[0])):
        layout = int(item.get("layout_id", key))
        if layout in ids:
            raise ValueError(f"{task}: duplicate layout {layout}")
        if layouts is not None and layout not in layouts:
            raise ValueError(f"{task}: layout {layout} is outside the case's layouts")
        ids.add(layout)
        rows.append({"benchmark": "robodojo", "task": task, "dimension": dimension,
                     "episode_id": f"{task}/layout-{layout}", "seed": seed,
                     "layout_id": layout, "success": success_value(item["success"]),
                     "episode_return": finite_number(item["score"], "episode score"),
                     "episode_length": item.get("steps"), "source": "checkpoint" if isinstance(path, dict) else str(path)})
    # Layout identifiers come from the native dataset and may contain gaps;
    # they are not the episode counter. Validate count and uniqueness above.
    # Native aggregates are over the episodes it counted (none: both zero).
    sr = sum(r["success"] for r in rows) / count if count else 0.0
    # Native score is a percentage, native success_rate is a fraction.
    score = 100 * sum(r["episode_return"] for r in rows) / count if count else 0.0
    if not math.isclose(finite_number(source["score"], "score"), score, abs_tol=1e-5):
        raise ValueError(f"{task}: aggregate score disagrees with episode details")
    if not math.isclose(finite_number(source["success_rate"], "success_rate"), sr, abs_tol=1e-5):
        raise ValueError(f"{task}: aggregate success rate disagrees with episodes")
    return rows


def aggregate_robodojo(rows):
    if not rows or len({r["episode_id"] for r in rows}) != len(rows):
        raise ValueError("RoboDojo episodes must be nonempty and unique")
    dimensions = {}
    for dimension in ROBODOJO_DIMENSIONS:
        selected = [r for r in rows if r["dimension"] == dimension]
        if selected:
            dimensions[dimension] = {
                "episodes": len(selected),
                "score": 100 * sum(r["episode_return"] for r in selected) / len(selected),
                "success_rate": sum(r["success"] for r in selected) / len(selected),
            }
    metrics = {"episodes": float(len(rows)), "episode_success_rate": sum(r["success"] for r in rows) / len(rows),
               "coverage": len(rows) / 2100}
    for name, record in dimensions.items():
        metrics[f"{name}.score"] = record["score"]
        metrics[f"{name}.success_rate"] = record["success_rate"]
    # Never manufacture an official average from missing dimensions.
    if set(dimensions) == set(ROBODOJO_DIMENSIONS):
        metrics["avg_score"] = sum(v["score"] for v in dimensions.values()) / 5
        metrics["avg_success_rate"] = sum(v["success_rate"] for v in dimensions.values()) / 5
    metrics.update(failure_statistics(rows)[0])
    return metrics, dimensions


POLICY = "cuda700_as_failure_v1"
CUDA700 = re.compile(
    r"CUDA_ERROR_ILLEGAL_ADDRESS|cudaErrorIllegalAddress|CUDA_ILLEGAL_ADDRESS_700|"
    r"(?:CUDA|Cuda|cuda|PhysX)[^\r\n]{0,240}(?:error(?:\s+code)?\s*[:=]?\s*700\b|"
    r"kernel[^\r\n]{0,80}\b700\b)|\bCUDA\s+(?:error\s*)?700\b", re.IGNORECASE
)


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


# Opt-in simulator crash classes beyond CUDA 700 (which keeps its own policy and fields).
SIMULATOR_POLICY = "simulator_crash_as_failure_v1"
CRASH_CLASSES = {"vulkan_device_lost": re.compile(r"\bERROR_DEVICE_LOST\b")}
PATTERNS = {"cuda_700": CUDA700, **CRASH_CLASSES}
POLICIES = {"cuda_700": POLICY, **{kind: SIMULATOR_POLICY for kind in CRASH_CLASSES}}


def _evidence(kind, error, log_paths):
    pattern = PATTERNS[kind]
    records = []
    for value in dict.fromkeys(map(str, log_paths)):
        path = Path(value)
        if not path.is_file():
            continue
        content = path.read_bytes()
        lines = content.decode(errors="replace").splitlines()
        matches = [line for line in lines if pattern.search(line)]
        if matches:
            records.append({"path": str(path.resolve()), "sha256": hashlib.sha256(content).hexdigest(),
                            "matched_lines": matches[:8]})
    if not records:
        return None
    return {"kind": kind, "error": str(error), "logs": records,
            "root_cause": "undetermined", "policy": POLICIES[kind]}


def cuda700_evidence(error, log_paths):
    """Match real error lines, never a task's /700 step limit or a bare exit 99."""
    return _evidence("cuda_700", error, log_paths)


def crash_evidence(error, log_paths, kinds):
    """Evidence of the first class in ``kinds`` the failed command's logs show, else None."""
    for kind in kinds:
        evidence = _evidence(kind, error, log_paths)
        if evidence is not None:
            return evidence
    return None


def verify_evidence(evidence):
    kind = evidence.get("kind")
    if (kind not in PATTERNS or evidence.get("policy") != POLICIES[kind]
            or evidence.get("root_cause") != "undetermined" or not evidence.get("logs")):
        raise ValueError("missing simulator failure evidence")
    for item in evidence["logs"]:
        content = Path(item["path"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != item["sha256"]:
            raise ValueError(f"{kind} log changed after accounting")
        lines = content.decode(errors="replace").splitlines()
        if not item["matched_lines"] or any(line not in lines or not PATTERNS[kind].search(line)
                                             for line in item["matched_lines"]):
            raise ValueError(f"{kind} evidence does not match the recorded log")


def account_task(*, benchmark, task, definition, native_rows, evidence, provenance=None):
    """Retain validated outcomes and count all unresolved target slots as failures."""
    verify_evidence(evidence)
    rows = list(native_rows)
    expected = definition["episodes"]
    if type(expected) is not int or expected < 1 or len(rows) >= expected:
        raise ValueError("failure accounting requires unresolved episode slots")
    if len({r["episode_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate native prefix episode")
    if any(r["task"] != task or r["benchmark"] != benchmark or r.get("failure_kind") for r in rows):
        raise ValueError("failure accounting requires a clean native prefix for this task")
    for row in rows:
        if (type(row["success"]) is not bool or type(row["episode_return"]) not in (int, float)
                or not math.isfinite(row["episode_return"]) or row.get("seed") != definition["seed"]
                or row.get("dimension") != definition.get("dimension")
                or "-unresolved-" in row["episode_id"]):
            raise ValueError("invalid native prefix outcome")
    return {"schema": 1, "accounting_policy": evidence["policy"], "benchmark": benchmark,
            "task": task, "definition": definition, "native_rows": rows,
            "native_rows_sha256": _hash(rows), "failed_episodes": expected - len(rows),
            "evidence": evidence, "provenance": provenance or {}}


def accounted_rows(value, *, benchmark, task, definition):
    if (value.get("schema") != 1 or value.get("accounting_policy") not in set(POLICIES.values())
            or value.get("accounting_policy") != value.get("evidence", {}).get("policy")
            or value.get("benchmark") != benchmark or value.get("task") != task
            or value.get("definition") != definition):
        raise ValueError("simulator failure accounting identity differs")
    evidence, rows = value["evidence"], list(value["native_rows"])
    rebuilt = account_task(benchmark=benchmark, task=task, definition=definition,
                           native_rows=rows, evidence=evidence, provenance=value.get("provenance"))
    if (value["native_rows_sha256"] != _hash(rows)
            or type(value["failed_episodes"]) is not int
            or value["failed_episodes"] != rebuilt["failed_episodes"]):
        raise ValueError("simulator failure accounting counts or native prefix changed")
    event_id = _hash(evidence)
    kind = evidence["kind"]
    label = "cuda700" if kind == "cuda_700" else kind.replace("_", "-")
    for index in range(value["failed_episodes"]):
        rows.append({"benchmark": benchmark, "task": task, "dimension": definition.get("dimension"),
                     "episode_id": f"{task}/{label}-unresolved-{index:05d}",
                     "seed": definition["seed"], "layout_id": None, "success": False,
                     "episode_return": 0.0, "episode_length": None,
                     "source": "failure_accounting", "failure_kind": kind,
                     "failure_event_id": event_id, "accounting_policy": POLICIES[kind],
                     "native_observation": False})
    return rows


def failure_statistics(rows):
    """Counts of accounted failure slots. CUDA 700 alone keeps its original fields; any other
    class adds class-labelled counts so every scored crash class is visible. Rows another
    accounting policy labelled (``failure_kind`` outside the crash classes) are reported by it."""
    failed = [r for r in rows if r.get("failure_kind") in POLICIES]
    if not failed:
        return {}, None
    if len({(r["benchmark"], r["episode_id"]) for r in rows}) != len(rows):
        raise ValueError("duplicate scored episode")
    tasks, kinds = {}, {}
    for row in failed:
        kind = row["failure_kind"]
        if (kind not in POLICIES or row.get("accounting_policy") != POLICIES[kind] or row["success"] is not False
                or row["episode_return"] != 0 or row.get("native_observation") is not False):
            raise ValueError(f"invalid {kind} failure row")
        key = (row["benchmark"], row["task"], kind)
        tasks[key] = tasks.get(key, 0) + 1
        kinds[kind] = kinds.get(kind, 0) + 1
    native = len(rows) - len(failed)
    if set(kinds) == {"cuda_700"}:
        metrics = {"cuda700_failed_tasks": float(len(tasks)), "cuda700_failed_episodes": float(len(failed)),
                   "native_episodes": float(native)}
        detail = {"policy": POLICY, "root_cause": "undetermined", "failed_tasks": len(tasks),
                  "failed_episodes": len(failed), "native_episodes": native,
                  "tasks": [{"benchmark": b, "task": t, "failed_episodes": n}
                            for (b, t, _), n in sorted(tasks.items())]}
        return metrics, detail
    task_names = {(b, t) for b, t, _ in tasks}
    metrics = {"accounted_failed_tasks": float(len(task_names)), "accounted_failed_episodes": float(len(failed)),
               "native_episodes": float(native)}
    for kind, count in sorted(kinds.items()):
        label = "cuda700" if kind == "cuda_700" else kind
        metrics[f"{label}_failed_tasks"] = float(len({(b, t) for b, t, k in tasks if k == kind}))
        metrics[f"{label}_failed_episodes"] = float(count)
    detail = {"policies": sorted({POLICIES[k] for k in kinds}), "classes": dict(sorted(kinds.items())),
              "root_cause": "undetermined", "failed_tasks": len(task_names), "failed_episodes": len(failed),
              "native_episodes": native,
              "tasks": [{"benchmark": b, "task": t, "failure_kind": k, "failed_episodes": n}
                        for (b, t, k), n in sorted(tasks.items())]}
    return metrics, detail
