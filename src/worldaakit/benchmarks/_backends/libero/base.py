"""The shared LIBERO harness base: task population, profile defaults, asset verification and scoring."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
from typing import ClassVar

from worldaakit.contracts import EvaluationResult
from worldaakit.harness.benchmark import HarnessBenchmark, positive_int, save_episode_results
from worldaakit.io import digest_file, write_json
from worldaakit.options import Option
from worldaakit.runtime import Runtime
from worldaakit.sources import MARKER, isolated_layout, link_asset

from .prepare_unified import check_assets, egl_library_dir, read_assets_manifest, runtime_check

PATCHES = Path(__file__).parent / "patches"
CLIENTS = Path(__file__).parent / "clients"
LIBERO_GIT = "https://github.com/Lifelong-Robot-Learning/LIBERO.git"
LIBERO_SOURCE = {
    "id": "libero-unified",
    "url": LIBERO_GIT,
    "revision": "8f1084e3132a39270c3a13ebe37270a43ece2a01",
    "patches": [PATCHES / "libero.patch"],
}
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
DEFAULT_SEED = 0
DEFAULT_WAIT_STEPS = 5
DEFAULT_MAX_STEPS = 600
DEFAULT_REPLAN_STEPS = 5
DEFAULT_EPISODES = 50
TASKS = json.loads((Path(__file__).parent / "tasks.json").read_text())


@dataclass(frozen=True)
class Profile:
    """Canonical default LIBERO evaluation profile, recorded as ``evaluation_profile``.

    Hyperparameters (``seed``, ``wait_steps``, ``max_steps``, and ``replan_steps`` for OSC)
    are configurable via benchmark options; runs matching every canonical default report
    ``protocol_complete: True``, while custom hyperparameter runs report
    ``configured_complete: True`` and ``protocol_complete: False``.
    """

    name: str
    seed: int = DEFAULT_SEED
    wait_steps: int = DEFAULT_WAIT_STEPS
    max_steps: int = DEFAULT_MAX_STEPS
    replan_steps: int | None = DEFAULT_REPLAN_STEPS
    episodes: int = DEFAULT_EPISODES

    def followed(self, cases):
        return all(
            case.metadata["seed"] == self.seed
            and case.metadata["num_steps_wait"] == self.wait_steps
            and case.metadata["max_steps"] == self.max_steps
            and case.metadata["episodes"] == self.episodes
            and (self.replan_steps is None or case.metadata.get("replan_steps") == self.replan_steps)
            for case in cases
        )

    def record(self, cases):
        used = {
            key: sorted({case.metadata[key] for case in cases if key in case.metadata})
            for key in ("seed", "num_steps_wait", "max_steps", "replan_steps", "episodes")
            if any(key in case.metadata for case in cases)
        }
        return {**asdict(self), "as_run": used}


def integer(value, name, *, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def any_integer(value, name):
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def aggregate_libero(rows):
    if not rows or len({r["episode_id"] for r in rows}) != len(rows):
        raise ValueError("LIBERO episodes must be nonempty and unique")
    tasks = {}
    for task in dict.fromkeys(r["task"] for r in rows):
        selected = [r for r in rows if r["task"] == task]
        tasks[task] = {
            "episodes": len(selected),
            "successes": sum(r["success"] for r in selected),
            "success_rate": sum(r["success"] for r in selected) / len(selected),
        }
    metrics = {
        "episodes": float(len(rows)),
        "episode_success_rate": sum(r["success"] for r in rows) / len(rows),
        "task_coverage": len(tasks) / 40,
        "coverage": len(rows) / 2000,
    }
    suites = {}
    for suite in SUITES:
        selected = [value for name, value in tasks.items() if name.startswith(suite + "/")]
        if selected:
            value = sum(t["success_rate"] for t in selected) / len(selected)
            suites[suite] = {
                "success_rate": value,
                "tasks": len(selected),
                "episodes": sum(t["episodes"] for t in selected),
            }
            metrics[f"{suite}.success_rate"] = value
    # Report a four-suite mean only when all four suites have been evaluated.
    if set(suites) == set(SUITES):
        metrics["avg_success_rate"] = sum(s["success_rate"] for s in suites.values()) / 4
    return metrics, tasks, suites


class LiberoBase(HarnessBenchmark):
    """Unified LIBERO harness base: 40 tasks in four suites, official initial states,
    verified assets/EGL runtime, and configurable evaluation hyperparameters."""

    id = "libero"
    massworld_entry = "LIBERO"
    tags = ("T4", *HarnessBenchmark.tags)
    metadata = {
        "official_tasks": 40,
        "official_episodes": 2000,
        "aggregation": "equal-weight task mean within suite; equal-weight four-suite mean",
    }
    options = {
        "libero_root": Option(path=True, default="$WORLDAAKIT_DATA/libero-unified"),
        "assets_manifest": Option(path=True, description="immutable manifest of LIBERO's assets directory"),
        "runtime_freeze": Option(path=True),
        "egl_manifest": Option(path=True),
        "libero_config": Option(path=True),
        "episode_cache_dir": Option(path=True),
        "episode_timeout_seconds": Option(scope="runtime", default=1800),
        "episodes": Option(),
        "seed": Option(),
        "wait_steps": Option(),
        "max_steps": Option(),
        "replan_steps": Option(),
        "mujoco_gl": Option(),
        "save_video": Option(),
    }
    profile: ClassVar[Profile] = Profile("libero-v2")
    suites: ClassVar[tuple[str, ...]] = SUITES
    runtime = Runtime(
        environment="worldaakit-libero-unified",
        sources=(LIBERO_SOURCE,),
        imports=("libero.libero.envs", "robosuite", "mujoco", "torch", "numpy", "scipy"),
        python_paths=("{source:libero-unified}",),
        import_roots={"libero.libero": "{source:libero-unified}/libero/libero"},
        assets=("{assets_manifest}", "{runtime_freeze}", "{egl_manifest}", "{libero_config}/config.yaml"),
        variables={"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "LIBERO_CONFIG_PATH": "{libero_config}"},
    )

    def __init__(self, options=None):
        super().__init__(options)
        self._verified_assets = None

    def egl_environment(self):
        library_dir = egl_library_dir(self.path("egl_manifest"))
        return {"LD_LIBRARY_PATH": library_dir + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")}

    def runtime_for_run(self):
        data = self.path("libero_root") / "libero/libero"
        assets = [data / "assets"]
        for info in self.selected_tasks().values():
            assets.extend((
                data / "bddl_files" / info["suite"] / (info["task_name"] + ".bddl"),
                data / "init_files" / info["suite"] / (info["task_name"] + ".pruned_init"),
            ))
        return replace(
            self.runtime,
            checks=(runtime_check(),),
            assets=(*self.runtime.assets, *map(str, assets)),
            variables={**self.runtime.variables, **self.egl_environment()},
        )

    def task_definitions(self):
        profile = self.profile
        episodes = positive_int(self.options.get("episodes", profile.episodes), "episodes")
        if episodes > DEFAULT_EPISODES:
            raise ValueError(f"{self.id} uses at most {DEFAULT_EPISODES} fixed initial states")
        seed = any_integer(self.options.get("seed", profile.seed), "seed")
        wait_steps = integer(self.options.get("wait_steps", profile.wait_steps), "wait_steps", minimum=0)
        max_steps = integer(self.options.get("max_steps", profile.max_steps), "max_steps", minimum=1)
        fields = {
            "episodes": episodes,
            "seed": seed,
            "num_steps_wait": wait_steps,
            "max_steps": max_steps,
        }
        if profile.replan_steps is not None:
            fields["replan_steps"] = integer(
                self.options.get("replan_steps", profile.replan_steps), "replan_steps", minimum=1
            )
        return {
            f"{suite}/{index}": {"suite": suite, "task_index": index, "task_name": name, **fields}
            for suite, names in TASKS.items()
            if suite in self.suites
            for index, name in enumerate(names)
        }

    def materialize(self, context):
        source = self.source_path(self.runtime.sources[0]["id"])
        data_dirs = ("assets", "bddl_files", "init_files")
        work = isolated_layout(
            source,
            context.work_dir,
            "libero",
            exclude=tuple("libero/libero/" + name for name in data_dirs),
        )
        receipt = work / "libero-data.json"
        if not receipt.exists():
            root = self.path("libero_root")
            files = json.loads((source / MARKER).read_text())["files"]
            checked = {}
            for name, identity in files.items():
                if any(name.startswith(f"libero/libero/{part}/") for part in data_dirs):
                    path = root / name
                    if not path.is_file() or digest_file(path) != identity.get("sha256"):
                        raise ValueError(f"LIBERO asset differs from the pinned source: {path}")
                    checked[name] = identity["sha256"]
            for name in data_dirs:
                link_asset(work / "libero/libero" / name, root / "libero/libero" / name)
            config = work / ".libero"
            config.mkdir()
            write_json(
                config / "config.yaml",
                {
                    "benchmark_root": str(work / "libero/libero"),
                    "assets": str(work / "libero/libero/assets"),
                    "bddl_files": str(work / "libero/libero/bddl_files"),
                    "init_states": str(work / "libero/libero/init_files"),
                    "datasets": str(root / "libero/datasets"),
                },
            )
            write_json(receipt, {"root": str(root), "source_revision": LIBERO_SOURCE["revision"], "files": checked})
        manifest = read_assets_manifest(self.path("assets_manifest"))
        identity = (str(self.path("libero_root")), digest_file(self.path("assets_manifest")))
        if self._verified_assets != identity:
            check_assets(self.path("libero_root"), manifest)
            self._verified_assets = identity
        write_json(workspace_assets := work / "unified-assets.json", {
            "sha256": manifest["sha256"],
            "manifest_sha256": identity[1],
        })
        _ = workspace_assets
        return work

    def result_claims(self, cases, complete, configured_complete):
        return {
            "claim_level": "unified_benchmark_evaluation" if complete else (
                "custom_configuration_evaluation" if configured_complete else "diagnostic"
            ),
            "official_comparable": False,
            "paper_protocol_complete": False,
        }

    def evaluate(self, cases, predictions, context):
        by_id = {p.case_id: p for p in predictions}
        if len(by_id) != len(predictions) or set(by_id) != {case.id for case in cases}:
            raise ValueError(f"{self.id}: predictions do not exactly cover the selected tasks")
        rows = [row for case in cases for row in self.validate_result(by_id[case.id].outputs["episodes"].uri, case)]
        metrics, tasks, suites = aggregate_libero(rows)
        expected_episodes = sum(case.metadata["episodes"] for case in cases)
        metadata = self.result_metadata(cases, len(rows), self.metadata["official_episodes"])
        configured_complete = len(rows) == expected_episodes
        canonical_complete = metadata["protocol_complete"] and self.profile.followed(cases)
        metadata["configured_complete"] = configured_complete
        metadata["protocol_complete"] = canonical_complete
        metadata.update(
            evaluation_profile=self.profile.record(cases),
            metric_units={"success_rates": "fraction"},
            aggregation=self.metadata["aggregation"],
            bound_protocol=self.bound_protocol,
        )
        metadata.update(self.result_claims(cases, canonical_complete, configured_complete))
        artifacts = save_episode_results(context, rows, {"metrics": metrics, "tasks": tasks, "suites": suites, **metadata})
        return EvaluationResult(metrics=metrics, samples=tuple(rows), artifacts=artifacts, metadata=metadata)
