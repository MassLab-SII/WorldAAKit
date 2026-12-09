"""RoboDojo in Isaac Sim: 42 tasks in 54 batches, 2,100 episodes, in two profiles.

``robodojo`` runs RoboDojo's evaluation client with XPolicyLab's deploy loop (installed by this
benchmark); the lane's model answers every step through the channel, which stands in for
XPolicyLab's model client. ``robodojo-roboprobe`` runs the pinned RoboProbe EEF scaffold (its
agent, tools and planner) in the simulator process; its completions come from the lane's chat
model (``CHAT``), and results name the model and the scaffold.
"""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from urllib.parse import urlsplit

import yaml

from worldaakit.context import CommandFailed
from worldaakit.contracts import EvaluationResult
from worldaakit.harness import supervision
from worldaakit.harness.audit import audited_entry
from worldaakit.harness.benchmark import HarnessBenchmark, gpu_ids, positive_int, save_episode_results
from worldaakit.harness.episodes import atomic_json, digest
from worldaakit.io import digest_file
from worldaakit.options import Option
from worldaakit.runtime import Runtime
from worldaakit.sources import isolated_layout, link_asset, materialize_source

from . import PATCHES
from . import capture_render as _capture_render
from . import channel as _channel
from .diagnostics import execution_scope
from .isaac import asset_mirror_config, isolated_kit, python_paths
from .known_issues import known_defects, notice as known_defect_notice
from .recovery import ABNORMAL, mark_abnormal, run_managed
from .results import (
    CKPT_NAME, CRASH_CLASSES, POLICY, account_task, aggregate_robodojo, crash_evidence, failure_statistics,
    parse_robodojo_result,
)
from .tasks import ROBODOJO_DIMENSIONS


XPOLICYLAB_GIT = "https://github.com/XPolicyLab/XPolicyLab.git"
_NOTIFIED = set()  # known-defect notices already printed by this process


class SimulatorGpus:
    """The simulator GPUs of this process (``simulator_gpu_pool``). Some physical GPUs lose their
    Vulkan device almost every time Isaac Sim starts on them (ERROR_DEVICE_LOST seconds after the
    PhysX context, before any asset or action) while the others never do. Once a GPU lost its
    device, later tasks of its lanes start their simulator on the least-loaded healthy GPU of the
    pool. Placement only: tasks, episodes, seeds and scoring are unchanged."""

    def __init__(self):
        self.lock, self.lost, self.load = threading.Lock(), set(), {}

    def acquire(self, own, pool):
        with self.lock:
            healthy = [gpu for gpu in pool if gpu not in self.lost]
            gpu = min(healthy, key=lambda item: (self.load.get(item, 0), item)) if own in self.lost and healthy else own
            self.load[gpu] = self.load.get(gpu, 0) + 1
            return gpu

    def release(self, gpu, lost):
        with self.lock:
            self.load[gpu] -= 1
            if lost:
                self.lost.add(gpu)


SIMULATOR_GPUS = SimulatorGpus()


def lost_device(error, attempt_dir):
    """Whether the failed simulator lost its Vulkan device: the failed command's own logs or an
    Isaac log of this attempt say so."""
    _, separator, named = str(error).partition("; see ")
    logs = [Path(named), Path(named.replace(".stderr.log", ".stdout.log"))] if separator else []
    for log in (*logs, *Path(attempt_dir).glob("**/isaac-runtime/kit.log")):
        try:
            if CRASH_CLASSES["vulkan_device_lost"].search(log.read_text(errors="replace")):
                return True
        except OSError:
            continue
    return False
ROBODOJO = {"id": "robodojo", "url": "https://github.com/RoboDojo-Benchmark/RoboDojo.git",
            "revision": "c3af1ac6ad7302c0c09d17f4b050fd3a5c68c921",
            "patches": [PATCHES / name
                        for name in ("robodojo.patch", "robodojo-managed-recovery.patch", "rigid-hierarchy.patch")],
            "submodules": {
                "third_party/IsaacLab": {"id": "isaaclab", "url": "https://github.com/yuechen0614/IsaacLab.git",
                                         "revision": "afca7b09d60d8beb9c1cb28b43066499940b969b"},
                "third_party/curobo": {"id": "curobo", "url": "https://github.com/yuechen0614/curobo.git",
                                       "revision": "895c6517243f8cb091c73c018c8167192d39599a"}}}
# The XPolicyLab tree the simulator imports (its environment-side client and utilities).
XPOLICYLAB = {"id": "xpolicylab-new-policies", "url": XPOLICYLAB_GIT, "revision": "5d0be1499634d3176258c8f2e31f5fe816497b0a"}


class RoboDojoHarness(HarnessBenchmark):
    """The RoboDojo harness both profiles share: tasks, simulator, recovery and scoring. A
    profile installs the deploy package the simulator runs (``install_policy``), says what
    results record about the policy (``policy_record``) and how its sampling state is kept
    (``recovery_lane``)."""

    id = "robodojo"

    massworld_entry = "RoboDojo / Sim"
    tags = ("T4", *HarnessBenchmark.tags)
    name = "RoboDojo simulation"
    metadata = {"official_tasks": 42, "task_batches": 54, "official_episodes": 2100,
                "aggregation": "five-dimension equal-weight mean"}
    options = {
        'assets': Option(path=True, default='$WORLDAAKIT_DATA/robodojo/Assets'),
        'vulkan_compat': Option(path=True),
        'accept_isaac_eula': Option(),
        'action_type': Option(description="the evaluation track: ee (default) or joint; the policy must declare it"),
        'batch_attempts': Option(),
        'batch_cache_dir': Option(),
        'batch_timeout_seconds': Option(),
        'colocate_policy_simulator': Option(),
        'cuda700_failure_policy': Option(),
        'simulator_failure_classes': Option(description="opt-in crash classes scored as failures after bounded "
                                                        "recovery, e.g. [vulkan_device_lost]; CUDA 700 uses cuda700_failure_policy"),
        'simulator_failure_tasks': Option(description="tasks simulator_failure_classes applies to: known (default, the "
                                                      "known upstream simulator defects), all, or a task list"),
        'diagnostic_trace': Option(),
        'environment_config': Option(),
        'episodes': Option(),
        'isaac_isolation_root': Option(),
        'isaac_extension_cache': Option(path=True, description="directory of pinned Isaac Sim extensions for offline startup"),
        'isaac_asset_mirror': Option(path=True, description="manifest of original asset URLs and verified local copies"),
        'num_envs': Option(),
        'policy_gpu': Option(),
        'seed': Option(),
        'simulator_gpu': Option(),
        'simulator_gpu_pool': Option(scope="runtime", description=(
            "GPUs a lane's simulator may move to after its own GPU lost the Vulkan device in this process")),
        'simulator_gpu_offset': Option(scope="runtime", description=(
            "on a lane's GPU: the policy there and the simulator this many GPUs after it")),
        'simulator_startup_timeout_seconds': Option(),
        'stall_timeout_seconds': Option(),
        'start_episode': Option(description="first native layout of each task's range of `episodes` layouts (rounds)"),
        **supervision.OPTIONS,
    }

    def __init__(self, options=None):
        value = dict(options or {})
        if "gpu" in value and "lanes" not in value:  # one lane's device
            value.update(self.lane_devices(value))
        super().__init__(value)

    @staticmethod
    def lane_devices(options):
        """The policy and simulator GPUs of a lane on GPU ``gpu`` (``lanes`` gives each lane its
        own): both on it when they are colocated, the simulator ``simulator_gpu_offset`` GPUs after
        it otherwise. Without either, the explicit ``policy_gpu`` and ``simulator_gpu`` apply to
        every lane. Placement only."""
        gpu, offset = str(options["gpu"]), options.get("simulator_gpu_offset")
        if options.get("colocate_policy_simulator") is True:
            if offset is not None:
                raise ValueError("simulator_gpu_offset places the simulator apart from a colocated policy")
            return {"policy_gpu": gpu, "simulator_gpu": gpu}
        if offset is None:
            return {}
        if type(offset) is not int or offset < 1 or not gpu.isdigit():
            raise ValueError("simulator_gpu_offset must be a positive integer and the lane GPU a device index")
        return {"policy_gpu": gpu, "simulator_gpu": str(int(gpu) + offset)}

    # Whether this lane has completed a native batch or task in this run: the simulator and the
    # policy behind it are known to work (see ``account_abnormal``).
    proved = False
    # The simulator and the XPolicyLab tree it imports.
    runtime = Runtime(
        environment="worldaakit-robodojo", sources=(ROBODOJO, XPOLICYLAB),
        imports=("isaacsim", "torch", "numpy", "yaml", "websockets", "msgpack_numpy"),
        python_paths=tuple(f"{{source:robodojo}}/third_party/IsaacLab/source/{name}" for name in (
            "isaaclab", "isaaclab_assets", "isaaclab_tasks", "isaaclab_mimic", "isaaclab_rl")) + ("{source:robodojo}/third_party/curobo",),
        import_roots={"curobo": "{source:robodojo}/third_party/curobo",
                      "isaaclab": "{source:robodojo}/third_party/IsaacLab/source/isaaclab"},
        assets=("{assets}/Robots", "{assets}/Object/RoboDojo", "{assets}/Eval_Layout/RoboDojo", "{assets}/Material"),
        requires={"accept_isaac_eula": "set accept_isaac_eula=true only after accepting NVIDIA's Isaac Sim EULA"},
    )

    def runtime_for_run(self):
        runtime = self.runtime
        if self.options.get("isaac_extension_cache"):
            runtime = replace(runtime, assets=(*runtime.assets, "{isaac_extension_cache}"))
        if self.options.get("isaac_asset_mirror"):
            runtime = replace(runtime, assets=(*runtime.assets, "{isaac_asset_mirror}"))
        if self.options.get("vulkan_compat"):
            runtime = replace(runtime, assets=(*runtime.assets, "{vulkan_compat}/environment.json",
                                               "{vulkan_compat}/manifest.json", "{vulkan_compat}/libVkLayer_khronos_profiles.so"))
        return runtime

    def required_gpus(self):
        return 1 if self.options.get("colocate_policy_simulator") is True else 2

    def model_gpu(self):
        policy = gpu_ids([self.options.get("policy_gpu", 0)])[0]
        simulator = gpu_ids([self.options.get("simulator_gpu", 1)])[0]
        colocate = self.options.get("colocate_policy_simulator", False)
        if type(colocate) is not bool:
            raise ValueError("colocate_policy_simulator must be a boolean")
        if policy == simulator and not colocate:
            raise ValueError("RoboDojo requires distinct policy_gpu and simulator_gpu")
        if colocate and policy != simulator:
            raise ValueError("colocated RoboDojo must assign the same policy and simulator GPU")
        return policy

    @property
    def action_type(self):
        return self.options.get("action_type", self.default_action_type)

    def task_definitions(self):
        supervision.settings(self.options)
        if self.options.get("cuda700_failure_policy", "error") not in {"score", "error"}:
            raise ValueError("cuda700_failure_policy must be score or error")
        unknown = set(self.crash_classes()) - set(CRASH_CLASSES)
        if unknown:
            raise ValueError(f"simulator_failure_classes supports {sorted(CRASH_CLASSES)}, not {sorted(unknown)}")
        scope = self.options.get("simulator_failure_tasks", "known")
        if not (scope in ("known", "all") or (isinstance(scope, list) and all(isinstance(x, str) for x in scope))):
            raise ValueError("simulator_failure_tasks must be known, all or a list of task ids")
        config = self.options.get("environment_config", "arx_x5")
        if config != "arx_x5":
            raise ValueError("this protocol is pinned to the arx_x5 evaluation")
        action_type = self.action_type
        if action_type not in {"ee", "joint"}:
            raise ValueError("RoboDojo action_type must be ee or joint")
        override = self.options.get("episodes", "native")
        count = None if override == "native" else positive_int(override, "episodes")
        # A round: layouts [start, start + episodes) of each task's native ones, clipped to them;
        # a task with no native layout from ``start`` on is not part of the round.
        start = self.options.get("start_episode")
        if start is not None:
            if type(start) is not int or start < 0:
                raise ValueError("RoboDojo start_episode must be a nonnegative integer")
            if self.options.get("batch_cache_dir") or self.options.get("cuda700_failure_policy", "error") == "score":
                raise ValueError("RoboDojo start_episode runs without batch_cache_dir and cuda700_failure_policy: score")
        result = {}
        for dimension, tasks in ROBODOJO_DIMENSIONS.items():
            for name in tasks:
                variants = (name, name + "_random") if dimension == "generalization" else (name,)
                for variant in variants:
                    result[variant] = {"dimension": dimension, "episodes": count or (25 if dimension == "generalization" else 50),
                                       "seed": int(self.options.get("seed", 0)), "environment_config": config,
                                       "action_type": action_type}
                    if start is not None:
                        native = 25 if dimension == "generalization" else 50
                        if start >= native:
                            del result[variant]
                        else:
                            result[variant].update(episodes=min(count or native, native - start), start_episode=start)
        return result

    @staticmethod
    def layout_range(case):
        """The native layouts of a round case (``start_episode``), or None for a whole task."""
        start = case.metadata.get("start_episode")
        return None if start is None else range(start, start + case.metadata["episodes"])

    def restrict_layouts(self, case, policy, workspace, run_id):
        """Confine native run ``run_id`` to the case's layouts. RoboDojo's entry reads the run's
        resume manifest before its first episode, and its ``SeedManager.init_eval`` numbers the
        task's layout files 0..N-1 in file order and drops the abandoned ids from its queue: this
        manifest has nothing done and every other layout abandoned. Each layout keeps its id and
        file; the native loop ends after ``episodes`` valid outcomes or when the range runs out."""
        info, layouts = case.metadata, self.layout_range(case)
        files = workspace / "Assets/Eval_Layout/RoboDojo" / info["environment_config"] / str(info["seed"])
        pattern = re.compile(re.escape(case.id) + r"_\d+\.json")  # SeedManager's own match
        total = sum(1 for path in files.iterdir() if pattern.fullmatch(path.name))
        if layouts.stop > total:
            raise ValueError(f"{case.id}: layouts {layouts.start}..{layouts.stop - 1} exceed its {total} native layouts")
        additional = f"ckpt_name={CKPT_NAME},action_type={info['action_type']}"
        leaf = workspace / "eval_result/RoboDojo" / case.id / policy / info["environment_config"] / f"{info['seed']}_{additional}"
        leaf.mkdir(parents=True, exist_ok=True)
        atomic_json(leaf / f"_resume_{run_id}.json", {
            "run_id": run_id, "task_name": case.id, "policy_name": policy, "config_name": info["environment_config"],
            "eval_seed": info["seed"], "additional_info": additional, "success_nums": 0, "fail_nums": 0,
            "unstable_nums": 0, "total_score": 0.0, "completed_layout_ids": [],
            "abandoned_layout_ids": [layout for layout in range(total) if layout not in layouts],
            "details": {}, "restart_count": 0})

    def crash_classes(self):
        classes = self.options.get("simulator_failure_classes", [])
        if not isinstance(classes, list) or not all(isinstance(x, str) for x in classes):
            raise ValueError("simulator_failure_classes must be a list of class names")
        return tuple(classes)

    def accounted_classes(self, task):
        """Crash classes whose unresolved slots this task may score as failures, CUDA 700 first."""
        kinds = ["cuda_700"] if self.options.get("cuda700_failure_policy", "error") == "score" else []
        scope = self.options.get("simulator_failure_tasks", "known")
        if (scope == "all" or (scope == "known" and known_defects([task]))
                or (isinstance(scope, list) and task in scope)):
            kinds += list(self.crash_classes())
        return kinds

    def cases(self, context):
        defects = known_defects(self.selected_tasks())
        if defects and tuple(defects) not in _NOTIFIED:
            _NOTIFIED.add(tuple(defects))
            print(known_defect_notice(defects), file=sys.stderr, flush=True)
        yield from super().cases(context)

    def harness_keys(self, case):
        """RoboDojo's keys of an XPolicyLab deploy.yml for one task."""
        return {"bench_name": "RoboDojo", "task_name": case.id,
                "env_cfg_type": case.metadata["environment_config"], "ckpt_name": CKPT_NAME}

    hooks = (execution_scope, _channel.client)

    def render_fix(self, context):
        """Whether each camera capture renders twice first (RoboDojo commit e363e26)."""
        return False

    def num_envs(self):
        return positive_int(self.options.get("num_envs", 10), "num_envs")

    def materialize(self, context):
        source = self.source_path("robodojo")
        work = isolated_layout(source, context.work_dir, "robodojo", exclude=("Assets", "XPolicyLab"))
        link_asset(work / "Assets", self.path("assets"))
        if self.render_fix(context):
            atomic_json(work / "observation-render-fix.json", observation_render_fix(source, work))
        # The XPolicyLab tree the simulator imports, without its policy packages: each task
        # installs the one it runs (install_policy).
        tree = self.source_path(XPOLICYLAB["id"])
        packages = tuple(f"policy/{path.name}" for path in (tree / "policy").iterdir() if path.is_dir())
        materialize_source(tree, work / "XPolicyLab", exclude=packages)
        return work

    @staticmethod
    def clear_packages(root):
        for package in (root / "policy").iterdir():  # an earlier task's packages
            if package.is_dir():
                shutil.rmtree(package)

    def write_deploy(self, case, path, **keys):
        config = yaml.safe_load(path.read_text()) if path.exists() else {}
        config.update(self.harness_keys(case), action_type=case.metadata["action_type"], **keys)
        path.write_text(yaml.safe_dump(config or {}, sort_keys=False))

    def policy_record(self, service, context):
        return {"policy": service["model"]}

    def execute_task(self, case, service, workspace, attempt_dir, context, timeout_seconds):
        own = str(self.options.get("simulator_gpu", 1))
        if not self.options.get("simulator_gpu_pool"):
            return self.run_task(case, service, workspace, attempt_dir, context, timeout_seconds, own)
        gpu = SIMULATOR_GPUS.acquire(own, gpu_ids(self.options["simulator_gpu_pool"]))
        if gpu != own:
            supervision.notify(context, f"{case.id}: GPU {own} lost its Vulkan device earlier in this process; "
                                        f"the simulator runs on GPU {gpu}")
        lost = False
        try:
            return self.run_task(case, service, workspace, attempt_dir, context, timeout_seconds, gpu)
        except (CommandFailed, TimeoutError, supervision.ResourcePressure) as error:
            # Isaac's crash notice lists "out of memory" among the reasons of every lost device, so
            # supervision may report a lost device as resource pressure: read the command's own error.
            lost = lost_device(error.__cause__ or error, attempt_dir)
            raise
        finally:
            SIMULATOR_GPUS.release(gpu, lost)
            atomic_json(attempt_dir / "simulator_gpu.json", {"assigned": own, "used": gpu, "lost_device": lost})

    def run_task(self, case, service, workspace, attempt_dir, context, timeout_seconds, gpu):
        """One native task with its simulator on ``gpu``."""
        native_id = "worldaakit-" + attempt_dir.name
        action_type = case.metadata["action_type"]
        policy = self.install_policy(case, service, context, workspace / "XPolicyLab")
        address = urlsplit(service["url"])  # the simulator's policy server arguments: the lane's channel
        paths = [workspace, workspace / "XPolicyLab", *python_paths(self.runtime.python_paths, workspace)]
        environment = {"PYTHONPATH": os.pathsep.join(map(str, paths)),
                       "CUDA_VISIBLE_DEVICES": gpu,
                       "OMNI_KIT_ACCEPT_EULA": "YES", "PYTHONUNBUFFERED": "1", "ROBODOJO_ROOT": str(workspace),
                       "ROBODOJO_RUN_ID": native_id, "ROBODOJO_EVAL_BATCH": "true",
                       "ROBODOJO_WS_REQUEST_TIMEOUT_S": str(self.options.get("request_timeout_seconds", 900)),
                       "EVAL_NUM": str(case.metadata["episodes"]), "NVCC_PREPEND_FLAGS": ""}
        if self.options.get("vulkan_compat"):
            settings = json.loads((self.path("vulkan_compat") / "environment.json").read_text())
            allowed = {"MASSWORLD_ISAAC51_VULKAN_COMPAT", "VK_KHRONOS_PROFILES_PROFILE_NAME",
                       "VK_KHRONOS_PROFILES_SIMULATE_CAPABILITIES", "VK_KHRONOS_PROFILES_DEBUG_REPORTS",
                       "VK_KHRONOS_PROFILES_PROFILE_DIRS", "VK_ADD_IMPLICIT_LAYER_PATH", "XDG_DATA_DIRS"}
            if set(settings) - allowed:
                raise ValueError("unexpected Vulkan compatibility environment setting")
            environment.update(settings)
        kit_args = "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
        if self.options.get("isaac_asset_mirror"):
            environment["WORLDAAKIT_ISAAC_ASSET_ALIASES"] = str(asset_mirror_config(self.path("isaac_asset_mirror"), attempt_dir))
        if self.options.get("isaac_extension_cache"):
            extensions = str(self.path("isaac_extension_cache"))
            if any(c.isspace() for c in extensions):
                raise ValueError("Isaac extension cache path cannot contain whitespace (IsaacLab kit_args uses split)")
            kit_args += " --ext-folder " + extensions
        arguments = [str(workspace / "src/eval_client/main.py"), "--task_name", case.id,
                     "--env_cfg_type", case.metadata["environment_config"], "--num_envs", str(self.num_envs()),
                     "--enable_cameras", "--kit_args=" + kit_args,
                     "--device_id", "0", "--policy_name", policy, "--port", str(address.port),
                     "--protocol", "ws", "--policy_server_url", service["url"],
                     "--additional_info", f"ckpt_name={CKPT_NAME},action_type={action_type}", "--seed", str(case.metadata["seed"]),
                     "--host", address.hostname, "--headless"]
        if self.options.get("isaac_isolation_root") and not self.options.get("batch_cache_dir"):
            kit_args, kit_env = isolated_kit(self.options["isaac_isolation_root"],
                str(context.work_dir) + ":" + case.id, attempt_dir)
            environment.update(kit_env)
            offset = next(i for i, value in enumerate(arguments) if value.startswith("--kit_args="))
            arguments[offset] += " " + " ".join(kit_args)
        if self.options.get("diagnostic_trace"):
            environment["WORLDAAKIT_ROBODOJO_TRACE"] = str(attempt_dir / "physics-trace")
        if self.options.get("batch_cache_dir"):
            return run_managed(self, case, self.recovery_lane(service, context, policy), workspace, attempt_dir,
                               context, timeout_seconds, environment, arguments, render_fix=self.render_fix(context),
                               refine=lambda error: self.refine(error, case, context))
        # Without sealed batches the whole task is the unit the native harness can repeat.
        mode = supervision.settings(self.options)
        accounting = mode["abnormal_episodes"] == "fail"
        attempts = mode["abnormal_attempts"] if accounting else 1
        state = getattr(context, "state_dir", None)
        # Failed attempts of the task count across runs, per benchmark version and policy.
        ledger = supervision.AttemptLedger(
            Path(state("abnormal-attempts")) / digest({"benchmark": self.id,
                                                       **self.policy_record(service, context)})[:32]
            if accounting and callable(state) else None, run=str(getattr(context, "run_dir", attempt_dir)))
        started, unit, runs = time.monotonic(), f"{case.id}-task", []

        def simulate(attempt):
            remaining = timeout_seconds - (time.monotonic() - started)
            if remaining <= 0:
                raise supervision.DeadlineExhausted("RoboDojo task deadline exhausted")
            # A retry is a native run of its own: nothing of the failed one is resumed.
            runs.append(native_id if attempt == 1 else f"{native_id}-retry{attempt}")
            if self.layout_range(case) is not None:
                self.restrict_layouts(case, policy, workspace, runs[-1])
            try:
                return context.command(
                    audited_entry(arguments, attempt_dir / "simulator_imports.json", hooks=self.hooks),
                    runtime=self.runtime_id, python=True, cwd=workspace,
                    environment={**environment, "ROBODOJO_RUN_ID": runs[-1]},
                    name="task-" + case.id + "-simulator", timeout_seconds=remaining)
            except TimeoutError as error:
                # Only the task's remaining time bounds this command: no failure of the unit.
                if supervision.classify(error) == supervision.TIMEOUT:
                    raise supervision.DeadlineExhausted(str(error)) from error
                raise self.refine(error, case, context) if accounting else error
            except CommandFailed as error:
                raise self.refine(error, case, context) if accounting else error

        def failed(attempt, error):
            if accounting:
                supervision.notify(context, f"{case.id}: {supervision.classify(error)} "
                                            f"(failed attempt {len(ledger.records(unit))} of {attempts} allowed)")

        completed, abnormal = supervision.supervise(simulate, unit=unit, attempts=attempts, ledger=ledger, failed=failed)
        if abnormal is not None:
            if accounting:
                mark_abnormal(attempt_dir, unit, None, abnormal, proved=False)
            raise abnormal.error
        self.proved = True  # a native task: this lane works
        atomic_json(attempt_dir / "simulator_exit.json", {
            "returncode": completed.returncode, "duration_seconds": completed.duration_seconds,
            "stdout": completed.stdout, "stderr": completed.stderr,
        })
        result = (workspace / "eval_result/RoboDojo" / case.id / policy / case.metadata["environment_config"]
                  / f"{case.metadata['seed']}_ckpt_name={CKPT_NAME},action_type={action_type}" / runs[-1] / "_result.json")
        result.write_text(json.dumps({**json.loads(result.read_text()), **self.policy_record(service, context)}, indent=2))
        return result

    def refine(self, error, case, context):
        """What supervision is told about a failed simulator command: its cause as far as its
        output shows it (``supervision.diagnose``). A failure the crash-class accounting claims is
        left to it."""
        kinds = self.accounted_classes(case.id)
        if kinds and self.crash(error, context, kinds):
            return error
        return supervision.diagnose(error)

    def abnormal_rows(self, value, case):
        """The rows of a task the shared policy accounted: its native prefix, then one labelled
        failure per episode slot the abnormal unit left unresolved. In a round case each slot is a
        layout of its range without a native outcome, keyed like a native row of that layout."""
        rows, detail = list(value.get("native_rows", ())), value.get("accounted_failure", {})
        expected, layouts = case.metadata["episodes"], self.layout_range(case)
        if (value.get("schema") != 1 or value.get("benchmark") != "robodojo" or value.get("task") != case.id
                or value.get("definition") != case.metadata or detail.get("policy") != supervision.POLICY
                or not detail.get("kind") or value.get("native_rows_sha256") != digest(rows)
                or type(value.get("failed_episodes")) is not int or value["failed_episodes"] < 1
                or value["failed_episodes"] != expected - len(rows)
                or len({row["episode_id"] for row in rows}) != len(rows)
                or any(row.get("task") != case.id or type(row.get("success")) is not bool or row.get("failure_kind")
                       or (layouts is not None and row.get("layout_id") not in layouts) for row in rows)):
            raise ValueError("RoboDojo abnormal accounting identity, counts or native prefix changed")
        if layouts is not None:
            done = {row["layout_id"] for row in rows}
            missing = [layout for layout in layouts if layout not in done]
        for index in range(value["failed_episodes"]):
            layout = None if layouts is None else missing[index]
            rows.append({"benchmark": "robodojo", "task": case.id, "dimension": case.metadata["dimension"],
                         "episode_id": f"{case.id}/abnormal-unresolved-{index:05d}" if layout is None
                         else f"{case.id}/layout-{layout}", "seed": case.metadata["seed"],
                         "layout_id": layout, "success": False, "episode_return": 0.0, "episode_length": None,
                         "source": "failure_accounting", "failure_kind": detail["kind"],
                         "accounting_policy": supervision.POLICY, "native_observation": False})
        return rows

    def validate_result(self, path, case):
        value = path if isinstance(path, dict) else json.loads(Path(path).read_text())
        if value.get("accounting_policy") == supervision.POLICY:
            if supervision.settings(self.options)["abnormal_episodes"] == "raise":
                raise ValueError("abnormal_episodes=raise cannot reuse episodes recorded as abnormal")
            return self.abnormal_rows(value, case)
        if "accounting_policy" in value and value.get("evidence", {}).get("kind") not in self.accounted_classes(case.id):
            raise ValueError("strict RoboDojo evaluation cannot reuse failure-accounted episodes")
        if "accounting_policy" in value and value.get("definition") != case.metadata:
            raise ValueError("RoboDojo accounting definition differs from the case")
        return parse_robodojo_result(path, task=case.id, expected=case.metadata["episodes"],
                                    dimension=case.metadata["dimension"], seed=case.metadata["seed"],
                                    layouts=self.layout_range(case))

    def account_execution_failure(self, error, case, service, attempt_dir, context):
        # A crash class this task opted into (CUDA 700 first) keeps its own accounting and record.
        output = self.account_crash(error, case, service, attempt_dir, context)
        if output is not None:
            return output
        return self.account_abnormal(error, case, service, attempt_dir, context)

    def account_abnormal(self, error, case, service, attempt_dir, context):
        """Score a task whose unit (a batch, or the whole task without sealed batches) failed all
        its supervised attempts: its validated native prefix is kept and every remaining episode
        slot is a labelled failure of the shared policy. The native queue cannot skip a batch, so
        the lane must have proved itself first: by a native batch or task earlier in this run, or
        by an earlier run in which the unit failed too. Otherwise the lane is the suspect."""
        marker = attempt_dir / ABNORMAL
        if supervision.settings(self.options)["abnormal_episodes"] != "fail" or not marker.is_file():
            return None
        unit = json.loads(marker.read_text())
        if unit["error"] != str(error):
            return None
        # An API gateway that gave up says nothing about the unit, in this run or an earlier one.
        confirmed = unit["confirmed"] and unit["kind"] != supervision.API
        if not (confirmed or unit["proved"] or self.proved):
            raise supervision.LaneFault(
                f"{case.id}: {unit['unit']} failed {unit['attempts']} attempts ({unit['kind']}); no earlier run "
                "confirms it and this lane has not completed a native batch or task in this run, so nothing is "
                "counted. Check this lane's GPU and model service, then run again: a unit that fails again is "
                "counted as failures.") from error
        recorded = attempt_dir / "native-prefix.json"
        prefix = json.loads(recorded.read_text()) if recorded.is_file() else {"rows": [], "batch_records": []}
        for proof in prefix["batch_records"]:
            if digest_file(Path(proof["path"])) != proof["sha256"]:
                raise ValueError("sealed native prefix changed before abnormal accounting")
        failed = case.metadata["episodes"] - len(prefix["rows"])
        if failed < 1:
            return None
        detail = {"policy": supervision.POLICY, "kind": unit["kind"], "task": case.id, "unit": unit["unit"],
                  "batch": unit["batch"], "attempts": unit["attempts"], "error": unit["error"][:500],
                  "logs": supervision.evidence(error, attempt_dir / "abnormal-evidence"),
                  "confirmed_by_earlier_run": unit["confirmed"], "native_observation": False,
                  "root_cause": "undetermined"}
        manifest = attempt_dir / "manifest.json"
        value = {"schema": 1, "accounting_policy": supervision.POLICY, "benchmark": "robodojo", "task": case.id,
                 "definition": case.metadata, "native_rows": prefix["rows"],
                 "native_rows_sha256": digest(prefix["rows"]), "failed_episodes": failed, "accounted_failure": detail,
                 "provenance": {"attempt_manifest": str(manifest), "attempt_manifest_sha256": digest_file(manifest),
                                "native_prefix": {k: v for k, v in prefix.items() if k != "rows"}},
                 **self.policy_record(service, context)}
        output = attempt_dir / "abnormal-accounted-result.json"
        atomic_json(output, value)
        supervision.notify(context, f"abnormal episodes scored as failures: {case.id}, {failed} of "
                                    f"{case.metadata['episodes']} episodes from {unit['unit']} "
                                    f"({unit['kind']}, {unit['attempts']} failed attempts)")
        return output

    def crash(self, error, context, kinds):
        """Evidence of the first crash class in ``kinds`` (CUDA 700 first) in the logs of the failed
        command ``error`` names, if any."""
        # Use only the log named by this failed command, not older task attempts.
        _, separator, filename = str(error).partition("; see ")
        if not separator:
            return None
        log = Path(filename)
        if not log.resolve().is_relative_to(context.work_dir.resolve() / "logs"):
            return None
        return crash_evidence(error, [log, log.with_name(log.name.replace(".stderr.log", ".stdout.log")),
                                      log.with_name(log.name.replace(".stdout.log", ".stderr.log"))], kinds)

    def account_crash(self, error, case, service, attempt_dir, context):
        evidence = self.crash(error, context, self.accounted_classes(case.id))
        if evidence is None:
            return None
        # Later outer attempts can reuse command log names. Keep the fatal proof
        # immutable with this accounting artifact instead of depending on them.
        label = "cuda700" if evidence["kind"] == "cuda_700" else evidence["kind"].replace("_", "-")
        evidence_root = attempt_dir / f"{label}-evidence"
        evidence_root.mkdir(exist_ok=True)
        for item in evidence["logs"]:
            source = Path(item["path"])
            snapshot = evidence_root / (item["sha256"] + ".log")
            if not snapshot.exists():
                snapshot.write_bytes(source.read_bytes())
            if digest_file(snapshot) != item["sha256"]:
                raise ValueError(f"{evidence['kind']} evidence changed during capture")
            item.update(original_path=item["path"], path=str(snapshot))
        # The validated native prefix a managed task sealed before failing (_recovery).
        recorded = attempt_dir / "native-prefix.json"
        prefix = json.loads(recorded.read_text()) if recorded.is_file() else {"rows": [], "batch_records": []}
        for proof in prefix["batch_records"]:
            if digest_file(Path(proof["path"])) != proof["sha256"]:
                raise ValueError("sealed native prefix changed before failure accounting")
        manifest = attempt_dir / "manifest.json"
        value = account_task(benchmark="robodojo", task=case.id, definition=case.metadata,
            native_rows=prefix["rows"], evidence=evidence,
            provenance={"attempt_manifest": str(manifest), "attempt_manifest_sha256": digest_file(manifest),
                        "native_prefix": {k: v for k, v in prefix.items() if k != "rows"}})
        value.update(self.policy_record(service, context))
        output = attempt_dir / f"{label}-accounted-result.json"
        atomic_json(output, value)
        return output

    def evaluate(self, cases, predictions, context):
        by_id = {p.case_id: p for p in predictions}
        if len(by_id) != len(predictions) or set(by_id) != {case.id for case in cases}:
            raise ValueError("RoboDojo predictions do not exactly cover selected tasks")
        rows, excluded = [], {}
        for case in cases:
            outcomes = self.validate_result(by_id[case.id].outputs["episodes"].uri, case)
            rows.extend(outcomes)
            # Layouts of a round the native harness excluded (unstable, invalid or abandoned):
            # a whole task replaces them from its spare layouts, a round has none to take.
            layouts = self.layout_range(case)
            if layouts is not None and len(outcomes) < len(layouts):
                done = {row["layout_id"] for row in outcomes}
                excluded[case.id] = [layout for layout in layouts if layout not in done]
        metrics, dimensions = aggregate_robodojo(rows)
        metadata = self.result_metadata(cases, len(rows), 2100)
        failures = failure_statistics(rows)[1]
        cuda_only = failures is not None and "classes" not in failures
        if failures:
            metadata.update(scoring_complete=metadata["protocol_complete"], protocol_complete=False,
                            claim_level="evaluation_with_accounted_failures")
            if cuda_only:
                metadata.update(accounting_policy=POLICY, cuda700_failures=failures)
                metadata["claim_limitations"].append("unresolved CUDA 700 episodes are scored as failures with zero return")
            else:
                metadata.update(accounting_policy=failures["policies"], simulator_failures=failures)
                metadata["claim_limitations"].append(
                    "unresolved episodes of simulator crash classes " + ", ".join(failures["classes"])
                    + " are scored as failures with zero return")
        defects = known_defects([case.id for case in cases])
        if defects:
            metadata["known_simulator_defects"] = defects
        metadata["metric_units"] = {"score": "percent", "success_rate": "fraction"}
        metadata["cuda700_failure_policy"] = self.options.get("cuda700_failure_policy", "error")
        metadata["action_type"] = self.action_type
        metadata["num_envs"] = self.options.get("num_envs", 10)
        metadata["gpu_placement"] = "colocated" if self.options.get("colocate_policy_simulator") is True else "separate"
        if self.crash_classes():
            metadata["simulator_failure_classes"] = list(self.crash_classes())
            metadata["simulator_failure_tasks"] = self.options.get("simulator_failure_tasks", "known")
        # Rows of the shared policy make the evaluation report every accounted row, crash-class rows
        # included; an evaluation with crash-class rows alone reports as it always did.
        abnormal = (supervision.abnormal_statistics(rows)
                    if any(row.get("accounting_policy") == supervision.POLICY for row in rows) else None)
        if abnormal:
            metrics.update(native_episodes=float(abnormal["native_episodes"]),
                           abnormal_episodes=float(abnormal["failed_episodes"]), abnormal_ratio=abnormal["ratio"])
            metadata.setdefault("scoring_complete", metadata["protocol_complete"])
            metadata.update(protocol_complete=False, claim_level="evaluation_with_accounted_failures",
                            accounting_policy=abnormal["policies"], abnormal_episodes=abnormal)
            metadata["claim_limitations"].append(
                "episodes left unresolved by a simulator batch that failed every allowed attempt are scored as failures")
            if failures:
                failures["native_episodes"] = abnormal["native_episodes"]
        if cuda_only:
            print(f"CUDA 700 counted as failure: tasks={failures['failed_tasks']}, "
                  f"episodes={failures['failed_episodes']}; native episodes={failures['native_episodes']}",
                  file=sys.stderr, flush=True)
        elif failures:
            classes = ", ".join(f"{k}={n}" for k, n in failures["classes"].items())
            print(f"Simulator crash counted as failure: tasks={failures['failed_tasks']}, "
                  f"episodes={failures['failed_episodes']} ({classes}); native episodes={failures['native_episodes']}",
                  file=sys.stderr, flush=True)
        if abnormal:
            supervision.report_abnormal(context, abnormal, supervision.settings(self.options)["abnormal_warn_ratio"])
        if excluded:
            metadata["native_excluded_layouts"] = excluded
            metadata["claim_limitations"].append("layouts of a round the native harness excluded have no outcome")
            print(f"Native excluded layouts without outcome: tasks={len(excluded)}, "
                  f"layouts={sum(map(len, excluded.values()))}", file=sys.stderr, flush=True)
        artifacts = save_episode_results(context, rows, {"metrics": metrics, "dimensions": dimensions, **metadata})
        return EvaluationResult(metrics=metrics, samples=tuple(rows), artifacts=artifacts, metadata=metadata)


def observation_render_fix(source, work):
    """Apply RoboDojo commit e363e26 to the run view ``work`` of ``source``; return its proof."""
    files = {}
    for relative, apply in ((_capture_render.OBS_MANAGER, _capture_render.patch_obs_manager),
                            (_capture_render.EVAL_ENV, _capture_render.patch_eval_env)):
        try:
            apply(work / relative)
        except SystemExit as error:
            raise ValueError(f"observation render fix: {error}") from None
        files[str(relative)] = {"before": digest_file(source / relative), "after": digest_file(work / relative)}
    return {"upstream_commit": "RoboDojo:e363e26", "files": files,
            "patch_source_sha256": digest_file(Path(_capture_render.__file__))}
