"""Cosmos 3 Edge, Nano and Super action policies across LIBERO, RoboDojo, and RoboTwin.

One ID per architecture; the bound protocol selects the backend and runtime:
- LIBERO (`robot.libero.osc_pose`): cosmos-framework's LIBERO action server.
- RoboDojo / RoboTwin (`robot.robodojo.joint`, `robot.robotwin.joint`): FluxVLA or cosmos-framework
  action world-model inference (single GPU or two-rank FSDP for Super).

`setup` fetches the pinned FluxVLA and cosmos-framework sources; `flux_source` and `framework_source`
replace them with a local checkout. Checkpoints, bindings, configs, and normalization statistics are
passed via options.
"""

from dataclasses import replace
import json
from pathlib import Path

from worldaakit.adapter import ModelAdapter
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.io import digest_file
from worldaakit.models._backends.cosmos3_policy.libero.binding import RELEASES as LIBERO_RELEASES
from worldaakit.models._backends.cosmos3_policy import PATCHES
from worldaakit.models._shared.control import frame
from worldaakit.models._shared.libero_actions import convert_action
from worldaakit.models._shared.xpolicylab import policy_endpoint
from worldaakit.options import Option
from worldaakit.protocols.robot import (
    CAMERAS,
    ROBOT_LIBERO_OSC_POSE,
    ROBOT_ROBODOJO_JOINT,
    ROBOT_ROBOTWIN_JOINT,
)
from worldaakit.runtime import Runtime

LIBERO_OSC = ROBOT_LIBERO_OSC_POSE.name
DOJO = ROBOT_ROBODOJO_JOINT.name
TWIN = ROBOT_ROBOTWIN_JOINT.name

# Pinned upstream sources: FluxVLA with lazy optional policy imports, and cosmos-framework.
FLUXVLA_SOURCE = {"id": "fluxvla", "url": "https://github.com/FluxVLA/FluxVLA.git",
                  "revision": "cd9206a0f7de7be7623a3a3617f706177468033d",
                  "patches": [PATCHES / "fluxvla-optional-imports.patch"]}
COSMOS_FRAMEWORK = {"id": "cosmos-framework", "url": "https://github.com/NVIDIA/cosmos-framework.git",
                    "revision": "f44bc4775e748a7c61abc1c4a919c9449d1e5985"}
# Option that replaces each pinned source with a local checkout.
LOCAL_SOURCES = {"fluxvla": "flux_source", "cosmos-framework": "framework_source"}
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "WANDB_MODE": "disabled", "TOKENIZERS_PARALLELISM": "false"}
OPTIONS = {
    "checkpoint": Option(path=True, description=(
        "FluxVLA: the weights file (model.pt, .safetensors, or on RoboTwin a training.pt); "
        "cosmos-framework: the distributed checkpoint directory (e.g. a BF16 export's model/)")),
    "binding": Option(path=True, description=(
        "LIBERO: prepared binding.json; FluxVLA RoboDojo: model-config.json + eval-config.json "
        "or a released run directory; FluxVLA RoboTwin: model-config.json + dataset-config.json + "
        "normalization.json; cosmos-framework: native-config.yaml + normalization.json")),
    "release": Option(str, description="LIBERO native weight release; defaults to the checkpoint binding"),
    "statistics": Option(path=True, description=(
        "FluxVLA RoboDojo: dataset_statistics.json (default: in a released run directory, else beside the checkpoint)")),
    "deterministic": Option(bool, description="FluxVLA RoboDojo: torch deterministic algorithms (Edge: on, Nano: off)"),
    "flux_source": Option(path=True, description="FluxVLA: a local FluxVLA tree instead of the pinned source"),
    "framework_source": Option(path=True, description="cosmos-framework: a local tree instead of the pinned source"),
    "tokenizer": Option(path=True, description="cosmos-framework: the text tokenizer the checkpoint was trained with"),
    "domain_id": Option(int, description="cosmos-framework: the training domain (Edge RoboTwin 11, Super RoboTwin 21, "
                                         "Super RoboDojo 31)"),
    "checksums": Option(path=True, description="cosmos-framework two-rank: the export's per-shard checksums to verify"),
    "library_path": Option(str, scope="runtime", description="directories put first on the policy's LD_LIBRARY_PATH"),
}


def _osc_actions(actions):
    return [convert_action(row, "rot6d") for row in actions]


_LIBERO_ENDPOINTS = {
    LIBERO_OSC: ROBOT_LIBERO_OSC_POSE.endpoint(stateful=False, constraints={"policy_rng": "per_call_seed"}),
}
_EDGE_LIBERO_RELEASES = frozenset(name for name in LIBERO_RELEASES if name.startswith("cosmos3-edge-"))


class _Cosmos3Policy(ModelAdapter):
    """Common pieces: the bound backend's runtime with the optional library path."""

    tags = ("control", "closed-loop")
    endpoint_aliases = {"policy": None}

    def runtime_for_run(self):
        runtime = self.runtime
        for source in runtime.sources:
            option = LOCAL_SOURCES.get(source["id"])
            if option and self.options.get(option):
                pinned, local = "{source:%s}" % source["id"], "{%s}" % option
                runtime = replace(runtime, sources=tuple(s for s in runtime.sources if s["id"] != source["id"]),
                                  python_paths=tuple(path.replace(pinned, local) for path in runtime.python_paths),
                                  import_roots={name: path.replace(pinned, local)
                                                for name, path in runtime.import_roots.items()})
        if self.options.get("library_path"):
            runtime = replace(runtime, variables={**runtime.variables, "LD_LIBRARY_PATH": self.options["library_path"]})
        return runtime

    def answer(self, request, port, value, **provenance):
        return ArtifactBundle(case_id=request.case_id, request_id=request.id,
                              outputs={port: Artifact.value("core.action", value)},
                              provenance={"model": self.id, **provenance})

    def stat(self, name):
        path = self.path(name).resolve()
        info = path.stat()
        return {"path": str(path), "bytes": info.st_size, "mtime_ns": info.st_mtime_ns}


# ------------------------------------------------------------------------------------------- LIBERO

LIBERO_RUNTIME = Runtime(
    environment="worldaakit-cosmos3-libero",
    imports=("torch", "PIL", "scipy", "flash_attn_3_nv", "cosmos_framework.scripts.action_policy_server_libero"),
    python_paths=("{framework_source}",),
    import_roots={"cosmos_framework": "{framework_source}/cosmos_framework"},
    variables={"I4_ATTN_BACKENDS": "flash3", "COSMOS_TRAINING": "0", "COSMOS_INTERNAL": "0", "COSMOS_SMOKE": "0",
               **OFFLINE, "PYTHONDONTWRITEBYTECODE": "1"},
    assets=("{binding}", "{framework_source}/cosmos_framework/scripts/action_policy_server_libero.py"),
    cwd="{framework_source}",
)


class _LiberoPolicy(_Cosmos3Policy):
    """cosmos-framework LIBERO action policy, run from its prepared binding file."""

    default_release: str | None = None
    allowed_releases: frozenset[str] | None = None
    runtime = LIBERO_RUNTIME

    def runtime_for_run(self):
        runtime = super().runtime_for_run()
        overlay = Path(json.loads(self.path("binding").read_text())["attention"]["root"])
        return replace(runtime, python_paths=(str(overlay), *runtime.python_paths))

    def release_id(self, binding):
        release = self.options.get("release", self.default_release or binding["model_id"])
        if self.allowed_releases is not None and release not in self.allowed_releases:
            raise ValueError(f"{self.id}: the binding belongs to a different Cosmos 3 architecture")
        return release

    def start(self, context):
        super().start(context)
        path = self.path("binding")
        binding = json.loads(path.read_text())
        release_id = self.release_id(binding)
        if release_id not in LIBERO_RELEASES:
            raise ValueError(f"{self.id}: unknown Cosmos 3 LIBERO release {release_id!r}")
        release = LIBERO_RELEASES[release_id]
        if binding["model_revision"] != release.revision or (
                release.checkpoint == "dcp" and binding["model_id"] != release_id):
            raise ValueError(f"{self.id}: the binding belongs to a different Cosmos 3 LIBERO release")
        if release.training_nodes:
            if self.path("framework_source").resolve() != Path(binding["framework_source"]).resolve():
                raise ValueError(f"{self.id}: framework_source differs from the verified binding")
            if context.world_size != release.world_size:
                raise ValueError(f"{self.id}: requires {release.world_size} model rank(s)")
        from ._backends.cosmos3_policy.libero.policy import Policy

        ranks = {"rank": context.rank} if release.world_size > 1 else {}
        self.policy = Policy(release_id, path, Path(context.work_dir) / "cosmos3-libero", **ranks)

    def content_identity(self):
        return self.policy.identity

    def predict(self, request):
        actions = _osc_actions(self.policy.infer(request.inputs))
        return self.answer(request, "actions", actions, identity=self.policy.identity)


# ------------------------------------------------------------------------------------------ FluxVLA

FLUXVLA = Runtime(
    environment="worldaakit-cosmos3-fluxvla", imports=("torch", "torchvision", "numpy", "PIL", "fluxvla"),
    sources=(FLUXVLA_SOURCE,), python_paths=("{source:fluxvla}",), import_roots={"fluxvla": "{source:fluxvla}/fluxvla"},
    assets=("{binding}", "{checkpoint}"), variables={**OFFLINE, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
)


class _FluxVLARoboDojo(_Cosmos3Policy):
    """FluxVLA on RoboDojo: a 32-step joint chunk per running environment, in slot order, sampled
    from the process's torch generators (``torch_rng_v1``; the stream continues across episodes)."""

    deterministic = False
    runtime = FLUXVLA

    def statistics(self):
        if self.options.get("statistics"):
            return self.path("statistics")
        binding = self.path("binding")
        return (binding if (binding / "config.json").is_file() else self.path("checkpoint").parent) / "dataset_statistics.json"

    def runtime_for_run(self):
        runtime = super().runtime_for_run()
        return replace(runtime, assets=(*runtime.assets, "{statistics}")) if self.options.get("statistics") else runtime

    def start(self, context):
        super().start(context)
        from ._backends.cosmos3_policy.fluxvla import RoboDojoPolicy

        deterministic = self.options.get("deterministic", self.deterministic)
        binding, statistics = self.path("binding"), self.statistics()
        self.policy = RoboDojoPolicy(binding, self.path("checkpoint"), statistics, deterministic=deterministic)
        configs = [binding / name for name in ("config.json", "model-config.json", "eval-config.json")]
        self.identity = {"checkpoint": self.stat("checkpoint"), "statistics_sha256": digest_file(statistics),
                         "configs": {path.name: digest_file(path) for path in configs if path.is_file()},
                         "deterministic": deterministic}

    def content_identity(self):
        return self.identity

    def reset(self, session_id):
        pass  # every call answers whole chunks; the sampling stream continues

    def sampling_state(self, restore=None):
        from ._backends.cosmos3_policy.codec import torch_rng_state

        return torch_rng_state(restore)

    def predict(self, request):
        from ._backends.cosmos3_policy.codec import plain, unpack_joints

        inputs = request.inputs
        observations = [{"instruction": instruction, "state": state,
                         "vision": {camera: frame(inputs[camera][index]) for camera in CAMERAS}}
                        for index, (state, instruction) in enumerate(zip(inputs["state"].data, inputs["instruction"].data,
                                                                         strict=True))]
        chunks = self.policy.act(observations)
        return self.answer(request, "joint_actions", plain([unpack_joints(chunk) for chunk in chunks]))


class _FluxVLARoboTwin(_Cosmos3Policy):
    """FluxVLA on RoboTwin: one joint step per call from 32-step chunks sampled from the process's
    torch generators (``torch_rng_v1``)."""

    runtime = replace(FLUXVLA, assets=tuple(f"{{binding}}/{name}" for name in (
        "model-config.json", "dataset-config.json", "normalization.json")) + ("{checkpoint}",))

    def start(self, context):
        super().start(context)
        from ._backends.cosmos3_policy.codec import ChunkQueue
        from ._backends.cosmos3_policy.fluxvla import RoboTwinPolicy

        binding = self.path("binding")
        self.queue = ChunkQueue(RoboTwinPolicy(binding, self.path("checkpoint")))
        self.identity = {"checkpoint": self.stat("checkpoint"), "configs": {
            name: digest_file(binding / name) for name in ("model-config.json", "dataset-config.json", "normalization.json")}}

    def content_identity(self):
        return self.identity

    def reset(self, session_id):
        self.queue.reset()

    def sampling_state(self, restore=None):
        from ._backends.cosmos3_policy.codec import torch_rng_state

        return torch_rng_state(restore)

    def predict(self, request):
        return self.answer(request, "joint_action", self.queue.step(twin_inputs(request)).tolist())


def twin_inputs(request):
    inputs = {name: artifact.data for name, artifact in request.inputs.items()}
    inputs.update({name: frame(request.inputs[name]) for name in ("head_image", "left_wrist_image", "right_wrist_image")})
    return inputs


# --------------------------------------------------------------------------------- cosmos-framework

NATIVE = Runtime(
    environment="worldaakit-cosmos3-framework", imports=("torch", "torchvision", "numpy", "PIL", "cosmos_framework"),
    sources=(COSMOS_FRAMEWORK,), python_paths=("{source:cosmos-framework}",),
    import_roots={"cosmos_framework": "{source:cosmos-framework}/cosmos_framework"},
    assets=("{binding}/native-config.yaml", "{binding}/normalization.json", "{checkpoint}", "{tokenizer}"),
    variables=OFFLINE,
)


class _Native(_Cosmos3Policy):
    """cosmos-framework inference with a numpy PCG64 seed stream (seed 0, ``numpy_pcg64_v1``):
    one seed per generated chunk. ``pair`` runs a two-rank FSDP group on the session's two GPUs."""

    recipe: str
    domain: int
    pair = False
    runtime = NATIVE

    def runtime_for_run(self):
        runtime = super().runtime_for_run()
        return replace(runtime, assets=(*runtime.assets, "{checksums}")) if self.options.get("checksums") else runtime

    def start(self, context):
        super().start(context)
        import numpy as np

        from ._backends.cosmos3_policy.native import LocalEngine, PairEngine

        binding = self.path("binding")
        domain = self.options.get("domain_id", self.domain)
        spec = {"recipe": self.recipe, "checkpoint": str(self.path("checkpoint")),
                "config": str(binding / "native-config.yaml"), "normalization": str(binding / "normalization.json"),
                "tokenizer": str(self.path("tokenizer")), "domain_id": domain,
                "checksums": str(self.path("checksums")) if self.options.get("checksums") else None}
        directory = Path(context.work_dir) / "cosmos3-policy"
        self.engine = (PairEngine if self.pair else LocalEngine)(spec, directory)
        self.rng = np.random.default_rng(0)
        self.identity = {"checkpoint": str(self.path("checkpoint").resolve()), "domain_id": domain,
                         "tokenizer": str(self.path("tokenizer").resolve()),
                         "configs": {name: digest_file(binding / name) for name in ("native-config.yaml", "normalization.json")},
                         "sampler": {"sampler": "unipc", "num_steps": 4, "guidance": 3., "shift": 5.},
                         "ranks": 2 if self.pair else 1}

    def content_identity(self):
        return self.identity

    def sampling_state(self, restore=None):
        from ._backends.cosmos3_policy.codec import pcg64_state

        return pcg64_state(self.rng, restore)

    def close(self):
        if getattr(self, "engine", None) is not None:
            self.engine.close()
            self.engine = None
        super().close()


class _NativeRoboTwin(_Native):
    recipe = "robotwin"

    def start(self, context):
        super().start(context)
        from ._backends.cosmos3_policy.codec import ChunkQueue, twin_seed

        self.queue = ChunkQueue(lambda inputs: self.engine(inputs, twin_seed(self.rng)))

    def reset(self, session_id):
        self.queue.reset()

    def predict(self, request):
        return self.answer(request, "joint_action", self.queue.step(twin_inputs(request)).tolist())


class _NativeRoboDojo(_Native):
    recipe = "robodojo"

    def reset(self, session_id):
        pass  # every call answers whole chunks; the seed stream continues

    def predict(self, request):
        from ._backends.cosmos3_policy.codec import dojo_seed, plain, unpack_joints

        inputs = request.inputs
        requests = []
        for index, instruction in enumerate(inputs["instruction"].data):
            observation = {"prompt": instruction, "head_image": frame(inputs["cam_head"][index]),
                           "left_wrist_image": frame(inputs["cam_left_wrist"][index]),
                           "right_wrist_image": frame(inputs["cam_right_wrist"][index])}
            requests.append((observation, dojo_seed(self.rng)))
        chunks = [self.engine(observation, seed) for observation, seed in requests]
        return self.answer(request, "joint_actions", plain([unpack_joints(chunk) for chunk in chunks]),
                           seeds=[seed for _, seed in requests])


# ------------------------------------------------------------------------------------------ families

class Cosmos3EdgePolicy(_Cosmos3Policy):
    """Cosmos 3 Edge action policy across LIBERO, RoboDojo (FluxVLA), and RoboTwin (cosmos-framework)."""

    id = "cosmos3-edge-policy"
    name = "Cosmos 3 Edge action policy"
    endpoints = {
        **_LIBERO_ENDPOINTS,
        DOJO: policy_endpoint("joint", "torch_rng_v1", batch=True),
        TWIN: ROBOT_ROBOTWIN_JOINT.endpoint(constraints={"policy_rng": "numpy_pcg64_v1"}),
    }
    options = {name: OPTIONS[name] for name in (
        "checkpoint", "binding", "release", "statistics", "deterministic", "flux_source",
        "framework_source", "tokenizer", "domain_id", "library_path",
    )}

    @classmethod
    def implementation_for(cls, protocol):
        return {
            LIBERO_OSC: Cosmos3EdgeLibero,
            DOJO: Cosmos3EdgeRoboDojo,
            TWIN: Cosmos3EdgeRoboTwin,
        }[protocol]


class Cosmos3EdgeLibero(_LiberoPolicy, Cosmos3EdgePolicy):
    name = "Cosmos 3 Edge LIBERO"
    allowed_releases = _EDGE_LIBERO_RELEASES


class Cosmos3EdgeRoboDojo(_FluxVLARoboDojo, Cosmos3EdgePolicy):
    name = "Cosmos 3 Edge RoboDojo (FluxVLA)"
    deterministic = True


class Cosmos3EdgeRoboTwin(_NativeRoboTwin, Cosmos3EdgePolicy):
    name = "Cosmos 3 Edge RoboTwin (cosmos-framework, one GPU)"
    domain = 11


class Cosmos3NanoPolicy(_Cosmos3Policy):
    """Cosmos 3 Nano action policy across LIBERO (cosmos-framework), RoboDojo, and RoboTwin (FluxVLA)."""

    id = "cosmos3-nano-policy"
    name = "Cosmos 3 Nano action policy"
    endpoints = {
        **_LIBERO_ENDPOINTS,
        DOJO: policy_endpoint("joint", "torch_rng_v1", batch=True),
        TWIN: ROBOT_ROBOTWIN_JOINT.endpoint(constraints={"policy_rng": "torch_rng_v1"}),
    }
    options = {name: OPTIONS[name] for name in (
        "checkpoint", "binding", "release", "statistics", "deterministic", "flux_source",
        "framework_source", "library_path",
    )}

    @classmethod
    def implementation_for(cls, protocol):
        return {
            LIBERO_OSC: Cosmos3NanoLibero,
            DOJO: Cosmos3NanoRoboDojo,
            TWIN: Cosmos3NanoRoboTwin,
        }[protocol]


class Cosmos3NanoLibero(_LiberoPolicy, Cosmos3NanoPolicy):
    name = "Cosmos 3 Nano LIBERO"
    default_release = "cosmos3-nano-liberoall"


class Cosmos3NanoRoboDojo(_FluxVLARoboDojo, Cosmos3NanoPolicy):
    name = "Cosmos 3 Nano RoboDojo (FluxVLA)"


class Cosmos3NanoRoboTwin(_FluxVLARoboTwin, Cosmos3NanoPolicy):
    name = "Cosmos 3 Nano RoboTwin (FluxVLA)"


class Cosmos3SuperPolicy(_Cosmos3Policy):
    """Cosmos 3 Super action policy across LIBERO, RoboDojo, and RoboTwin (two-rank FSDP)."""

    id = "cosmos3-super-policy"
    name = "Cosmos 3 Super action policy"
    endpoints = {
        **_LIBERO_ENDPOINTS,
        DOJO: policy_endpoint("joint", "numpy_pcg64_v1", batch=True),
        TWIN: ROBOT_ROBOTWIN_JOINT.endpoint(constraints={"policy_rng": "numpy_pcg64_v1"}),
    }
    options = {name: OPTIONS[name] for name in (
        "checkpoint", "binding", "release", "framework_source", "tokenizer", "domain_id",
        "checksums", "library_path",
    )}

    @classmethod
    def implementation_for(cls, protocol):
        return {
            LIBERO_OSC: Cosmos3SuperLibero,
            DOJO: Cosmos3SuperRoboDojo,
            TWIN: Cosmos3SuperRoboTwin,
        }[protocol]


class Cosmos3SuperLibero(_LiberoPolicy, Cosmos3SuperPolicy):
    name = "Cosmos 3 Super LIBERO (two ranks)"
    default_release = "cosmos3-super-selftrained-liberoall-iter5000-ema"
    runtime = replace(LIBERO_RUNTIME, launcher="torchrun", gpus_per_replica=2, fail_fast=True)


class Cosmos3SuperRoboDojo(_NativeRoboDojo, Cosmos3SuperPolicy):
    name = "Cosmos 3 Super RoboDojo (cosmos-framework, two ranks)"
    domain, pair = 31, True


class Cosmos3SuperRoboTwin(_NativeRoboTwin, Cosmos3SuperPolicy):
    name = "Cosmos 3 Super RoboTwin (cosmos-framework, two ranks)"
    domain, pair = 21, True


__all__ = ["Cosmos3EdgePolicy", "Cosmos3NanoPolicy", "Cosmos3SuperPolicy"]
