"""The released OpenWAM-alpha policies: LIBERO (native EEF10 actions), RoboTwin and RoboDojo."""

from dataclasses import replace
import os
from pathlib import Path

import yaml

from worldaakit.protocols.robot import ROBOT_LIBERO_OSC_POSE, ROBOT_ROBOTWIN_EEF
from worldaakit.adapter import ModelAdapter
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.harness.recovery import verified_checkpoint
from worldaakit.io import digest_file
from worldaakit.models._shared.xpolicylab import XPOLICYLAB_POLICIES, XPolicyLabModel, policy_endpoint
from worldaakit.options import Option
from worldaakit.runtime import Runtime


# The released OpenWAM source its policy server (scripts/deploy.py) runs from.
OPENWAM = {"id": "openwam", "url": "https://github.com/OpenWAM-Official/OpenWAM.git",
           "revision": "1204dde1b9e9c232131fc99a3f2c6b78330e7f64"}


class _OpenWAMPolicy(ModelAdapter):
    """A released checkpoint run by OpenWAM's own policy server in the model's session. ``dataloader``
    is what its training config must declare; ``payload`` names the backend function building the
    official client's message. The server replans its buffered chunk and seeds every call; reset
    clears the buffer."""

    default_checkpoint_file: str
    dataloader: dict
    payload: str
    options = {"checkpoint": Option(path=True), "checkpoint_file": Option(str)}
    tags = ("control", "closed-loop")
    runtime = Runtime(
        environment="worldaakit-openwam", sources=(OPENWAM,),
        imports=("torch", "numpy", "PIL", "transformers", "diffusers", "openwam", "safetensors"),
        python_paths=("{source:openwam}", "{source:openwam}/third_party"),
        variables={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"},
    )

    @property
    def checkpoint_name(self):
        return self.option("checkpoint_file") or self.default_checkpoint_file

    def runtime_for_run(self):
        return replace(self.runtime, assets=tuple(f"{{checkpoint}}/{name}" for name in (
            self.checkpoint_name, "config.yaml", "normalization_stats.npy", "tokenizer/google/umt5-xxl/tokenizer.json")))

    def start(self, context):
        super().start(context)
        checkpoint = self.path("checkpoint")
        data = yaml.safe_load((checkpoint / "config.yaml").read_text())["dataloader"]
        if any(data.get(key) != value for key, value in self.dataloader.items()):
            raise ValueError(f"{self.id} requires a checkpoint trained with {self.dataloader}")
        # Compiled kernels stay in this run, as the server's private cache did.
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(Path(context.work_dir) / "openwam-compile")
        from ._backends.openwam import policy

        self.server, self.message = policy.Server(checkpoint, self.checkpoint_name), getattr(policy, self.payload)
        self.identity = {"checkpoint": str(checkpoint),
                         "normalization_sha256": digest_file(checkpoint / "normalization_stats.npy")}
        self.weights = verified_checkpoint(checkpoint)

    def content_identity(self):
        # A verified download receipt identifies the weights; without one nothing is reported.
        return self.weights and {**self.identity, "weights": self.weights}

    def reset(self, session_id):
        self.server.reset()

    def predict(self, request):
        (name,) = request.outputs
        action = self.project(self.server.act(self.message(request.inputs)))
        return ArtifactBundle(case_id=request.case_id, request_id=request.id,
                              outputs={name: Artifact.value("core.action", action)},
                              provenance={"model": self.id, "identity": self.identity})


class OpenWAMLibero(_OpenWAMPolicy):
    id = "openwam-alpha-libero"
    name = "OpenWAM-alpha LIBERO"
    default_checkpoint_file = "checkpoint_step_10690.safetensors"
    endpoints = {"policy": ROBOT_LIBERO_OSC_POSE.endpoint(constraints={"policy_rng": "per_call_seed"})}
    dataloader = {"type": "libero", "action_mode": "eef", "unify_action_map": ["0-9"]}
    payload = "libero_payload"

    @staticmethod
    def project(action):
        from ._shared.libero_actions import convert_action

        return [convert_action(action, "rot6d-step")]


class OpenWAMRoboTwin(_OpenWAMPolicy):
    id = "openwam-alpha-robotwin"
    name = "OpenWAM-alpha RoboTwin"
    aliases = dict.fromkeys(("openwam-alpha-robotwin-full", "openwam-alpha-robotwin-clean2random"), ROBOT_ROBOTWIN_EEF.name)
    alias_options = {"openwam-alpha-robotwin-clean2random": {"checkpoint_file": "checkpoint_step_10740.safetensors"}}
    default_checkpoint_file = "checkpoint_step_118655.safetensors"
    endpoints = {"policy": ROBOT_ROBOTWIN_EEF.endpoint(constraints={"policy_rng": "per_call_seed"})}
    # 20-D end-effector actions mapped into the padded architecture.
    dataloader = {"action_mode": "eef", "unify_action_map": ["0-9", "34-43"]}
    payload = "robotwin_payload"

    @staticmethod
    def project(action):
        from benchmarks.utils.action_conversion import eef20d_to_ee16d

        return eef20d_to_ee16d(action).tolist()


class OpenWAMRoboDojo(XPolicyLabModel):
    id = "openwam-alpha-robodojo"
    name = "OpenWAM-alpha RoboDojo"
    policy_name, action_type = "OpenWAM", "ee"
    # End-effector poses for every running environment in one engine batch, each call seeded
    # (nothing to restore between episodes).
    endpoints = {"policy": policy_endpoint("ee", "per_call_seed", batch=True)}
    runtime = Runtime(
        environment="worldaakit-openwam-robodojo", sources=(XPOLICYLAB_POLICIES,),
        imports=("torch", "numpy", "yaml", "PIL", "transformers", "diffusers"),
        assets=("{checkpoint}/config.yaml", "{checkpoint}/checkpoint_step_60000.safetensors",
                "{checkpoint}/normalization_stats.npy", "{checkpoint}/tokenizer/google/umt5-xxl/tokenizer.json"),
    )

    def policy_config(self, package):
        return {"ckpt_dir": str(self.path("checkpoint")), "openwam_root": str(package / "OpenWAM"), "device": "cuda"}

    def policy_paths(self, package):
        return (package / "OpenWAM", package / "OpenWAM/third_party")
