"""XPolicyLab policies: a ``policy/<name>`` package whose ``model.py`` answers RoboDojo.

``XPolicyLabModel`` runs the package's ``Model`` in the model's own session and answers the
unified call: a batch of RoboDojo observations (one per running environment) to an action chunk
per environment, exactly the ``update_obs_batch``/``get_action_batch`` pair XPolicyLab's policy
server dispatches.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from abc import abstractmethod
from dataclasses import replace
from pathlib import Path
import sys

import yaml

from worldaakit.protocols.robot import CAMERAS, ROBOT_ROBODOJO_EEF, ROBOT_ROBODOJO_JOINT
from worldaakit.adapter import ModelAdapter
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.harness.recovery import source_identity, verified_checkpoint
from worldaakit.options import Option

XPOLICYLAB_GIT = "https://github.com/XPolicyLab/XPolicyLab.git"
# The XPolicyLab tree every RoboDojo policy package runs from (main, 2026-11-24): policy/VPP2,
# InternW0_delta, OpenWAM and Pi_05, with the shared utilities' Cartesian-pose packing fix.
XPOLICYLAB_POLICIES = {"id": "xpolicylab-4a9e3af", "url": XPOLICYLAB_GIT,
                       "revision": "4a9e3afd73b86a48c5db076f5cf9dbfbef1a180e"}
# The RoboDojo robot these packages were trained for (deploy.yml's env_cfg_type).
EMBODIMENT = "arx_x5"


def robot_action_dimensions(embodiment):
    """The dual-X5 dimensions these checkpoints were trained on, owned by the model.

    XPolicyLab's default lookup reads RoboDojo's sibling ``env_cfg`` directory. The
    isolated model has no simulator tree and accepts only its trained embodiment.
    """
    if embodiment != EMBODIMENT:
        raise ValueError(f"this policy requires the {EMBODIMENT} embodiment")
    return {"arm_dim": [6, 6], "ee_dim": [1, 1]}


def policy_endpoint(action_type, rng, batch, every_step=False):
    """The RoboDojo endpoint of an XPolicyLab package acting with ``action_type``. With
    ``every_step`` the package acknowledges every executed action with the observation after it
    (``observations: every_step``): each call then carries all of them, and ``steps`` says how
    many belong to each environment."""
    protocol = ROBOT_ROBODOJO_JOINT if action_type == "joint" else ROBOT_ROBODOJO_EEF
    return protocol.endpoint(constraints={"batch": batch, **({"policy_rng": rng} if rng else {}),
                                          **({"observations": "every_step"} if every_step else {})})


def float32(value):
    """``value`` with every list of numbers as a float32 array (the simulator's dtype)."""
    import numpy as np

    if isinstance(value, dict):
        return {key: float32(item) for key, item in value.items()}
    if isinstance(value, list) and value and all(isinstance(item, (int, float, list)) for item in value):
        return np.asarray(value, dtype=np.float32)
    return value


def plain(value):
    """An action chunk as JSON values."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value.tolist() if hasattr(value, "tolist") else value


class XPolicyLabModel(ModelAdapter):
    """The ``policy/<policy_name>`` package of a pinned XPolicyLab tree, run in this session.

    A subclass names ``policy_name``, ``action_type``, the tree's ``transport`` source,
    ``policy_rng`` and ``batch`` (whether its official deployment steps every environment in one
    call), and implements ``policy_config``, the deploy.yml keys of its own model. The package's
    deploy.yml supplies the rest; RoboDojo's per-task keys never reach the model.
    """

    options = {'checkpoint': Option(path=True), 'python_extras': Option(path=True)}
    policy_name: str
    action_type: str
    transport = XPOLICYLAB_POLICIES["id"]
    tags = ("control", "closed-loop")
    # deploy.yml keys of every policy besides policy_config(), as the harness used to serve them.
    deploy_keys = {"action_dim": 14, "seed": 42, "allow_dummy_policy": False}

    def runtime_for_run(self):
        runtime = self.runtime
        if self.options.get("python_extras"):
            runtime = replace(runtime, python_paths=("{python_extras}", *runtime.python_paths))
        return runtime

    @property
    def output(self):
        return "ee_actions" if self.action_type == "ee" else "joint_actions"

    def start(self, context):
        super().start(context)
        work = Path(context.work_dir) / "xpolicylab"
        source = self.source_path(self.transport)
        others = tuple(f"policy/{path.name}" for path in (source / "policy").iterdir()
                       if path.is_dir() and path.name != self.policy_name)
        tree = self.source_view(self.transport, work / "XPolicyLab", exclude=others)
        package = tree / "policy" / self.policy_name
        config = yaml.safe_load((package / "deploy.yml").read_text()) or {}
        config.update(policy_name=self.policy_name, action_type=self.action_type, env_cfg_type=EMBODIMENT,
                      bench_name=None, task_name=None, ckpt_name=None, **self.deploy_keys)
        config.update(self.policy_config(package))
        for path in reversed([work, tree, *self.policy_paths(package)]):
            sys.path.insert(0, str(path))
        os.environ.update(self.policy_environment(package))
        policy = importlib.import_module(f"XPolicyLab.policy.{self.policy_name}.model")
        # Each pinned package imports this lookup into its own modules: model.py, or a base module
        # its Model inherits (InternW0_delta's _adapter_base.py). Bind it in every loaded module of
        # the package; leave XPolicyLab's shared utilities unchanged.
        prefix = f"XPolicyLab.policy.{self.policy_name}."
        for name, module in list(sys.modules.items()):
            if name.startswith(prefix) and hasattr(module, "get_robot_action_dim_info"):
                module.get_robot_action_dim_info = robot_action_dimensions
        self.model = policy.Model(config)
        weights = verified_checkpoint(self.path("checkpoint"))
        self.identity = {"checkpoint": str(self.path("checkpoint").resolve()), "source": source_identity(tree),
                         "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True, default=str)
                                                         .replace(str(work), "@workdir").encode()).hexdigest()}
        self.weights = weights

    def content_identity(self):
        # A verified download receipt identifies the weights; without one nothing is reported.
        return self.weights and {**self.identity, "weights": self.weights}

    def reset(self, session_id):
        self.model.reset()

    def predict(self, request):
        """The package's Model as XPolicyLab's server drives it: ``update_obs_batch`` and
        ``get_action_batch``, or ``update_obs`` and ``get_action`` for a package that steps one
        environment per call. With ``steps`` every reported observation is updated in order."""
        import numpy as np
        from PIL import Image

        inputs, slots = request.inputs, list(request.inputs["env_idx"].data)
        steps = list(inputs["steps"].data) if "steps" in inputs else [1] * len(slots)
        owners = [slot for slot, count in zip(slots, steps, strict=True) for _ in range(count)]
        frames = {camera: [np.asarray(Image.open(image.uri)) for image in inputs[camera]] for camera in CAMERAS}
        observations = [{"vision": {camera: {"color": frames[camera][index]} for camera in CAMERAS},
                         "state": float32(state), "instruction": instruction, "env_idx": slot}
                        for index, (state, instruction, slot) in enumerate(
                            zip(inputs["state"].data, inputs["instruction"].data, owners, strict=True))]
        protocol = (ROBOT_ROBODOJO_JOINT if self.action_type == "joint" else ROBOT_ROBODOJO_EEF).name
        endpoint = next(value for value in self.endpoints.values() if value["protocol"] == protocol)
        batch = endpoint["constraints"]["batch"]
        if "steps" not in inputs and batch:
            self.model.update_obs_batch(observations)
        else:
            update = (lambda observation: self.model.update_obs_batch([observation])) if batch else self.model.update_obs
            for observation in observations:  # in the order the environments reported them
                update(observation)
        if batch:
            chunks = self.model.get_action_batch(slots)
        elif len(slots) == 1:
            chunks = [self.model.get_action()]
        else:
            raise ValueError(f"{self.policy_name} steps one environment per call, not {len(slots)}")
        return ArtifactBundle(case_id=request.case_id, request_id=request.id,
                              outputs={self.output: Artifact.value("core.action", plain(chunks))},
                              provenance={"model": self.id, "identity": self.identity})

    @abstractmethod
    def policy_config(self, package):
        """The deploy.yml keys of this package's model (checkpoint paths, settings)."""
        raise NotImplementedError

    def policy_paths(self, package):
        return ()

    def policy_environment(self, package):
        return {}
