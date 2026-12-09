"""The released InternW0-Delta policies: RoboDojo through XPolicyLab's InternW0_delta package, LIBERO
and RoboTwin through the pinned InternW0-Delta source's own evaluation code."""

from worldaakit.adapter import ModelAdapter
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.harness.recovery import verified_checkpoint
from worldaakit.models._shared.control import ExtrasModel, frame
from worldaakit.models._shared.xpolicylab import XPOLICYLAB_POLICIES, XPolicyLabModel, policy_endpoint
from worldaakit.options import Option
from worldaakit.protocols.robot import ROBOT_LIBERO_OSC_POSE_JOINTS, ROBOT_ROBODOJO_JOINT, ROBOT_ROBOTWIN_JOINT
from worldaakit.runtime import Runtime

OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}


class InternW0Delta(ModelAdapter):
    """InternW0-Delta: one architecture, a released checkpoint per environment.

    ``checkpoint`` is, per bound contract: RoboDojo, the directory with ``robodojo.pt``; LIBERO and
    RoboTwin, the released repository directory (``libero.pt``, ``robotwin.pt``). ``vlm`` is
    RynnBrain1.1-2B. RoboDojo takes ``wan`` (Wan2.2-TI2V-5B); LIBERO and RoboTwin take ``models``,
    the backbone root the source resolves by name. Its memory sees the observation after every
    executed action; each replan is seeded from the policy's seed (``per_call_seed``)."""

    id = "internw0-delta"
    name = "InternW0-Delta"
    tags = ("control", "closed-loop")
    endpoint_aliases = {"policy": None}
    aliases = {"internw0-delta-libero": ROBOT_LIBERO_OSC_POSE_JOINTS.name,
               "internw0-delta-robotwin-clean2random": ROBOT_ROBOTWIN_JOINT.name,
               "internw0-delta-robodojo": ROBOT_ROBODOJO_JOINT.name}
    endpoints = {
        ROBOT_LIBERO_OSC_POSE_JOINTS.name: ROBOT_LIBERO_OSC_POSE_JOINTS.endpoint(constraints={"policy_rng": "per_call_seed"}),
        ROBOT_ROBOTWIN_JOINT.name: ROBOT_ROBOTWIN_JOINT.endpoint(constraints={"policy_rng": "per_call_seed"}),
        # Every running environment per call, each executed action acknowledged with the observation after it.
        ROBOT_ROBODOJO_JOINT.name: policy_endpoint("joint", "per_call_seed", batch=True, every_step=True),
    }
    options = {
        "checkpoint": Option(path=True, description="RoboDojo: the directory with robodojo.pt; "
                                                    "LIBERO and RoboTwin: the released repository directory"),
        "vlm": Option(path=True, description="RynnBrain1.1-2B directory"),
        "wan": Option(path=True, description="RoboDojo: Wan2.2-TI2V-5B directory with its VAE, UMT5 encoder and tokenizer"),
        "models": Option(path=True, description="LIBERO and RoboTwin: backbone root holding Wan-AI/ and DiffSynth-Studio/"),
        "python_extras": Option(path=True),
    }

    @classmethod
    def implementation_for(cls, protocol):
        return {ROBOT_LIBERO_OSC_POSE_JOINTS.name: InternW0DeltaLibero, ROBOT_ROBOTWIN_JOINT.name: InternW0DeltaRoboTwin,
                ROBOT_ROBODOJO_JOINT.name: InternW0DeltaRoboDojo}[protocol]


class InternW0DeltaRoboDojo(XPolicyLabModel, InternW0Delta):
    """The released RoboDojo policy (14-D joint actions). One stateful session per environment
    holds its memory frames, pending actions and step counter: every executed action is
    acknowledged with the observation after it before the next replan. Each replan is seeded
    with the package's seed."""

    name = "InternW0-Delta RoboDojo"
    policy_name, action_type = "InternW0_delta", "joint"
    transport = XPOLICYLAB_POLICIES["id"]
    # The reference evaluation command passes seed 0 (README); the package keeps 14-D actions.
    deploy_keys = {**XPolicyLabModel.deploy_keys, "seed": 0}
    runtime = Runtime(
        environment="worldaakit-internw0-delta-robodojo", sources=(XPOLICYLAB_POLICIES,),
        imports=("torch", "numpy", "yaml", "PIL", "transformers", "omegaconf", "hydra", "fla"),
        assets=("{checkpoint}/robodojo.pt", "{wan}/Wan2.2_VAE.pth", "{wan}/models_t5_umt5-xxl-enc-bf16.pth",
                "{vlm}/model.safetensors"),
        variables=OFFLINE,
    )

    def policy_config(self, package):
        # The package's own dataset statistics and evaluation config (pinned by its artifacts lock).
        return {"checkpoint_path": str(self.path("checkpoint") / "robodojo.pt"),
                "base_model_dir": str(self.path("wan")), "vlm_model_path": str(self.path("vlm")),
                "wam_root": str(package / "wam_runtime"), "eval_batch": True}


# The InternW0-Delta tree whose eval/libero_plus and eval/robotwin code runs the LIBERO and RoboTwin
# policies (its configs, normalization statistics and model code).
INTERNW0_DELTA_90801BA = {"id": "internw0-delta-90801ba", "url": "https://github.com/InternRobotics/InternW0-Delta.git",
                          "revision": "90801baa3bdc7829c1e4989edfe3d0fb2410ea6a"}


def _source_runtime(checkpoint_name):
    return Runtime(
        environment="worldaakit-internw0-delta", sources=(INTERNW0_DELTA_90801BA,),
        imports=("torch", "numpy", "PIL", "transformers", "omegaconf", "hydra", "fla", "wam"),
        python_paths=("{source:internw0-delta-90801ba}", "{source:internw0-delta-90801ba}/src"),
        assets=(f"{{checkpoint}}/{checkpoint_name}", "{vlm}/model.safetensors",
                "{models}/DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors",
                "{models}/DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors",
                "{models}/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer.json"),
        variables=OFFLINE,
    )


class _InternW0DeltaSource(ExtrasModel, InternW0Delta):
    """A released checkpoint run by the source's own evaluation policy in the model's session."""

    checkpoint_name: str
    backend: str

    def start(self, context):
        super().start(context)
        import importlib

        backend = importlib.import_module(f"._backends.internw0_delta.{self.backend}", __package__)
        checkpoint = self.path("checkpoint")
        self.policy = backend.Policy(self.source_path(INTERNW0_DELTA_90801BA["id"]), checkpoint / self.checkpoint_name,
                                     self.path("models"), self.path("vlm"), context.work_dir)
        self.identity = {"checkpoint": str(checkpoint.resolve()), "settings": self.policy.settings}
        self.weights = verified_checkpoint(checkpoint)

    def content_identity(self):
        return self.weights and {**self.identity, "weights": self.weights}

    def reset(self, session_id):
        self.policy.reset()

    def answer(self, request, port, value):
        return ArtifactBundle(case_id=request.case_id, request_id=request.id,
                              outputs={port: Artifact.value("core.action", value)},
                              provenance={"model": self.id, "identity": self.identity})


class InternW0DeltaLibero(_InternW0DeltaSource):
    """The released LIBERO policy (trained on the four standard suites; the authors report
    LIBERO-Plus) answering one OSC step per call from both cameras, the end effector, the finger
    and the seven arm joints. Its memory sees the observation after every executed action; each
    episode restarts the official session's sampling state."""

    name = "InternW0-Delta LIBERO"
    checkpoint_name, backend = "libero.pt", "libero"
    runtime = _source_runtime(checkpoint_name)

    def predict(self, request):
        inputs = request.inputs
        action = self.policy.action(frame(inputs["image"]), frame(inputs["wrist_image"]), inputs["eef_pos"].data,
                                    inputs["eef_quat"].data, inputs["gripper_qpos"].data, inputs["joint_pos"].data,
                                    inputs["prompt"].data)
        return self.answer(request, "actions", [action.tolist()])


class InternW0DeltaRoboTwin(_InternW0DeltaSource):
    """The released RoboTwin Clean2Random policy: head and wrist cameras, the 14-D joint state and
    the instruction in, one absolute joint step out. Chunks of 10 of 32 steps; every executed step
    is acknowledged with the next observation, as the official client does."""

    name = "InternW0-Delta RoboTwin (Clean2Random)"
    checkpoint_name, backend = "robotwin.pt", "robotwin"
    runtime = _source_runtime(checkpoint_name)

    def predict(self, request):
        inputs = request.inputs
        action = self.policy.action(frame(inputs["head_image"]), frame(inputs["left_wrist_image"]),
                                    frame(inputs["right_wrist_image"]), inputs["joint_state"].data,
                                    inputs["prompt"].data)
        return self.answer(request, "joint_action", action.tolist())
