"""Video Prediction Policy 2 (VPP2): the robot policies (the released RoboDojo policy through
XPolicyLab's VPP2 package, the released LIBERO policy and our RoboTwin bundles through the pinned
upstream source) and the Stage-1 zero-shot image-to-video model through the pinned official checkout."""

from dataclasses import replace

from worldaakit.adapter import ModelAdapter
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.harness.recovery import verified_checkpoint
from worldaakit.io import digest_file
from worldaakit.models._shared.control import ExtrasModel, frame
from worldaakit.models._shared.media import MediaModel
from worldaakit.models._shared.video_evidence import source_identity
from worldaakit.models._shared.xpolicylab import XPOLICYLAB_POLICIES, XPolicyLabModel, policy_endpoint
from worldaakit.options import Option
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO
from worldaakit.protocols.robot import ROBOT_LIBERO_OSC_POSE, ROBOT_ROBODOJO_EEF, ROBOT_ROBOTWIN_JOINT
from worldaakit.runtime import OFFLINE as RUNTIME_OFFLINE, Runtime

# The paired joint Video + Action2B step-100k bundle and the shared Wan2.1 encoders, as laid out in
# the Hugging Face release Haodong082399/VPP2 (revision 04824ddb).
BUNDLE = "checkpoints/joint2b_s100000"
WAN = "checkpoints/Wan2.1-I2V-14B-480P"
WAN_FILES = ("Wan2.1_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth",
             "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth")
# The upstream revision XPolicyLab's VPP2 package installs (install.sh) and our bundles train on.
VPP2_ED39864 = {"id": "vpp2-ed39864", "url": "https://github.com/roboterax/video-prediction-policy-2.git",
                "revision": "ed398648fac3a0d7fb1e1eb9179db9d71cf326de"}
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}


class VPP2(ModelAdapter):
    """VPP2: one architecture, a released or self-trained checkpoint per environment.

    ``checkpoint`` is, per bound contract: RoboDojo, the release root (``Haodong082399/VPP2``);
    LIBERO, its ``checkpoints/libero`` directory; RoboTwin, an exported bundle. LIBERO and RoboTwin
    also take ``wan``, the Wan2.1-I2V-14B-480P directory. Every replan is seeded from the
    policy's seed and its index in the episode (``per_call_seed``)."""

    id = "vpp2"
    name = "VPP2"
    tags = ("control", "closed-loop")
    endpoint_aliases = {"policy": None}
    aliases = {"vpp2-libero": ROBOT_LIBERO_OSC_POSE.name, "vpp2-robotwin-clean2500": ROBOT_ROBOTWIN_JOINT.name,
               "vpp2-robodojo": ROBOT_ROBODOJO_EEF.name}
    endpoints = {
        ROBOT_LIBERO_OSC_POSE.name: ROBOT_LIBERO_OSC_POSE.endpoint(constraints={"policy_rng": "per_call_seed"}),
        ROBOT_ROBOTWIN_JOINT.name: ROBOT_ROBOTWIN_JOINT.endpoint(constraints={"policy_rng": "per_call_seed"}),
        # One environment per call, each executed action acknowledged with the observation after it.
        ROBOT_ROBODOJO_EEF.name: policy_endpoint("ee", "per_call_seed", batch=False, every_step=True),
    }
    options = {
        "checkpoint": Option(path=True, description="RoboDojo: the release root; LIBERO: checkpoints/libero; "
                                                    "RoboTwin: an exported bundle"),
        "wan": Option(path=True, description="LIBERO and RoboTwin: the Wan2.1-I2V-14B-480P directory"),
        "python_extras": Option(path=True),
    }

    @classmethod
    def implementation_for(cls, protocol):
        return {ROBOT_LIBERO_OSC_POSE.name: VPP2Libero, ROBOT_ROBOTWIN_JOINT.name: VPP2RoboTwin,
                ROBOT_ROBODOJO_EEF.name: VPP2RoboDojo}[protocol]


class VPP2RoboDojo(XPolicyLabModel, VPP2):
    """The released RoboDojo policy (absolute EE16 actions). The package keeps each episode's
    observation history, one observation per executed action, and steps one environment per
    call; every replan is seeded from the package's seed and its replan index."""

    name = "VPP2 RoboDojo (joint Video + Action2B, step 100k)"
    policy_name, action_type = "VPP2", "ee"
    transport = XPOLICYLAB_POLICIES["id"]
    # The release's inference contract (deploy.yml): EE16 and seed 1.
    deploy_keys = {**XPolicyLabModel.deploy_keys, "action_dim": 16, "seed": 1}
    runtime = Runtime(
        environment="worldaakit-vpp2", sources=(XPOLICYLAB_POLICIES,),
        imports=("torch", "numpy", "yaml", "PIL", "vpp2"),
        assets=tuple(f"{{checkpoint}}/{BUNDLE}/{name}" for name in (
            "action.pt", "video.pt", "dataset_stats.json", "manifest.json"))
        + tuple(f"{{checkpoint}}/{WAN}/{name}" for name in WAN_FILES),
        variables=OFFLINE,
    )

    def policy_config(self, package):
        root = self.path("checkpoint")
        return {"checkpoint_path": str(root / BUNDLE / "action.pt"),
                "video_checkpoint_path": str(root / BUNDLE / "video.pt"),
                "dataset_stats_path": str(root / BUNDLE / "dataset_stats.json"),
                "wan_model_dir": str(root / WAN), "eval_batch": False}


def _source_runtime(checkpoint_files, *imports):
    return Runtime(
        environment="worldaakit-vpp2", sources=(VPP2_ED39864,),
        imports=("torch", "numpy", "PIL", "hydra", "omegaconf", "vpp2", *imports),
        python_paths=("{source:vpp2-ed39864}/src",),
        assets=tuple(f"{{checkpoint}}/{name}" for name in checkpoint_files)
        + tuple(f"{{wan}}/{name}" for name in (*WAN_FILES, "google/umt5-xxl/tokenizer.json")),
        variables={**OFFLINE, "VPP2_TORCH_LOAD_MMAP": "1"},
    )


class _VPP2Source(ExtrasModel, VPP2):
    """A checkpoint run by the pinned upstream source in the model's own session."""

    def content_identity(self):
        # A verified checkpoint receipt identifies the weights; without one nothing is reported.
        return self.weights and {**self.identity, "weights": self.weights}

    def reset(self, session_id):
        self.policy.reset()

    def answer(self, request, port, value):
        return ArtifactBundle(case_id=request.case_id, request_id=request.id,
                              outputs={port: Artifact.value("core.action", value)},
                              provenance={"model": self.id, "identity": self.identity})


class VPP2Libero(_VPP2Source):
    """The released four-suite LIBERO pair (Video step 10k + Action step 30k, Haodong082399/VPP2
    ``checkpoints/libero``), answering one OSC step per call: a 32-step chunk is planned from the
    current frames and proprio and its first 10 steps are executed, as upstream's standard LIBERO
    evaluation does (10 Euler steps, shift 5, seed 42 and video seed 43 on every replan, binarized
    gripper). Reset starts an episode's chunk queue over."""

    name = "VPP2 LIBERO (Video 10k + Action 30k, four suites)"
    runtime = _source_runtime(("video_step010000.pt", "action_step030000.pt", "dataset_stats.json"), "torchvision")

    def start(self, context):
        super().start(context)
        from ._backends.vpp2.libero import SETTINGS, Policy

        checkpoint = self.path("checkpoint")
        config = self.source_path(VPP2_ED39864["id"]) / "configs/libero/train_action.yaml"
        self.policy = Policy(checkpoint, self.path("wan"), config)
        self.identity = {"checkpoint": str(checkpoint.resolve()), "settings": SETTINGS}
        self.weights = verified_checkpoint(checkpoint)

    def predict(self, request):
        inputs = request.inputs
        action = self.policy.action(frame(inputs["image"]), frame(inputs["wrist_image"]), inputs["eef_pos"].data,
                                    inputs["eef_quat"].data, inputs["gripper_qpos"].data, inputs["prompt"].data)
        return self.answer(request, "actions", [action.tolist()])


class VPP2RoboTwin(_VPP2Source):
    """A VPP2 bundle trained on RoboTwin 2.0 Clean2500 (joint Video + Action2B from the released
    RoboDojo Video-10k initializer). It sees
    RoboTwin's head and wrist cameras, the 14-D joint state and the raw instruction, and answers one
    absolute joint step per call. Every observation enters its 15 Hz history; a 32-step chunk is
    replanned after its first 24 steps, each replan seeded with the bundle's seed plus its index in
    the episode, so reset starts an episode's stream over."""

    name = "VPP2 RoboTwin (self-trained, Clean2500)"
    runtime = _source_runtime(("action.pt", "video.pt", "dataset_stats.json", "manifest.json"))

    def start(self, context):
        super().start(context)
        from ._backends.vpp2.robotwin import Policy

        checkpoint = self.path("checkpoint")
        self.policy = Policy(checkpoint, self.path("wan"))
        self.identity = {"checkpoint": str(checkpoint.resolve()), "manifest": self.policy.manifest}
        self.weights = verified_checkpoint(checkpoint)

    def predict(self, request):
        inputs = request.inputs
        action = self.policy.action(frame(inputs["head_image"]), frame(inputs["left_wrist_image"]),
                                    frame(inputs["right_wrist_image"]), inputs["joint_state"].data,
                                    inputs["prompt"].data)
        return self.answer(request, "joint_action", action.tolist())


# ------------------------------------------------------------------ Stage-1 video prediction

SOURCE_REVISION = "a103a1e1784d3e45014549a82238894d3ed85959"
CHECKPOINT_SHA256 = "7c39effb224318c24584b07c866f465d1d6e080cf79fbc812aba5f3388e08f9f"


class VPP2Stage1(MediaModel):
    id = "vpp2-stage1-49f"
    name = "VPP2 Stage-1 49-frame video prediction"
    endpoints = {"i2v": IMAGE_TEXT_TO_VIDEO.endpoint(parameters={
        "type": "object", "additionalProperties": False,
        "properties": {
            "frames": {"type": "integer", "enum": [33, 49], "default": 49},
            "fps": {"const": 6, "default": 6},
            "steps": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 30},
            "guidance": {"type": "number", "minimum": 0, "default": 4.0},
            "shift": {"type": "number", "exclusiveMinimum": 0, "default": 3.0},
            "max_area": {"type": "integer", "minimum": 256, "default": 99841},
            "seed": {"type": "integer", "default": 3402},
            "negative_prompt": {"type": "string", "default": ""},
        },
    })}
    options = {
        "repo": Option(path=True, description="official VPP2 checkout at the fixed source revision"),
        "wan_model_dir": Option(path=True, description="Wan2.1 I2V 14B 480P shared encoders, VAE and config"),
    }
    runtime = Runtime(
        environment="worldaakit-vpp2", variables=RUNTIME_OFFLINE, shard=True,
        python_paths=("{repo}/src",), import_roots={"vpp2": "{repo}/src"},
        imports=("torch", "torchvision", "transformers", "numpy", "PIL", "av", "vpp2"),
        checks=("from vpp2.inference import build_parser, check_checkpoint, predict_video; "
                "from vpp2.models.wan21_14b.wan21 import Wan21VideoModel",),
        assets=("{checkpoint}", "{repo}/src/vpp2/inference.py", "{wan_model_dir}/config.json",
                "{wan_model_dir}/Wan2.1_VAE.pth", "{wan_model_dir}/models_t5_umt5-xxl-enc-bf16.pth",
                "{wan_model_dir}/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
                "{wan_model_dir}/google/umt5-xxl"),
    )
    tags = ("video-generation", "robotics")
    metadata = {"upstream": "https://github.com/roboterax/video-prediction-policy-2",
                "checkpoint_sha256": CHECKPOINT_SHA256, "source_revision": SOURCE_REVISION}
    output_name, output_type = "video", "core.video"
    output_suffix, output_mime = ".mp4", "video/mp4"

    def start(self, context):
        super().start(context)
        self.source = source_identity(self.path("repo"), SOURCE_REVISION)

    def _artifact_bundle(self, request, output, duration):
        bundle = super()._artifact_bundle(request, output, duration)
        return replace(bundle, provenance={**bundle.provenance,
            "source": self.source, "checkpoint_sha256": CHECKPOINT_SHA256,
            "wan_model_dir": str(self.path("wan_model_dir")),
            "parameters": self.spec().endpoint("i2v").resolve_parameters(overrides=request.parameters)})

    def _load_generator(self, request):
        actual = digest_file(self.path("checkpoint"))
        if actual != CHECKPOINT_SHA256:
            raise ValueError(f"VPP2 Stage-1 checkpoint SHA256 mismatch: {actual}")
        import torch
        from PIL import Image
        from vpp2.inference import build_parser, check_checkpoint, predict_video, DIT_OVERRIDES
        from vpp2.models.wan21_14b.wan21 import Wan21VideoModel
        from vpp2.utils.video_io import save_mp4

        checkpoint, wan = self.path("checkpoint"), self.path("wan_model_dir")
        check_checkpoint(checkpoint, wan)
        model = Wan21VideoModel.from_wan21_14b_pretrained(
            device="cuda:0", torch_dtype=torch.bfloat16, model_id=str(wan),
            dit_checkpoint_path=str(checkpoint), tokenizer_max_len=512,
            tokenizer_model_id=str(wan / "google/umt5-xxl"), video_dit_config=DIT_OVERRIDES,
            load_text_encoder=True, load_clip_encoder=True,
            video_scheduler=dict(train_shift=3., infer_shift=3., num_train_timesteps=1000,
                                 train_sampling_strategy="shifted_uniform", beta_alpha=7., beta_beta=1.))
        model.eval().requires_grad_(False)

        def generate(request, output):
            p = self.spec().endpoint("i2v").resolve_parameters(overrides=request.parameters)
            # Use the upstream parser and image resizing path; the prompt is passed verbatim.
            args = build_parser().parse_args([
                "--checkpoint", str(checkpoint), "--wan-model-dir", str(wan),
                "--image", request.inputs["image"].uri, "--prompt=" + request.inputs["prompt"].data,
                "--num-frames", str(p["frames"]), "--fps", str(p["fps"]),
                "--sampling-steps", str(p["steps"]), "--guidance-scale", str(p["guidance"]),
                "--sigma-shift", str(p["shift"]), "--max-area", str(p["max_area"]),
                "--negative-prompt=" + p["negative_prompt"], "--seed", str(p["seed"]),
            ])
            with Image.open(request.inputs["image"].uri) as image:
                frames = list(predict_video(model, image.convert("RGB"), request.inputs["prompt"].data, args, p["seed"]))
            if len(frames) != p["frames"]:
                raise ValueError(f"VPP2 returned {len(frames)} frames; expected {p['frames']}")
            temporary = output.with_suffix(".part.mp4")
            save_mp4(frames, str(temporary), fps=p["fps"])
            import av

            with av.open(str(temporary)) as container:
                stream = container.streams.video[0]
                count = sum(1 for _ in container.decode(video=0))
                if count != p["frames"] or float(stream.average_rate) != p["fps"]:
                    raise ValueError("VPP2 encoded video has unexpected frame count or FPS")
            temporary.replace(output)

        return generate
