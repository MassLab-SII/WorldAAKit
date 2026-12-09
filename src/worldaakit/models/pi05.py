"""pi0.5 policies: the official OpenPI LIBERO checkpoint, and the community RoboTwin and RoboDojo ones."""

from dataclasses import replace
import os
from pathlib import Path
import uuid

from worldaakit.protocols.robot import ROBOT_LIBERO_OSC_POSE, ROBOT_ROBOTWIN_JOINT, ROBOT_ROBODOJO_JOINT
from worldaakit.adapter import ModelAdapter
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.harness.recovery import source_identity, verified_checkpoint
from worldaakit.models._shared.xpolicylab import XPOLICYLAB_POLICIES, XPolicyLabModel, policy_endpoint
from worldaakit.options import Option
from worldaakit.runtime import Runtime


OPENPI = {"id": "openpi", "url": "https://github.com/Physical-Intelligence/openpi.git",
          "revision": "215abfb217dbac7d5f1273282331b9b1866c0479"}


class Pi05(ModelAdapter):
    id = "pi05"
    name = "π0.5"
    tags = ("control", "closed-loop")
    endpoint_aliases = {"policy": None}
    aliases = {"pi05-libero": ROBOT_LIBERO_OSC_POSE.name, "pi05-robotwin": ROBOT_ROBOTWIN_JOINT.name,
               "pi05-robodojo-sim10": ROBOT_ROBODOJO_JOINT.name}
    endpoints = {
        ROBOT_LIBERO_OSC_POSE.name: ROBOT_LIBERO_OSC_POSE.endpoint(constraints={"policy_rng": "jax_key_v1"}),
        ROBOT_ROBOTWIN_JOINT.name: ROBOT_ROBOTWIN_JOINT.endpoint(constraints={"policy_rng": "torch_rng_v1"}),
        ROBOT_ROBODOJO_JOINT.name: policy_endpoint("joint", "jax_rng_v1", batch=True),
    }
    options = {**XPolicyLabModel.options, "config": Option(str), "tokenizer": Option(path=True),
               "tokenizer_cache": Option(path=True), "norm_stats_id": Option(str)}

    @classmethod
    def implementation_for(cls, protocol):
        return {ROBOT_LIBERO_OSC_POSE.name: Pi05Libero, ROBOT_ROBOTWIN_JOINT.name: Pi05RoboTwin,
                ROBOT_ROBODOJO_JOINT.name: Pi05RoboDojo}[protocol]


class Pi05Libero(Pi05):
    runtime = Runtime(
        environment="worldaakit-openpi", sources=(OPENPI,),
        imports=("jax", "flax", "numpy", "PIL", "openpi", "openpi_client", "orbax.checkpoint"),
        python_paths=("{source:openpi}/src", "{source:openpi}/packages/openpi-client/src"),
        assets=("{checkpoint}/params/manifest.ocdbt", "{checkpoint}/params/_METADATA",
                "{checkpoint}/assets/physical-intelligence/libero/norm_stats.json",
                "{tokenizer_cache}/big_vision/paligemma_tokenizer.model"),
        variables={"OPENPI_DATA_HOME": "{tokenizer_cache}", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                   "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "TOKENIZERS_PARALLELISM": "false"},
    )
    tags = ("control", "closed-loop")

    def runtime_for_run(self):
        runtime = self.runtime
        if self.options.get("config"):
            # OpenPI resolves the normalization asset from the selected training configuration.
            runtime = replace(runtime, assets=tuple("{checkpoint}/assets" if path.endswith("norm_stats.json") else path
                                                    for path in runtime.assets))
        return runtime

    def start(self, context):
        super().start(context)
        from ._backends.pi05.libero import Policy

        self.policy = Policy(self.path("checkpoint"), self.options.get("config", "pi05_libero"))
        self.weights = verified_checkpoint(self.path("checkpoint"))

    def content_identity(self):
        return self.weights and {**self.policy.identity, "weights": self.weights}

    def reset(self, session_id):
        self.policy.reset()

    def sampling_state(self, restore=None):
        return self.policy.rng_state(restore)

    def predict(self, request):
        return ArtifactBundle(case_id=request.case_id, request_id=request.id,
                              outputs={"actions": Artifact.value("core.action", self.policy.infer(request.inputs))},
                              provenance={"model": self.id, "identity": self.policy.identity})


class Pi05RoboTwin(Pi05):
    runtime = Runtime(
        environment="worldaakit-lerobot-pi05", sources=({
            "id": "lerobot-pi05", "url": "https://github.com/huggingface/lerobot.git",
            "revision": "e0d50211ef236143ae867228662b7dfaba554f02"},),
        imports=("torch", "numpy", "transformers", "lerobot", "PIL", "safetensors"),
        python_paths=("{source:lerobot-pi05}/src",),
        assets=(*(f"{{checkpoint}}/{name}" for name in (
            "config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json",
            "policy_preprocessor_step_3_normalizer_processor.safetensors",
            "policy_postprocessor_step_0_unnormalizer_processor.safetensors")),
                *(f"{{tokenizer}}/{name}" for name in (
            "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "tokenizer.model"))),
        variables={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"},
    )
    tags = ("control", "closed-loop")

    def start(self, context):
        super().start(context)
        private = Path(context.work_dir) / ("pi05-compile-" + uuid.uuid4().hex)
        os.environ.update(TORCHINDUCTOR_CACHE_DIR=str(private / "inductor"), TRITON_CACHE_DIR=str(private / "triton"))
        if self.options.get("cache_dir"):
            # Compiled kernels are shared across runs of a compatible policy.
            os.environ.update(WORLDAAKIT_COMPILE_CACHE_ROOT=str(self.path("cache_dir") / "compiler" / self.id),
                              WORLDAAKIT_POLICY_SOURCE_FINGERPRINT=source_identity(self.source_path("lerobot-pi05")))
        from ._backends.pi05.robotwin import SavedPolicy

        checkpoint = str(self.path("checkpoint"))
        self.policy = SavedPolicy(checkpoint, str(self.path("tokenizer")), seed=0)
        self.identity = {"checkpoint": checkpoint}
        self.weights = verified_checkpoint(checkpoint)

    def content_identity(self):
        # A verified download receipt identifies the weights; without one nothing is reported.
        return self.weights and {**self.identity, "weights": self.weights}

    def reset(self, session_id):
        self.policy.reset()

    def sampling_state(self, restore=None):
        return self.policy.rng_state(restore)

    def predict(self, request):
        return ArtifactBundle(case_id=request.case_id, request_id=request.id,
                              outputs={"joint_action": Artifact.value("core.action", self.policy.action(request.inputs))},
                              provenance={"model": self.id, "identity": self.identity})


class Pi05RoboDojo(XPolicyLabModel, Pi05):
    name = "pi0.5 RoboDojo (community sim-10task, step 15000)"
    policy_name, action_type = "Pi_05", "joint"
    # Joint positions for every running environment, sampled from the openpi policy's JAX key:
    # reset returns it to its state after loading, and a harness may snapshot and restore it.
    runtime = Runtime(
        environment="worldaakit-pi05-robodojo", sources=(XPOLICYLAB_POLICIES,),
        imports=("jax", "flax", "numpy", "yaml", "PIL", "torch", "transformers", "orbax.checkpoint"),
        assets=("{checkpoint}/params/manifest.ocdbt", "{checkpoint}/params/_METADATA",
                "{checkpoint}/assets/arx_x5_sim/norm_stats.json", "{tokenizer_cache}/big_vision/paligemma_tokenizer.model"),
    )

    def runtime_for_run(self):
        runtime = super().runtime_for_run()
        stats = self.options.get("norm_stats_id", "arx_x5_sim")
        return replace(runtime, assets=tuple(path.replace("/arx_x5_sim/", f"/{stats}/") for path in runtime.assets))

    def start(self, context):
        super().start(context)
        if self.model.policy._is_pytorch_model:
            raise ValueError("expected a JAX pi05 checkpoint")
        self.loaded = self.sampling_state()

    def reset(self, session_id):
        super().reset(session_id)
        self.sampling_state(self.loaded)

    def sampling_state(self, restore=None):
        """The JAX key the openpi policy samples with (``jax_rng_v1``)."""
        import jax
        import numpy as np

        policy = self.model.policy
        if restore is not None:
            policy._rng = jax.random.wrap_key_data(np.asarray(restore["key"], dtype=np.uint32), impl=restore["impl"])
        return {"format": "jax_rng_v1", "key": np.asarray(jax.random.key_data(policy._rng)).tolist(),
                "impl": str(jax.random.key_impl(policy._rng))}

    def policy_config(self, package):
        return {"model_path": str(self.path("checkpoint")), "checkpoint_num": 15000,
                "train_config_name": self.options.get("config", "pi05_base_aloha_full_sim_arx-x5_seed_0"),
                "repo_id": self.options.get("norm_stats_id", "arx_x5_sim")}

    def policy_paths(self, package):
        return (package / "openpi/src", package / "openpi/packages/openpi-client/src")

    def policy_environment(self, package):
        return {"OPENPI_DATA_HOME": str(self.path("tokenizer_cache")), "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
