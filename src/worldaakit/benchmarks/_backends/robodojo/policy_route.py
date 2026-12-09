"""RoboDojo joint and end-effector policies use the same simulator deploy loop."""
import shutil
from pathlib import Path

from worldaakit.api.channel import connect
from worldaakit.harness.recovery import keeps_sampling_state, resumable_model
from worldaakit.protocols.robot import ROBOT_ROBODOJO_EEF, ROBOT_ROBODOJO_JOINT
from . import channel as _channel
from .recovery import Lane

CHANNEL = "WorldAAKit_Channel"
ACTION_TYPES = {ROBOT_ROBODOJO_JOINT.name: "joint", ROBOT_ROBODOJO_EEF.name: "ee"}


class ChannelPolicyRoute:
    @property
    def default_action_type(self):
        return ACTION_TYPES[self.bound_protocol] if self.bound_protocol else "ee"

    def rollout(self, case, model, context):
        answered = [name for name in ("joint_actions", "ee_actions") if name in model.ports]
        if answered != [case.metadata["action_type"] + "_actions"]:
            raise ValueError(f"{self.id}: the policy must answer the {case.metadata['action_type']}_actions of the "
                             f"{case.metadata['action_type']} track, not {answered or 'none'}")
        return super().rollout(case, model, context)

    def install_policy(self, case, service, context, root):
        """XPolicyLab's deploy loop for the lane's model, batched when the model answers every
        running environment in one call (its ``batch`` constraint)."""
        self.clear_packages(root)
        package = root / "policy" / CHANNEL
        shutil.copytree(Path(_channel.__file__).with_name("channel_package"), package,
                        ignore=shutil.ignore_patterns("__pycache__"))
        with connect(service["url"]) as policy:
            batch = bool(policy.endpoint["constraints"].get("batch"))
        self.write_deploy(case, package / "deploy.yml", policy_name=CHANNEL, protocol="ws", eval_batch=batch)
        return CHANNEL

    def recovery_lane(self, service, context, name):
        policy = connect(service["url"])
        rng = policy.endpoint["constraints"].get("policy_rng")
        stateful = keeps_sampling_state(rng)  # otherwise nothing carries between batches

        def snapshot():
            return policy.sampling_state() if stateful else {"format": rng}

        def restore(state):
            if stateful and policy.sampling_state(state) != state:
                raise ValueError("the policy did not restore its sampling state")

        return Lane(name=name, rng=rng, identity=resumable_model(service["model"]),
                    record=self.policy_record(service, context), hooks=self.hooks,
                    snapshot=snapshot, restore=restore)
