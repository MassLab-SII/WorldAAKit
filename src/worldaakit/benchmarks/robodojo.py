"""RoboDojo policy and RoboProbe chat routes on the same Isaac Sim tasks."""
from worldaakit.protocols import ROBOT_ROBODOJO_EEF, ROBOT_ROBODOJO_JOINT
from ._backends.robodojo.harness import RoboDojoHarness, SimulatorGpus, lost_device, observation_render_fix
from ._backends.robodojo.policy_route import CHANNEL, ChannelPolicyRoute
from ._backends.robodojo.results import CKPT_NAME
from ._backends.robodojo.roboprobe.route import RoboProbeRoute


class RoboDojo(ChannelPolicyRoute, RoboDojoHarness):
    id = RoboDojoHarness.id
    protocols = (ROBOT_ROBODOJO_JOINT, ROBOT_ROBODOJO_EEF, RoboProbeRoute.contract)
    options = RoboProbeRoute.options  # The catalog describes both routes before protocol binding.

    @classmethod
    def implementation_for(cls, protocol):
        return RoboDojoRoboProbe if protocol == RoboProbeRoute.contract.name else cls

    def __init__(self, options=None):
        super().__init__(options)
        chat_only = self.options.keys() & RoboProbeRoute.options.keys()
        if chat_only:
            raise ValueError(f"RoboDojo policy routes do not accept RoboProbe options: {sorted(chat_only)}")


class RoboDojoRoboProbe(RoboProbeRoute, RoboDojoHarness):
    protocol = RoboProbeRoute.contract
    name = "RoboDojo simulation (RoboProbe EEF scaffold)"


__all__ = ["RoboDojo", "RoboDojoRoboProbe", "CHANNEL", "CKPT_NAME", "SimulatorGpus", "lost_device",
           "observation_render_fix"]
