"""RoboDojo policy and RoboProbe chat routes on the same Isaac Sim tasks."""
from worldaakit.protocols import ROBOT_ROBODOJO_EEF, ROBOT_ROBODOJO_JOINT
from ._backends.robodojo.harness import RoboDojoHarness, SimulatorGpus, lost_device, observation_render_fix
from ._backends.robodojo.policy_route import CHANNEL, ChannelPolicyRoute
from ._backends.robodojo.results import CKPT_NAME
from ._backends.robodojo.roboprobe.route import RoboProbeRoute


class RoboDojo(ChannelPolicyRoute, RoboDojoHarness):
    id = RoboDojoHarness.id
    protocols = (ROBOT_ROBODOJO_JOINT, ROBOT_ROBODOJO_EEF, RoboProbeRoute.contract)
    aliases = {"robodojo-roboprobe": RoboProbeRoute.contract.name}
    options = RoboProbeRoute.options

    @classmethod
    def implementation_for(cls, protocol):
        return RoboDojoRoboProbe if protocol == RoboProbeRoute.contract.name else cls


class RoboDojoRoboProbe(RoboProbeRoute, RoboDojoHarness):
    protocol = RoboProbeRoute.contract
    name = "RoboDojo simulation (RoboProbe EEF scaffold)"


__all__ = ["RoboDojo", "RoboDojoRoboProbe", "CHANNEL", "CKPT_NAME", "SimulatorGpus", "lost_device",
           "observation_render_fix"]
