"""The lane's model behind XPolicyLab's model-client interface, in RoboDojo's simulator process.

RoboDojo's evaluation environment and the deploy loops talk to a policy through
``model_client.call(func_name, **kwargs)``. ``client`` (an audited-entry hook) installs
``ChannelModelClient`` as XPolicyLab's ``WsModelClient`` before the environment imports it, so
``--policy_server_url`` names the lane's channel. It keeps the policy-server methods the loops
use: ``reset``; ``update_obs(_batch)``, which keeps the latest observation of each environment
as XPolicyLab's models do; and ``get_action(_batch)``, one unified call for those environments.
A model whose endpoint constraint ``observations`` is ``every_step`` acknowledges every executed
action with the observation after it (a history or memory of the episode): each call then carries
every observation an environment reported since its last action request, in order, and ``steps``
counts them per environment.
A restorable sampling stream continues across resets, as with one policy server per task.
With ``WORLDAAKIT_ROBODOJO_RECORD`` set, every call's observations are recorded there for
offline debugging.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import pickle

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
# The answers RoboDojo executes, by the action type of its evaluation track.
ACTIONS = {"ee_actions": "ee", "joint_actions": "joint"}


def float32(value):
    """An action as RoboDojo's environment receives it: float32 arrays."""
    import numpy as np

    if isinstance(value, dict):
        return {key: float32(item) for key, item in value.items()}
    return np.asarray(value, dtype=np.float32)


class ChannelModelClient:
    def __init__(self, url, **_):
        from worldaakit.api.channel import connect
        from worldaakit.harness.recovery import keeps_sampling_state

        self.channel = connect(url)
        self.action = next((name for name in ACTIONS if name in self.channel.ports), None)
        self.restorable = keeps_sampling_state(self.channel.endpoint["constraints"].get("policy_rng"))
        self.observations, self.resets, self.calls = [], 0, 0
        self.every_step = self.channel.endpoint["constraints"].get("observations") == "every_step"
        self.reported = {}  # every_step: env_idx -> observations since its last action request
        self.record = os.environ.get("WORLDAAKIT_ROBODOJO_RECORD")

    def call(self, func_name, **kwargs):
        if func_name == "reset":
            state = self.channel.sampling_state() if self.restorable else None
            self.channel.reset(f"reset-{self.resets}")
            self.resets += 1
            self.observations, self.reported = [], {}
            if state is not None:
                self.channel.sampling_state(state)
            return None
        if func_name in ("update_obs", "update_obs_batch"):
            observations = kwargs["obs"]
            self.observations = [observations] if isinstance(observations, dict) else list(observations)
            if self.every_step:
                for index, obs in enumerate(self.observations):
                    self.reported.setdefault(int(obs.get("env_idx", index)), []).append(obs)
            return None
        if func_name == "get_action":
            return self.act([self.observations[0].get("env_idx", 0)])[0]
        if func_name == "get_action_batch":
            return self.act([int(slot) for slot in kwargs["obs"]])
        raise ValueError(f"the lane's policy does not answer {func_name!r}")

    def act(self, slots):
        stored = {int(obs.get("env_idx", index)): obs for index, obs in enumerate(self.observations)}
        missing = [slot for slot in slots if slot not in stored]
        if missing:
            raise ValueError(f"no stored observation for env_idx {missing}; update_obs_batch first")
        batch = [stored[slot] for slot in slots]
        steps = None
        if self.every_step:
            batch = [self.reported.pop(slot) for slot in slots]
            steps, batch = [len(items) for items in batch], [obs for items in batch for obs in items]
        if self.record:
            directory = Path(self.record)
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / f"call-{os.getpid()}-{self.calls:06d}.pkl").open("wb") as handle:
                pickle.dump({"resets": self.resets, "slots": slots, "observations": batch}, handle)
        self.calls += 1
        answer = self.channel.invoke({
            **{camera: [obs["vision"][camera]["color"] for obs in batch] for camera in CAMERAS},
            "state": [obs["state"] for obs in batch], "instruction": [obs["instruction"] for obs in batch],
            "env_idx": slots, **({"steps": steps} if steps else {})})[self.action]
        return [[float32(action) for action in chunk] for chunk in answer]

    def close(self):
        self.channel.close()


@contextmanager
def client():
    """The audited-entry hook: XPolicyLab's websocket client replaced by ``ChannelModelClient``."""
    from client_server.ws import model_client

    original, model_client.WsModelClient = model_client.WsModelClient, ChannelModelClient
    try:
        yield
    finally:
        model_client.WsModelClient = original
