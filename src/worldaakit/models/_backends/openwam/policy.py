"""OpenWAM-alpha policies in the model's own session: the released policy server
(openwam.deploy.server at the pinned revision), built as scripts/deploy.py builds it, called
with the observation each benchmark's official OpenWAM client sends.

The clients' preprocessing is the model's: the frames as PNG (resized to their L-shape slots for
LIBERO), the state as the raw EEF vector the training reader writes, and for RoboTwin the
instruction in its training prompt template. The server buffers and replans action chunks; each
call returns one native action, sampled with a fixed seed.
"""
import numpy as np


class Server:
    def __init__(self, checkpoint, checkpoint_name):
        from openwam.deploy.server import _build_argparser, build_server_from_config, resolve_deploy_args

        args = _build_argparser().parse_args(["--ckpt-dir", str(checkpoint), "--ckpt-name", checkpoint_name,
                                              "--device", "cuda:0"])
        config, directory = resolve_deploy_args(args)
        self.server = build_server_from_config(cfg=config, ckpt_dir=directory, device=args.device,
                                               ckpt_name=args.ckpt_name)
        self.server._init_policy()

    def reset(self):
        self.server.reset()

    def act(self, payload):
        return np.asarray(self.server.predict({**payload, "type": "obs"})["action"], dtype=np.float32).reshape(-1)


def frame(artifact):
    from PIL import Image

    return np.asarray(Image.open(artifact.uri).convert("RGB"))


def libero_payload(inputs):
    """What benchmarks/libero/openwam2libero_interface.py sends: both views in their L-shape slots
    and the EEF10 state (position, 6-D rotation, gripper open scale)."""
    from benchmarks.utils import build_payload, encode_numpy_b64, libero_obs_to_eef10, resize_for_lshape_slot

    def view(name, slot):
        return encode_numpy_b64(resize_for_lshape_slot(frame(inputs[name]), slot))

    state = libero_obs_to_eef10(inputs["eef_pos"].data, inputs["eef_quat"].data, inputs["gripper_qpos"].data)
    return build_payload(head=view("image", "head_camera"), left_wrist=view("wrist_image", "left_wrist_camera"),
                         prompt=inputs["prompt"].data, state=state.tolist())


def robotwin_payload(inputs):
    """What benchmarks/robotwin/openwam2robotwin_interface.py sends: the three cameras as rendered,
    the EEF20 state of both arms and the instruction in RoboTwin's training prompt template."""
    from benchmarks.utils import build_payload, encode_numpy_b64
    from benchmarks.utils.action_conversion import robotwin_endpose_to_eef20d
    from openwam.dataloader.transforms.multiview import format_prompt_for_inference

    endpose = inputs["endpose"].data
    state = robotwin_endpose_to_eef20d(endpose["left_endpose"], endpose["right_endpose"],
                                       endpose["left_gripper"], endpose["right_gripper"])
    return build_payload(head=encode_numpy_b64(frame(inputs["head_image"])),
                         left_wrist=encode_numpy_b64(frame(inputs["left_wrist_image"])),
                         right_wrist=encode_numpy_b64(frame(inputs["right_wrist_image"])),
                         prompt=format_prompt_for_inference(inputs["prompt"].data),
                         state=[float(value) for value in state])
