"""FluxVLA builds of the Cosmos 3 action models, loaded strictly from one checkpoint.

RoboDojo (Edge, Nano): the three views, the instruction and the 14-D joint state go through the
evaluation transforms of the checkpoint's FluxVLA config (embodiment 31, 25 fps, no state row);
``predict_action`` samples a normalized 32-step chunk from the process's torch generators, which
is quantile-denormalized once. RoboTwin (Nano): the views are composed as in training, the state
is mean-std normalized and prepended (embodiment 21, 15 fps); the chunk is denormalized once.
Both seed torch with 123 before building the network, so the sampling stream after loading is the
one every evaluation started from.
"""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from .codec import CHUNK, DIM, pack_joints, twin_observation

# What a FluxVLA training config names besides the checkpoint (base transformer, VAE, vision
# encoder, freshly initialized action head): none is loaded, every tensor comes from the checkpoint.
CHECKPOINT_ONLY = {"pretrained_name_or_path": None, "reinitialize_action_policy": False}


def release_configs(release):
    """The model and evaluation configs of a released FluxVLA run directory (``config.json``,
    ``dataset_statistics.json``, ``tokenizer/``), as our evaluation of the published Nano RoboDojo
    checkpoint used them: its inference model and evaluation sections, with the release's own
    tokenizer, the SDPA attention the same FluxVLA implementation supports, and the one numeric
    setting JSON serialized as a string restored."""
    release = Path(release)
    published = json.loads((release / "config.json").read_text())
    if (published["eval"]["eval_chunk_size"] != CHUNK or published["model"]["ori_action_dim"] != DIM
            or published["model"]["action_horizon"] != CHUNK):
        raise ValueError(f"{release}: not a 32-step 14-D FluxVLA release")
    model = deepcopy(published["inference_model"])
    text = model["vlm_backbone"]["vlm_config"]["text_config"]
    text["rms_norm_eps"] = float(text["rms_norm_eps"])
    model["packed_attention_backend"] = "sdpa"
    evaluation = deepcopy(published["eval"])
    for transform in evaluation["dataset"]["transforms"]:
        if "tokenizer" in transform:
            transform["tokenizer"]["model_path"] = str(release / "tokenizer")
    return model, evaluation


def model_config(config):
    """``config`` loading every tensor from the checkpoint alone."""
    config = deepcopy(config)
    config.update(CHECKPOINT_ONLY)
    config["vision_vae"]["pretrained_name_or_path"] = None
    config["vlm_backbone"]["vision_encoder_path"] = None  # include_visual=False
    return config


def build(config, checkpoint, state, *, deterministic=False, device="cuda:0"):
    """The network of ``config`` with the tensors ``state(checkpoint)`` returns, strictly."""
    import torch
    from fluxvla.engines import build_vla_from_cfg

    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)
    net = build_vla_from_cfg(model_config(config))
    loaded = state(checkpoint)
    net.load_state_dict(loaded, strict=True, assign=True)  # each saved dtype is kept
    del loaded
    return net.to(device).eval()


def state_dict(checkpoint):
    """A FluxVLA state-dict checkpoint (``model.pt`` or ``.safetensors``)."""
    from fluxvla.engines.runners.robotwin_eval_runner import _load_state_dict

    return _load_state_dict(Path(checkpoint))


def training_state(checkpoint):
    """The model tensors of a FluxVLA training checkpoint (its ``model`` entry), memory-mapped;
    optimizer state is never copied."""
    import torch

    state = torch.load(str(checkpoint), mmap=True, map_location="cpu", weights_only=False)
    return state.pop("model")


def robodojo_sample(observation):
    """One RoboDojo observation as FluxVLA's RoboDojo evaluation dataset presents it."""
    sample = {"task_description": observation["instruction"], "states": pack_joints(observation["state"])}
    for destination, camera in (("cam_high", "cam_head"), ("cam_left_wrist", "cam_left_wrist"),
                                ("cam_right_wrist", "cam_right_wrist")):
        image = np.asarray(observation["vision"][camera])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"{camera} must be an HxWx3 uint8 image")
        sample[destination] = image
    return sample


def robodojo_configs(binding):
    """The model and evaluation configs of a RoboDojo ``binding``: a released run directory, or
    ``model-config.json`` and ``eval-config.json``."""
    binding = Path(binding)
    if (binding / "config.json").is_file():
        return release_configs(binding)
    return (json.loads((binding / "model-config.json").read_text()),
            json.loads((binding / "eval-config.json").read_text()))


class RoboDojoPolicy:
    """A 32-step joint chunk per running environment, in slot order. ``binding`` holds
    ``model-config.json`` and ``eval-config.json``, or is a released run directory."""

    def __init__(self, binding, checkpoint, statistics, *, deterministic):
        import torch
        from fluxvla.engines import build_transform_from_cfg

        config, evaluation = robodojo_configs(binding)
        self.torch = torch
        self.net = build(config, checkpoint, state_dict, deterministic=deterministic)
        self.transforms = [build_transform_from_cfg(t) for t in evaluation["dataset"]["transforms"]]
        self.denorm = build_transform_from_cfg(dict(evaluation["denormalize_action"],
                                                    norm_stats=json.loads(Path(statistics).read_text())))

    def act(self, observations):
        torch = self.torch
        samples = [robodojo_sample(observation) for observation in observations]
        chunks = []
        for sample in samples:
            row = deepcopy(sample)
            for transform in self.transforms:
                row = transform(row)
            batch = dict(images=row["pixel_values"].unsqueeze(0).to("cuda:0"),
                         lang_tokens=torch.as_tensor(row["lang_tokens"]).unsqueeze(0).to("cuda:0"),
                         embodiment_ids=torch.tensor([31], device="cuda:0"), raw_action_dim=DIM,
                         conditioning_fps=torch.tensor([25.], device="cuda:0"), prepend_state_to_action=False)
            # These checkpoints were trained without a state action token.
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                normalized = self.net.predict_action(**batch)
            if tuple(normalized.shape) != (1, CHUNK, DIM) or not torch.isfinite(normalized).all():
                raise RuntimeError(f"FluxVLA returned {tuple(normalized.shape)}, expected (1, 32, 14)")
            chunks.append(np.asarray(self.denorm({"action": normalized.float().cpu().numpy()}), dtype=np.float32))
        return chunks


def compose_twin_rgb(views):
    """RoboTwin training's view composition (``twin_visuals.compose_twin_rgb`` without
    augmentation): head 192x256 over both wrists at 96x128, reflection-padded to 320x256."""
    import torch
    import torch.nn.functional as F
    from torchvision.transforms import functional as TF

    head = TF.resize(views[0], [192, 256], antialias=True)
    wrists = torch.cat([TF.resize(v, [96, 128], antialias=True) for v in views[1:]], dim=-1)
    clip = F.pad(torch.cat([head, wrists], dim=-2), (0, 0, 16, 16), mode="reflect")
    return clip.permute(1, 0, 2, 3).contiguous()


class RoboTwinInputs:
    """A RoboTwin observation as the FluxVLA training transforms of ``binding`` present it
    (``dataset-config.json``, without caption dropout; ``normalization.json``), and the inverse
    of its action normalization."""

    def __init__(self, binding):
        from fluxvla.engines import build_transform_from_cfg

        binding = Path(binding)
        dataset = json.loads((binding / "dataset-config.json").read_text())
        self.stats = json.loads((binding / "normalization.json").read_text())["robotwin_all"]
        self.transforms = {}
        for transform in dataset["transforms"]:
            if transform["type"] in ("ProcessCosmos3Prompt", "NormalizeStatesAndActions"):
                transform = deepcopy(transform)
                if transform["type"] == "ProcessCosmos3Prompt":
                    transform["cfg_dropout_rate"] = 0.
                self.transforms[transform["type"]] = build_transform_from_cfg(transform)
        self.denorm = build_transform_from_cfg(dict(
            type="DenormalizePrivateAction", norm_stats={"robotwin_all": self.stats}, statistic_name="robotwin_all",
            norm_type="mean_std", action_dim=DIM, clip_normalized_action=False))

    def __call__(self, inputs):
        import torch

        joints, images = twin_observation(inputs)
        # Training composes 33 frames; inference observes one, repeated only for the shape.
        views = [torch.from_numpy(v.copy()).permute(2, 0, 1)[None].expand(33, -1, -1, -1) for v in images]
        first = compose_twin_rgb(views)[:, :1].float() / 255. * 2. - 1.
        row = {"images": first, "states": joints, "stats": self.stats, "task_description": inputs["prompt"],
               "embodiment_ids": np.array(21), "conditioning_fps": np.array(15., np.float32),
               "prepend_state_to_action": True}
        row = self.transforms["NormalizeStatesAndActions"](row)
        return self.transforms["ProcessCosmos3Prompt"](row)

    def decode(self, normalized):
        # predict_action already dropped the state row: denormalize once, nothing else.
        return np.asarray(self.denorm({"action": normalized}), dtype=np.float32)


class RoboTwinPolicy:
    """A 32-step joint chunk for one RoboTwin observation. ``binding`` holds ``model-config.json``,
    ``dataset-config.json`` (the training transforms) and ``normalization.json``; ``checkpoint`` is a
    FluxVLA training checkpoint."""

    def __init__(self, binding, checkpoint):
        import torch

        self.torch = torch
        self.net = build(json.loads((Path(binding) / "model-config.json").read_text()), checkpoint, training_state)
        self.inputs = RoboTwinInputs(binding)

    def __call__(self, inputs):
        torch = self.torch
        row = self.inputs(inputs)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            normalized = self.net.predict_action(
                images=row["images"][None].to("cuda:0"),
                lang_tokens=torch.as_tensor(row["text_token_ids"])[None].to("cuda:0"),
                states=torch.as_tensor(row["states"]).float()[None].to("cuda:0"),
                embodiment_ids=torch.tensor([21], device="cuda:0"), raw_action_dim=DIM,
                conditioning_fps=torch.tensor([15.], device="cuda:0"), prepend_state_to_action=True)
        if tuple(normalized.shape) != (1, CHUNK, DIM) or not torch.isfinite(normalized).all():
            raise RuntimeError(f"FluxVLA returned {tuple(normalized.shape)}, expected (1, 32, 14)")
        return self.inputs.decode(normalized.float().cpu().numpy())
