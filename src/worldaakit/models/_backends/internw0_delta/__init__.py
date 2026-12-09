"""InternW0-Delta policies in the model's own session, from the pinned InternW0-Delta source."""
import os
from pathlib import Path


def prepare_environment(source, models, vlm, work_dir):
    """What the official entry points read from the environment: the backbone root (Wan2.2-TI2V-5B,
    the DiffSynth-converted T5/VAE and the Wan2.1 UMT5 tokenizer), the VLM directory, no downloads,
    and a LIBERO configuration directory outside the source tree. Returns the source root."""
    source = Path(source).resolve()
    os.environ.update({"WAM_CHECKPOINT_ROOT": str(Path(models).resolve()), "WAM_VLM_PATH": str(Path(vlm).resolve()),
                       "DIFFSYNTH_SKIP_DOWNLOAD": "true", "WAM_LIBERO_REPO": "LIBERO",
                       "LIBERO_CONFIG_PATH": str(Path(work_dir) / "internw0-delta-libero-config")})
    return source


def compose(source, config_name, overrides=()):
    """The official evaluation config ``configs/<config_name>`` composed with ``overrides``."""
    from hydra import compose as hydra_compose
    from hydra import initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(Path(source) / "configs")):
        return hydra_compose(config_name=config_name, overrides=list(overrides))
