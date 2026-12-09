# VBench2 fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490; local inference assets.
import os
from pathlib import Path

from ._models import local_file, local_model
from .utils import load_dimension_info


def detector_config(assets):
    from mmengine.config import Config

    config = Config.fromfile(str(Path(__file__).parent / "_anatomy/yolo_world.py"))
    config.model.backbone.text_model.model_name = str(
        local_model(assets.get("clip"), "CLIP")
    )
    value = assets.get("anatomy_data_root")
    if not value:
        raise ValueError(
            "VBench2 requires anatomy_data_root; run setup_vbench_anatomy.sh lvis"
        )
    root = Path(os.path.expandvars(str(value))).expanduser().resolve()
    dataset = config.test_dataloader.dataset
    local_file(root / "coco" / dataset.dataset.ann_file, "LVIS annotations")
    dataset.dataset.data_root = str(root / "coco")
    dataset.class_text_path = str(
        local_file(root / "texts/lvis_v1_class_texts.json", "LVIS class texts")
    )
    return config


def check_detector_dataset(assets):
    """Follow init_detector's default palette branch without loading weights."""
    import copy
    from mmengine.registry import init_default_scope
    from mmdet.registry import DATASETS

    config = detector_config(assets)
    init_default_scope(config.get("default_scope", "mmdet"))
    dataset = copy.deepcopy(config.test_dataloader.dataset)
    dataset.lazy_init = True
    DATASETS.build(dataset).metainfo


def compute_human_anatomy(json_dir, device, submodules_dict, **kwargs):
    from ._anatomy.detect import compute_abnormality

    config = str(
        Path(__file__).parent / "_anatomy/simmim_finetune__vit_base__img224__800ep.yaml"
    )
    modules = {
        "detector_config": detector_config(submodules_dict),
        "detector_weights": str(
            local_file(submodules_dict.get("yolo_checkpoint"), "YOLO-World checkpoint")
        ),
        "analyzer_configs": {
            name: {
                "cfg_path": config,
                "weight_path": str(
                    local_file(
                        submodules_dict.get(f"anatomy_{name}_checkpoint"),
                        f"{name} anomaly checkpoint",
                    )
                ),
                "threshold": threshold,
            }
            for name, threshold in (
                ("human", 0.4545454545454546),
                ("face", 0.30303030303030304),
                ("hand", 0.3232),
            )
        },
        "batch_size": 128,
    }
    videos, _ = load_dimension_info(json_dir, "human_anatomy", "en")
    return compute_abnormality(videos, device, modules, **kwargs)
