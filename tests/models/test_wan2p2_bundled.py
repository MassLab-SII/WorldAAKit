"""CPU checks for the bundled official Wan source and its adapter boundary."""
from __future__ import annotations

import ast
import hashlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from worldaakit.contracts import Artifact, Request
from worldaakit.models.wan2p2 import Wan2p2I2VA14BOfficial
from worldaakit.models.wan2p2 import Wan2p2TI2V5BOfficial
import worldaakit


PACKAGE = Path(worldaakit.__file__).parent
BACKEND = PACKAGE / "models/_backends/wan2p2/_vendor"
NAMESPACE = "worldaakit.models._backends.wan2p2._vendor"
REVISION = "42bf4cfaa384bc21833865abc2f9e6c0e67233dc"


def test_bundled_wan_source_has_a_closed_relative_import_graph():
    """A missing internal file would otherwise fail only in the GPU worker."""
    for path in BACKEND.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] != "wan" for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if not node.level:
                    assert (node.module or "").split(".")[0] != "wan"
                    continue
                base = path.parent
                for _ in range(node.level - 1):
                    base = base.parent
                relative = base.joinpath(*(node.module or "").split("."))
                candidates = [relative] if node.module else [base / alias.name for alias in node.names]
                for target in candidates:
                    assert target.with_suffix(".py").is_file() or (target / "__init__.py").is_file(), (
                        path, node.lineno, target
                    )


def test_bundled_wan_preserves_upstream_license_and_notice():
    root = PACKAGE.parents[1]
    assert len(list(BACKEND.rglob("*.py"))) == 23
    notice = (root / "THIRD-PARTY-NOTICES.md").read_text(encoding="utf-8")
    assert REVISION in notice
    assert "models/_backends/wan2p2/_vendor/" in notice
    license_file = root / "LICENSE"
    assert hashlib.sha256(license_file.read_bytes()).hexdigest() == (
        "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
    )


@pytest.mark.parametrize("adapter", (Wan2p2TI2V5BOfficial, Wan2p2I2VA14BOfficial))
@pytest.mark.parametrize("repo", ("/old/wan-checkout", "", None))
def test_official_wan_rejects_removed_repo_option(adapter, repo):
    with pytest.raises(ValueError, match=r"bundles its official backend; remove options\.repo"):
        adapter({"repo": repo})


@pytest.mark.parametrize("adapter", (Wan2p2TI2V5BOfficial, Wan2p2I2VA14BOfficial))
@pytest.mark.parametrize("existing_environment", (False, True))
def test_official_wan_requirements_need_weights_and_dependencies_without_a_checkout(
    tmp_path, adapter, existing_environment
):
    environment = str(tmp_path) if existing_environment else "worldaakit-wan"
    model = adapter({"checkpoint": str(tmp_path / "weights"), "environment": environment})
    requirements = model.requirements_for_run()
    assert next(value for key, value in requirements.items() if key.startswith("assets-"))["paths"] == [str(tmp_path / "weights")]
    assert requirements[model.runtime_id]["kind"] == ("venv" if existing_environment else "conda")
    assert model.execution["predict"].cwd is None
    for requirement in requirements.values():
        assert "import_roots" not in requirement
        assert "PYTHONPATH" not in requirement.get("environment", {})


@pytest.mark.parametrize("endpoint", ("t2v", "i2v"))
def test_ti2v_uses_bundled_pipeline_and_preserves_generation_parameters(tmp_path, endpoint):
    inputs = {"prompt": Artifact.value("core.text", "a ball falling")}
    if endpoint == "i2v":
        image = tmp_path / "frame.png"
        Image.new("RGB", (160, 90)).save(image)
        inputs["image"] = Artifact("core.image", uri=str(image))
    request = Request("case", endpoint, inputs, ("video",), parameters={
        "frames": 49, "steps": 17, "fps": 24, "guidance": 4.5, "seed": 7,
        "negative_prompt": "blur", "shift": 3.0, "solver": "dpm++",
    })
    pipeline = MagicMock()
    constructor = MagicMock(return_value=pipeline)

    def save_video(**kwargs):
        Path(kwargs["save_file"]).write_bytes(b"video")

    save = MagicMock(side_effect=save_video)
    modules = {
        "torch": SimpleNamespace(cuda=MagicMock()),
        NAMESPACE: SimpleNamespace(WanTI2V=constructor),
        f"{NAMESPACE}.configs": SimpleNamespace(WAN_CONFIGS={"ti2v-5B": object()}),
        f"{NAMESPACE}.utils.utils": SimpleNamespace(save_video=save),
        # An independently installed Wan package must never be selected.
        "wan": SimpleNamespace(WanTI2V=MagicMock(side_effect=AssertionError("external Wan used"))),
    }
    model = Wan2p2TI2V5BOfficial({"checkpoint": str(tmp_path / "weights"), "cpu_offload": True})
    original_path = list(sys.path)
    output = tmp_path / "output.mp4"
    with patch.dict(sys.modules, modules):
        generate = model._load_generator(request)
        generate(request, output)
    assert sys.path == original_path
    assert output.read_bytes() == b"video"
    assert not output.with_suffix(".part.mp4").exists()
    kwargs = pipeline.generate.call_args.kwargs
    assert pipeline.generate.call_args.args == ("a ball falling",)
    assert {key: value for key, value in kwargs.items() if key != "img"} == {
        "max_area": 1248 * 704 if endpoint == "i2v" else 1280 * 704,
        "frame_num": 49, "shift": 3.0, "sample_solver": "dpm++", "sampling_steps": 17,
        "guide_scale": 4.5, "n_prompt": "blur", "seed": 7, "offload_model": True,
    }
    assert kwargs["img"].size == (1248, 704) if endpoint == "i2v" else kwargs["img"] is None
    assert save.call_args.kwargs["fps"] == 24
    assert constructor.call_args.kwargs["checkpoint_dir"] == str(tmp_path / "weights")


def test_ti2v_official_can_preserve_native_wan_size_and_image(tmp_path):
    image = tmp_path / "frame.png"
    Image.new("RGB", (32, 24)).save(image)
    request = Request("case", "i2v", {
        "prompt": Artifact.value("core.text", "move forward"),
        "image": Artifact("core.image", uri=str(image)),
    }, ("video",), parameters={"width": 832, "height": 480, "image_preprocess": "native",
                              "frames": 81, "steps": 10, "guidance": 6.0, "shift": 5.0,
                              "seed": 42, "fps": 24})
    pipeline = MagicMock()
    modules = {
        "torch": SimpleNamespace(cuda=MagicMock()),
        NAMESPACE: SimpleNamespace(WanTI2V=MagicMock(return_value=pipeline)),
        f"{NAMESPACE}.configs": SimpleNamespace(WAN_CONFIGS={"ti2v-5B": object()}),
        f"{NAMESPACE}.utils.utils": SimpleNamespace(
            save_video=lambda **kwargs: Path(kwargs["save_file"]).write_bytes(b"video")),
    }
    model = Wan2p2TI2V5BOfficial({"checkpoint": str(tmp_path / "weights"), "convert_model_dtype": True})
    with patch.dict(sys.modules, modules):
        model._load_generator(request)(request, tmp_path / "output.mp4")
    kwargs = pipeline.generate.call_args.kwargs
    assert kwargs["img"].size == (32, 24)
    assert kwargs["size"] == (832, 480)
    assert kwargs["max_area"] == 832 * 480
    assert kwargs["frame_num"] == 81
    assert kwargs["sampling_steps"] == 10
    assert kwargs["guide_scale"] == 6.0
    assert modules[NAMESPACE].WanTI2V.call_args.kwargs["convert_model_dtype"] is True


@pytest.mark.parametrize("rank", (0, 1))
def test_a14b_preserves_one_group_and_rank_zero_publication(tmp_path, rank):
    image = tmp_path / "frame.png"
    Image.new("RGB", (16, 16)).save(image)
    request = Request("case", "i2v", {
        "prompt": Artifact.value("core.text", "a falling ball"),
        "image": Artifact("core.image", uri=str(image)),
    }, ("video",), parameters={"guidance": 4.5, "seed": 7})
    dist = MagicMock()
    dist.is_initialized.return_value = True
    pipeline = MagicMock()
    constructor = MagicMock(return_value=pipeline)
    init = MagicMock()

    def save_video(tensor, filename, **kwargs):
        Path(filename).write_bytes(b"video")

    save = MagicMock(side_effect=save_video)
    modules = {
        "torch": SimpleNamespace(distributed=dist, cuda=MagicMock()),
        "torch.distributed": dist,
        NAMESPACE: SimpleNamespace(WanI2V=constructor),
        f"{NAMESPACE}.configs": SimpleNamespace(
            WAN_CONFIGS={"i2v-A14B": SimpleNamespace(sample_guide_scale=(3, 4), sample_shift=5, sample_fps=16)},
            MAX_AREA_CONFIGS={"480*832": 480 * 832},
        ),
        f"{NAMESPACE}.distributed.util": SimpleNamespace(init_distributed_group=init),
        f"{NAMESPACE}.utils.utils": SimpleNamespace(save_video=save),
    }
    model = Wan2p2I2VA14BOfficial({"checkpoint": str(tmp_path / "weights")})
    output = tmp_path / "output.mp4"
    original_path = list(sys.path)
    with patch.dict(sys.modules, modules), patch.dict(os.environ, {
        "RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": "2",
    }):
        generate = model._load_generator(request)
        generate(request, output)
        model.close()
    assert sys.path == original_path
    dist.init_process_group.assert_called_once_with("nccl", init_method="env://")
    init.assert_called_once_with()
    assert dist.barrier.call_count == 2
    dist.broadcast_object_list.assert_called_once()
    dist.destroy_process_group.assert_called_once_with()
    assert output.exists() == (rank == 0)
    assert save.call_count == (1 if rank == 0 else 0)
    assert pipeline.generate.call_args.kwargs == {
        "max_area": 480 * 832, "frame_num": 81, "shift": 5.0, "sample_solver": "unipc",
        "sampling_steps": 40, "guide_scale": (4.5, 4.5), "seed": 7, "offload_model": False,
    }
    assert constructor.call_args.kwargs["rank"] == rank
    assert constructor.call_args.kwargs["t5_fsdp"] is True
    assert constructor.call_args.kwargs["dit_fsdp"] is True
    assert constructor.call_args.kwargs["use_sp"] is True
