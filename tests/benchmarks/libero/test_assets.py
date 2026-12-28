import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from worldaakit.benchmarks import libero as entry
from worldaakit.benchmarks._backends.libero import prepare_unified

FREEZE = {"packages": {"mujoco": "2.3.7", "robosuite": "1.4.0"}, "python": [3, 10, 13]}


def inputs(root):
    assets = root / "LIBERO" / prepare_unified.ASSETS
    (assets / "scenes").mkdir(parents=True)
    (assets / "scenes/table.xml").write_text("<mujoco/>")
    (assets / "textures.png").write_bytes(b"\x89PNG")
    egl = root / "egl"
    egl.mkdir()
    (egl / "libEGL.so.1.1.0").write_bytes(b"glvnd egl")
    (egl / "libEGL.so.1").symlink_to("libEGL.so.1.1.0")
    return root / "LIBERO", egl


def generate(root):
    libero, egl = inputs(root)
    with patch.object(prepare_unified, "simulator_freeze", return_value=FREEZE):
        return prepare_unified.prepare(libero, root / "sim/bin/python", egl, root / "out")


def test_generated_artifacts_pass_the_benchmark_checks_and_a_changed_asset_fails(tmp_path):
    options = generate(tmp_path)
    assert json.loads((tmp_path / "out/simulator-freeze.json").read_text()) == FREEZE
    config = json.loads((tmp_path / "out/libero-config/config.yaml").read_text())
    assert config["assets"] == str(tmp_path / "LIBERO" / prepare_unified.ASSETS)
    benchmark = entry.Libero({"episodes": 1, **options})
    assert benchmark.egl_environment()["LD_LIBRARY_PATH"].startswith(str(tmp_path / "egl"))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with patch("worldaakit.benchmarks._backends.libero.base.isolated_layout", return_value=workspace):
        (workspace / "libero-data.json").write_text("{}")
        benchmark.materialize(SimpleNamespace(work_dir=tmp_path))
        manifest = json.loads((tmp_path / "out/libero-assets.json").read_text())
        assert json.loads((workspace / "unified-assets.json").read_text())["sha256"] == manifest["sha256"]
        (tmp_path / "LIBERO" / prepare_unified.ASSETS / "scenes/table.xml").write_text("<mujoco></mujoco>")
        with pytest.raises(ValueError, match="differ from the sealed manifest"):
            entry.Libero({"episodes": 1, **options}).materialize(SimpleNamespace(work_dir=tmp_path))
    (tmp_path / "egl/libEGL.so.1.1.0").write_bytes(b"other egl")
    with pytest.raises(ValueError, match="EGL runtime changed"):
        benchmark.egl_environment()


def test_the_same_inputs_give_identical_artifacts_and_the_output_is_never_reused(tmp_path):
    generate(tmp_path)
    first = {p.name: p.read_bytes() for p in (tmp_path / "out").rglob("*") if p.is_file()}
    again = (tmp_path / "LIBERO", tmp_path / "sim/bin/python", tmp_path / "egl")
    with patch.object(prepare_unified, "simulator_freeze", return_value=FREEZE):
        with pytest.raises(FileExistsError):
            prepare_unified.prepare(*again, tmp_path / "out")
        (tmp_path / "out").rename(tmp_path / "first")
        prepare_unified.prepare(*again, tmp_path / "out")
    assert {p.name: p.read_bytes() for p in (tmp_path / "out").rglob("*") if p.is_file()} == first


def test_driver_libraries_and_links_leaving_the_egl_directory_are_rejected(tmp_path):
    _, egl = inputs(tmp_path)
    (egl / "libEGL_nvidia.so.0").write_bytes(b"driver")
    with pytest.raises(ValueError, match="driver libraries"):
        prepare_unified.egl_manifest(egl)
    (egl / "libEGL_nvidia.so.0").unlink()
    (egl / "libOpenGL.so.0").symlink_to(tmp_path / "LIBERO" / prepare_unified.ASSETS / "textures.png")
    with pytest.raises(ValueError, match="files within"):
        prepare_unified.egl_manifest(egl)


def test_an_interpreter_outside_the_pinned_physics_stack_is_rejected():
    with pytest.raises(subprocess.CalledProcessError):
        prepare_unified.simulator_freeze(sys.executable)
