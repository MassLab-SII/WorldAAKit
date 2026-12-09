"""Write and check the four runtime artifacts that ``libero-unified`` requires, on CPU.

    python -m worldaakit.benchmarks._backends.libero.prepare_unified --libero-root LIBERO \\
        --environment SIMULATOR_PYTHON --egl-dir EGL_LIBRARY_DIR --out NEW_DIR

``--environment`` is the simulator's interpreter (or its environment directory); it must pass the
benchmark's own runtime check (Python 3.10 and the pinned physics stack). ``--egl-dir`` holds the
isolated GLVND user-space libraries (libEGL, libGLdispatch, libOpenGL), never NVIDIA driver
libraries. The output directory receives ``libero-assets.json``, ``simulator-freeze.json``,
``egl-manifest.json`` and ``libero-config/config.yaml``, the values of the benchmark options
``assets_manifest``, ``runtime_freeze``, ``egl_manifest`` and ``libero_config``. Nothing records a
time, so the same inputs give byte-identical files and the same result identity. The benchmark
validates the artifacts with the functions below.
"""
import argparse
import json
from pathlib import Path
import subprocess

from worldaakit.io import digest_file, stable_hash, write_json
from worldaakit.runtime import worker_check

from . import unified

ASSETS = "libero/libero/assets"
# The package inventory of the archived libero-unified-v1 freeze: every distribution the
# interpreter sees without user site-packages or PYTHONPATH, keyed by its lowercased name.
FREEZE = ("import sys,json,importlib.metadata as m;print(json.dumps({'python':list(sys.version_info[:3]),"
          "'packages':{d.metadata['Name'].lower():d.version for d in m.distributions()}},sort_keys=True))")
DRIVER_LIBRARIES = ("nvidia", "libcuda")


def runtime_check():
    """The check the benchmark runs in the simulator interpreter before a run."""
    return worker_check(f"{unified.__name__}:check_runtime") + f"from {unified.__name__} import check_runtime; check_runtime()\n"


def asset_files(libero_root):
    """Every file below LIBERO's assets directory, by relative path, with its SHA-256."""
    root = Path(libero_root) / ASSETS
    return {str(p.relative_to(root)): digest_file(p) for p in sorted(root.rglob("*")) if p.is_file()}


def read_assets_manifest(path):
    manifest = json.loads(Path(path).read_text())
    if not manifest.get("files") or manifest.get("sha256") != stable_hash(manifest["files"]):
        raise ValueError("invalid LIBERO assets manifest")
    return manifest


def check_assets(libero_root, manifest):
    if asset_files(libero_root) != manifest["files"]:
        raise ValueError("LIBERO assets differ from the sealed manifest")


def egl_library_dir(path):
    """The library directory of a prepared isolated EGL runtime whose files are unchanged."""
    manifest = json.loads(Path(path).read_text())
    if manifest.get("status") != "prepared" or manifest.get("driver_libraries_copied") is not False:
        raise ValueError("invalid isolated EGL runtime")
    for item in manifest["files"]:
        if digest_file(item["path"]) != item["sha256"]:
            raise ValueError("EGL runtime changed")
    return manifest["library_dir"]


def egl_manifest(library_dir):
    """Each library (or symlink to one) in ``library_dir`` with the bytes and SHA-256 it resolves to."""
    library_dir = Path(library_dir).absolute()
    files = []
    for path in sorted(library_dir.iterdir()):
        if any(name in path.name.lower() for name in DRIVER_LIBRARIES):
            raise ValueError(f"isolated EGL runtime must not contain driver libraries: {path.name}")
        target = path.resolve()
        if not target.is_file() or target.parent != library_dir.resolve():
            raise ValueError(f"EGL runtime entries must be files within {library_dir}: {path.name}")
        files.append({"path": str(path), "bytes": target.stat().st_size, "sha256": digest_file(path),
                      "symlink": target.name if path.is_symlink() else None})
    if not files:
        raise ValueError(f"no libraries in {library_dir}")
    return {"status": "prepared", "library_dir": str(library_dir), "files": files, "driver_libraries_copied": False}


def simulator_freeze(python):
    """Run the benchmark's runtime check in ``python``, then list its packages."""
    subprocess.run([str(python), "-I", "-c", runtime_check()], check=True)
    return json.loads(subprocess.check_output([str(python), "-I", "-c", FREEZE], text=True))


def libero_config(libero_root):
    """LIBERO's config.yaml (JSON is valid YAML), naming the directories below ``libero_root``."""
    benchmark = Path(libero_root) / "libero/libero"
    return {"benchmark_root": str(benchmark), "assets": str(benchmark / "assets"),
            "bddl_files": str(benchmark / "bddl_files"), "init_states": str(benchmark / "init_files"),
            "datasets": str(Path(libero_root) / "libero/datasets")}


def prepare(libero_root, environment, egl_dir, out):
    """Write the four artifacts below ``out`` (a new directory); returns the benchmark options."""
    libero_root, environment, egl_dir, out = (Path(p).expanduser().absolute()
                                              for p in (libero_root, environment, egl_dir, out))
    python = environment / "bin/python" if environment.is_dir() else environment
    if not (libero_root / ASSETS).is_dir():
        raise ValueError(f"{libero_root} has no {ASSETS} directory")
    files = asset_files(libero_root)
    if not files:
        raise ValueError(f"{libero_root / ASSETS} is empty")
    egl = egl_manifest(egl_dir)
    freeze = simulator_freeze(python)
    out.mkdir(parents=True)
    options = {"assets_manifest": out / "libero-assets.json", "runtime_freeze": out / "simulator-freeze.json",
               "egl_manifest": out / "egl-manifest.json", "libero_config": out / "libero-config"}
    write_json(options["assets_manifest"], {"files": files, "sha256": stable_hash(files)})
    write_json(options["runtime_freeze"], freeze)
    write_json(options["egl_manifest"], egl)
    options["libero_config"].mkdir()
    write_json(options["libero_config"] / "config.yaml", libero_config(libero_root))
    read_assets_manifest(options["assets_manifest"])
    egl_library_dir(options["egl_manifest"])
    return {"libero_root": str(libero_root), **{name: str(path) for name, path in options.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("libero-root", "environment", "egl-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    options = prepare(args.libero_root, args.environment, args.egl_dir, args.out)
    print(json.dumps(options, indent=2))


if __name__ == "__main__":
    main()
