"""Pinned Git source preparation shared by all integrations."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from .io import digest_file, stable_hash, write_json
from .setup import Probe, Provider

MARKER = ".worldaakit-source.json"


def source_definition(options):
    """Transport mirrors do not change source identity."""
    result = {k: v for k, v in options.items() if k not in {"mirror", "depends_on"}}
    result["patches"] = [
        {"name": Path(p).name, "sha256": digest_file(Path(p)) if Path(p).is_file() else None}
        for p in options.get("patches", ())
    ]
    result["submodules"] = {name: source_definition(value) for name, value in options.get("submodules", {}).items()}
    return result


def _git(path, *arguments):
    return subprocess.check_output(["git", "-C", str(path), *arguments], stderr=subprocess.STDOUT,
                                   env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}, timeout=600)


def _files(root, definition, prefix=""):
    names = _git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z").decode().split("\0")
    result = {}
    for name in names:
        if not name or name == MARKER:
            continue
        path = root / name
        relative = str(Path(prefix) / name)
        if path.is_symlink():
            result[relative] = {"symlink": os.readlink(path)}
        elif path.is_file():
            result[relative] = {"sha256": digest_file(path)}
    for name, child in definition.get("submodules", {}).items():
        result.update(_files(root / name, child, str(Path(prefix) / name)))
    return result


class GitProvider(Provider):
    def probe(self, requirement):
        root = Path(str(requirement.options.get("path", ""))).expanduser()
        marker = root / MARKER
        if not marker.is_file():
            return Probe(False, f"source {root} is not prepared")
        try:
            record = json.loads(marker.read_text())
            definition = source_definition(requirement.options)
            if record["definition"] != definition:
                return Probe(False, f"source definition changed: {root}")
            for name, identity in record["files"].items():
                path = root / name
                if "symlink" in identity:
                    valid = path.is_symlink() and os.readlink(path) == identity["symlink"]
                else:
                    valid = path.is_file() and digest_file(path) == identity["sha256"]
                if not valid:
                    return Probe(False, f"source file changed or missing: {path}")
            observed = stable_hash(record)
            return Probe(True, f"pinned source ready: {root}", observed,
                         {"source_manifest": str(marker), "revision": requirement.options["revision"],
                          "files": len(record["files"])})
        except (OSError, ValueError, KeyError) as error:
            return Probe(False, f"cannot validate source {root}: {error}")

    @classmethod
    def _checkout(cls, root, options):
        revision = str(options.get("revision", ""))
        if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
            raise ValueError("Git sources require a full commit SHA")
        url = str(options.get("url", ""))
        if not url:
            raise ValueError("Git sources require url")
        mirror = options.get("mirror")
        if mirror:
            subprocess.run(["git", "clone", "--no-hardlinks", "--no-checkout", str(mirror), str(root)],
                           check=True, capture_output=True, text=True, timeout=600,
                           env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"})
            _git(root, "remote", "set-url", "origin", url)
        else:
            root.mkdir(parents=True, exist_ok=True)
            _git(root, "init")
            _git(root, "remote", "add", "origin", url)
        try:
            _git(root, "cat-file", "-e", revision + "^{commit}")
        except subprocess.CalledProcessError:
            for attempt in range(3):
                try:
                    _git(root, "fetch", "--depth", "1", "origin", revision)
                    break
                except subprocess.CalledProcessError:
                    if attempt == 2:
                        raise
                    time.sleep(attempt + 1)
        _git(root, "checkout", "--detach", revision)
        if _git(root, "rev-parse", "HEAD").decode().strip().lower() != revision.lower():
            raise RuntimeError("source checkout did not resolve to the pinned revision")
        for name, child in options.get("submodules", {}).items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("submodule paths must stay inside the source tree")
            destination = root / relative
            if destination.exists() and any(destination.iterdir()):
                raise ValueError(f"submodule destination is not empty: {destination}")
            if destination.exists():
                destination.rmdir()
            cls._checkout(destination, child)
        for patch in options.get("patches", ()):
            _git(root, "apply", "--check", str(Path(patch).resolve()))
            _git(root, "apply", str(Path(patch).resolve()))

    def prepare(self, requirement):
        probe = self.probe(requirement)
        if probe.ready:
            return probe
        root = Path(str(requirement.options.get("path", ""))).expanduser().resolve()
        if root.exists():
            return Probe(False, f"refusing to overwrite an unverified source tree: {root}; choose a new cache path")
        root.parent.mkdir(parents=True, exist_ok=True)
        temporary_parent = Path(tempfile.mkdtemp(prefix=".source-", dir=root.parent))
        temporary = temporary_parent / "checkout"
        try:
            self._checkout(temporary, requirement.options)
            record = {"definition": source_definition(requirement.options), "files": _files(temporary, requirement.options)}
            write_json(temporary / MARKER, record)
            os.replace(temporary, root)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            detail = getattr(error, "output", None) or getattr(error, "stderr", None) or str(error)
            if isinstance(detail, bytes):
                detail = detail.decode(errors="replace")
            return Probe(False, f"source preparation failed: {str(detail)[-3000:]}")
        finally:
            shutil.rmtree(temporary_parent, ignore_errors=True)
        return self.probe(requirement)


def materialize_source(source: Path, destination: Path, *, exclude=()):
    """Create a writable run view using only validated source-manifest files."""
    record = json.loads((source / MARKER).read_text())
    marker = destination / MARKER
    identity = stable_hash(record)
    if marker.is_file():
        existing = json.loads(marker.read_text())
        if existing.get("source_fingerprint") != identity:
            raise ValueError("run source view belongs to a different pinned source")
        return destination
    if destination.exists():
        raise ValueError(f"unverified run source view already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    final_destination = destination
    destination = Path(tempfile.mkdtemp(prefix=".run-source-", dir=destination.parent))
    marker = destination / MARKER
    for name, value in record["files"].items():
        if any(name == p or name.startswith(p.rstrip("/") + "/") for p in exclude):
            continue
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("source manifest path escapes its root")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            raise ValueError(f"source view would overwrite {target}")
        if "symlink" in value:
            link = Path(value["symlink"])
            if link.is_absolute() or not (target.parent / link).resolve().is_relative_to(destination.resolve()):
                raise ValueError(f"source symlink escapes its run view: {name}")
            target.symlink_to(value["symlink"])
        else:
            shutil.copy2(source / relative, target)
    write_json(marker, {"source_fingerprint": identity, "source": str(source)})
    os.replace(destination, final_destination)
    return final_destination


def link_asset(path: Path, target: Path):
    """Link the declared asset ``target`` (data the source excludes) into a run view at ``path``."""
    target = target.resolve()
    if not target.exists():
        raise FileNotFoundError(f"declared asset is missing: {target}")
    if path.is_symlink() and path.resolve() == target:
        return
    if path.exists() or path.is_symlink():
        raise ValueError(f"run layout asset already exists with a different binding: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target, target_is_directory=target.is_dir())


def isolated_layout(source, run_dir, name, *, exclude=()):
    """The writable view of ``source`` that a run's harness executes in: ``run_dir/backend/name``."""
    return materialize_source(source, Path(run_dir) / "backend" / name, exclude=exclude)
