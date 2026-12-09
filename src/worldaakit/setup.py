from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .contracts import Plan
from .io import digest_file, read_json, stable_hash, write_json
from .paths import process_environment


@dataclass(frozen=True)
class Requirement:
    id: str
    kind: str = "core"
    options: Mapping[str, Any] = field(default_factory=dict)
    blocked_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.id.strip() or self.kind not in {
            "core",
            "conda",
            "venv",
            "git",
        }:
            raise ValueError(f"invalid requirement: {self.id}/{self.kind}")

    @property
    def fingerprint(self) -> str:
        options = dict(self.options)
        if self.kind == "git":
            from .sources import source_definition
            return stable_hash({"kind": self.kind, "options": source_definition(options)})
        for key in ("file", "environment_file", "lockfile"):
            path = Path(str(options.get(key, ""))).expanduser()
            if path.is_file():
                options[f"{key}_sha256"] = digest_file(path)
        return stable_hash({"kind": self.kind, "options": options})

    @classmethod
    def from_value(
        cls, id: str, value: "Requirement | Mapping[str, Any]"
    ) -> "Requirement":
        if isinstance(value, cls):
            if value.id != id:
                raise ValueError(f"requirement key {id!r} does not match {value.id!r}")
            return value
        data = dict(value)
        kind = str(data.pop("kind", "core"))
        blocked_reason = data.pop("blocked_reason", None)
        options = {**dict(data.pop("options", {})), **data}
        return cls(id=id, kind=kind, options=options, blocked_reason=blocked_reason)


@dataclass(frozen=True)
class Probe:
    ready: bool
    message: str
    fingerprint: str | None = None
    evidence: Mapping[str, Any] = field(default_factory=dict)


class Provider:
    def probe(self, requirement: Requirement) -> Probe:
        raise NotImplementedError

    def prepare(self, requirement: Requirement) -> Probe:
        return self.probe(requirement)


def _python_check_failures(requirement: Requirement, command: list[str]) -> list[dict]:
    failures = []
    for code in requirement.options.get("python_checks", ()):
        try:
            check = subprocess.run(
                [*command, "-c", str(code)],
                capture_output=True, text=True, check=False, timeout=120,
                env={**process_environment(), **dict(requirement.options.get("environment", {}))},
            )
            if check.returncode:
                failures.append({"check": code, "error": (check.stderr + check.stdout)[-8000:]})
        except subprocess.TimeoutExpired:
            failures.append({"check": code, "error": "check timed out after 120s"})
    return failures


class CoreProvider(Provider):
    def probe(self, requirement: Requirement) -> Probe:
        options = requirement.options
        interpreter = options.get("python")
        external = None
        if interpreter:
            executable = Path(os.path.expandvars(str(interpreter))).expanduser()
            if not executable.is_file():
                return Probe(False, f"runtime Python is missing: {executable}")
            query = '''import importlib.util,importlib.metadata,json,sys
names=json.loads(sys.argv[1]); missing=[]; versions={}; origins={}
for name in names:
    try:
        spec=importlib.util.find_spec(name); found=spec is not None
        origins[name]=spec.origin if spec else None
    except (ImportError,ValueError): found=False
    if not found: missing.append(name)
    try: versions[name]=importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError: versions[name]=None
print(json.dumps({"missing":missing,"versions":versions,"origins":origins,"python":sys.version,"prefix":sys.prefix}))
'''
            try:
                process = subprocess.run([str(executable), "-B", "-c", query, json.dumps(list(dict.fromkeys([*options.get("imports", ()), *options.get("import_roots", {})])))],
                                         capture_output=True, text=True, timeout=60,
                                         env={**process_environment(), **dict(options.get("environment", {}))})
                if process.returncode:
                    return Probe(False, f"cannot inspect runtime {executable}: {process.stderr[-1500:]}")
                external = json.loads(process.stdout)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                return Probe(False, f"cannot inspect runtime {executable}: {error}")
        wrong_origins = {}
        for name, expected in options.get("import_roots", {}).items():
            if external is not None:
                origin = external.get("origins", {}).get(name)
            else:
                try:
                    spec = importlib.util.find_spec(str(name))
                    origin = spec.origin if spec else None
                except (ImportError, ValueError):
                    origin = None
            root = Path(os.path.expandvars(str(expected))).expanduser().resolve()
            if not origin or not Path(origin).resolve().is_relative_to(root):
                wrong_origins[name] = {"expected_root": str(root), "actual_origin": origin}
        missing = {
            "import_roots": wrong_origins,
            "paths": [
                str(value)
                for value in options.get("paths", ())
                if not Path(os.path.expandvars(str(value))).expanduser().exists()
            ],
            "imports": external["missing"] if external is not None else [
                str(value)
                for value in options.get("imports", ())
                if importlib.util.find_spec(str(value)) is None
            ],
            "binaries": [
                str(value)
                for value in options.get("binaries", ())
                if shutil.which(str(value)) is None
            ],
            "secrets": [
                str(value)
                for value in options.get("secrets", ())
                if not os.environ.get(str(value))
            ],
        }
        check_failures = _python_check_failures(
            requirement, [str(executable) if interpreter else sys.executable]
        )
        if check_failures:
            missing["python_checks"] = [item["error"] for item in check_failures]
        ready = not any(missing.values())
        observed = {
            "requirement": requirement.fingerprint,
            "python": external["python"] if external is not None else sys.version,
            "platform": platform.platform(),
            "runtime_prefix": external["prefix"] if external is not None else sys.prefix,
            "import_origins": external.get("origins", {}) if external is not None else {},
            "imports": external["versions"] if external is not None else {
                str(name): self._version(str(name))
                for name in options.get("imports", ())
            },
            "paths": {
                str(value): self._path_identity(
                    Path(os.path.expandvars(str(value))).expanduser()
                )
                for value in options.get("paths", ())
            },
        }
        return Probe(
            ready,
            "ready"
            if ready
            else "missing core requirements: "
            + "; ".join(
                f"{kind}=[{', '.join(values)}]"
                for kind, values in missing.items()
                if values
            ),
            stable_hash(observed) if ready else None,
            {"missing": missing, "observed": observed},
        )

    def prepare(self, requirement: Requirement) -> Probe:
        probe = self.probe(requirement)
        command = requirement.options.get("prepare_command")
        if probe.ready or not command:
            return probe
        if not isinstance(command, (list, tuple)) or not command or not all(isinstance(x, str) for x in command):
            return Probe(False, "prepare_command must be a nonempty argv list")
        try:
            process = subprocess.run(command, cwd=requirement.options.get("prepare_cwd"),
                                     env={**process_environment(), **dict(requirement.options.get("prepare_environment", {}))},
                                     capture_output=True, text=True,
                                     timeout=float(requirement.options.get("prepare_timeout_seconds", 7200)))
        except (OSError, subprocess.SubprocessError) as error:
            return Probe(False, f"preparation command failed: {error}")
        if process.returncode:
            return Probe(False, f"preparation exited {process.returncode}: {process.stderr[-2500:]}",
                         evidence={"command": command, "returncode": process.returncode, "stdout_tail": process.stdout[-2500:]})
        return self.probe(requirement)

    @staticmethod
    def _version(name: str) -> str | None:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    @staticmethod
    def _path_identity(path: Path) -> Mapping[str, Any] | None:
        if not path.exists():
            return None
        stat = path.stat()
        return {
            "kind": "directory" if path.is_dir() else "file",
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }


class CondaProvider(Provider):
    @staticmethod
    def _definition(requirement: Requirement) -> tuple[str, Path | None]:
        name = str(requirement.options.get("prefix") or requirement.options.get("env_name", ""))
        value = requirement.options.get("file") or requirement.options.get(
            "environment_file"
        )
        file = Path(str(value)).expanduser() if value else None
        return name, file

    @staticmethod
    def _exists(name: str) -> bool:
        conda = shutil.which("conda")
        if not conda:
            return False
        process = subprocess.run(
            [conda, "env", "list", "--json"],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if process.returncode:
            return False
        return any(
            Path(path).name == name
            for path in json.loads(process.stdout).get("envs", ())
        )

    def probe(self, requirement: Requirement) -> Probe:
        name, file = self._definition(requirement)
        prefix = requirement.options.get("prefix")
        if not name:
            return Probe(False, "conda requirement needs env_name or prefix")
        exists = (Path(name).expanduser() / "conda-meta").is_dir() if prefix else self._exists(name)
        if not exists:
            message = f"conda environment {name} is missing"
            if file is None:
                message += "; create it before setup or provide environment_file"
            elif not file.is_file():
                message += f"; environment file not found: {file}"
            return Probe(False, message)
        conda = shutil.which("conda")
        if not conda:
            return Probe(False, "conda executable not found on PATH")
        process = subprocess.run(
            [conda, "list", "--prefix" if prefix else "-n", name, "--json"],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        if process.returncode:
            return Probe(False, f"cannot inspect conda environment {name}")
        observed = stable_hash(
            {
                "requirement": requirement.fingerprint,
                "packages": json.loads(process.stdout),
            }
        )
        failures = _python_check_failures(
            requirement,
            [str(conda), "run", "--no-capture-output", "--prefix" if prefix else "-n", name, "python"],
        )
        if failures:
            return Probe(False, f"conda environment {name} runtime checks failed: " +
                         "; ".join(item["error"] for item in failures), observed,
                         {"environment": name, "failures": failures})
        return Probe(True, f"conda environment {name} is ready", observed)

    def prepare(self, requirement: Requirement) -> Probe:
        probe = self.probe(requirement)
        if probe.ready:
            return probe
        conda = shutil.which("conda")
        name, file = self._definition(requirement)
        prefix = requirement.options.get("prefix")
        exists = (Path(name).expanduser() / "conda-meta").is_dir() if (name and prefix) else (bool(name) and self._exists(name))
        if exists:
            return probe
        if not conda or not name or file is None or not file.is_file():
            return probe
        process = subprocess.run(
            [conda, "env", "create", "--prefix" if prefix else "-n", name, "-f", str(file)],
            capture_output=True,
            text=True,
            check=False,
            timeout=1800,
            env={**process_environment(), **dict(requirement.options.get("prepare_environment", {}))},
        )
        return (
            self.probe(requirement)
            if not process.returncode
            else Probe(False, process.stderr.strip())
        )


class VenvProvider(Provider):
    """Validate an already-created Python virtual environment.

    MassWorld commonly runs on shared machines where model environments are
    provisioned as venvs rather than Conda environments.  The environment is
    still explicit and fingerprinted; setup never silently installs packages.
    """

    @staticmethod
    def _python(requirement: Requirement) -> Path:
        value = requirement.options.get("python")
        if value:
            return Path(os.path.expandvars(str(value))).expanduser()
        root = Path(os.path.expandvars(str(requirement.options.get("path", "")))).expanduser()
        return root / "bin" / "python"

    def probe(self, requirement: Requirement) -> Probe:
        python = self._python(requirement)
        if not python.is_file() or not os.access(python, os.X_OK):
            return Probe(False, f"venv Python executable is missing: {python}")
        process = subprocess.run(
            [str(python), "-c", "import sys; print(sys.version)"],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if process.returncode:
            return Probe(False, f"cannot execute venv Python: {python}")
        observed = stable_hash(
            {
                "requirement": requirement.fingerprint,
                "python": str(python.resolve()),
                "version": process.stdout.strip(),
            }
        )
        failures = _python_check_failures(requirement, [str(python)])
        if failures:
            return Probe(False, f"venv {python} runtime checks failed: " +
                         "; ".join(item["error"] for item in failures), observed,
                         {"python": str(python.resolve()), "failures": failures})
        return Probe(True, f"venv is ready: {python}", observed, {
            "python": str(python.resolve()),
            "version": process.stdout.strip(),
        })


@dataclass(frozen=True)
class SetupAction:
    fingerprint: str
    requirement_ids: tuple[str, ...]
    status: str
    message: str
    observed_fingerprint: str | None = None
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SetupReport:
    plan_id: str
    actions: tuple[SetupAction, ...]

    @property
    def ready(self) -> bool:
        return all(action.status == "ready" for action in self.actions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "ready": self.ready,
            "actions": [item.to_dict() for item in self.actions],
        }


class SetupManager:
    def __init__(
        self,
        requirements: Mapping[str, Requirement | Mapping[str, Any]],
        *,
        providers: Mapping[str, Provider] | None = None,
    ):
        self.requirements = {
            id: Requirement.from_value(id, value) for id, value in requirements.items()
        }
        from .sources import GitProvider
        self.providers = dict(
            providers
            or {
                "core": CoreProvider(),
                "conda": CondaProvider(),
                "venv": VenvProvider(),
                "git": GitProvider(),
            }
        )

    def inspect(self, plan: Plan, *, prepare: bool = False) -> SetupReport:
        grouped: dict[str, tuple[Requirement, set[str]]] = {}
        actions: list[SetupAction] = []
        required = list(plan.requirements)
        required.extend(
            runtime.requirement
            for runtime in plan.runtimes.values()
            if runtime.requirement
        )
        ordered = []
        visited, active = set(), set()
        def visit(item_id):
            item_id = str(item_id)
            if item_id in visited:
                return
            if item_id in active:
                raise ValueError(f"cyclic setup requirements at {item_id}")
            active.add(item_id)
            item = self.requirements.get(item_id)
            if item is not None:
                for dependency in item.options.get("depends_on", ()):
                    visit(dependency)
            active.remove(item_id)
            visited.add(item_id)
            ordered.append(item_id)
        for item_id in required:
            visit(item_id)
        for id in ordered:
            requirement = self.requirements.get(str(id))
            if requirement is None:
                actions.append(
                    SetupAction(
                        stable_hash(["missing", id]),
                        (str(id),),
                        "blocked",
                        f"requirement is not defined: {id}",
                    )
                )
                continue
            group = grouped.setdefault(requirement.fingerprint, (requirement, set()))
            group[1].add(requirement.id)
        statuses = {item_id: "blocked" for action in actions for item_id in action.requirement_ids}
        for fingerprint, (requirement, ids) in grouped.items():
            unready = [x for x in requirement.options.get("depends_on", ()) if statuses.get(str(x)) != "ready"]
            if requirement.blocked_reason:
                probe = Probe(False, requirement.blocked_reason)
                status = "blocked"
            elif unready:
                probe = Probe(False, "waiting for requirements: " + ", ".join(unready))
                status = "blocked" if any(statuses.get(str(x)) == "blocked" for x in unready) else "needs_setup"
            elif requirement.kind not in self.providers:
                probe = Probe(False, f"no provider for {requirement.kind}")
                status = "blocked"
            else:
                provider = self.providers[requirement.kind]
                probe = provider.probe(requirement)
                if prepare and not probe.ready:
                    probe = provider.prepare(requirement)
                status = "ready" if probe.ready else "needs_setup"
            for item_id in ids:
                statuses[item_id] = status
            actions.append(
                SetupAction(
                    fingerprint,
                    tuple(sorted(ids)),
                    status,
                    probe.message,
                    probe.fingerprint,
                    probe.evidence,
                )
            )
        return SetupReport(plan.id, tuple(actions))

    @staticmethod
    def write_lock(report: SetupReport, path: str | Path) -> Path:
        target = Path(path)
        write_json(
            target,
            {**report.to_dict(), "created_at": datetime.now(timezone.utc).isoformat()},
        )
        return target

    def validate_lock(self, plan: Plan, path: str | Path) -> SetupReport:
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(
                f"setup lock not found: {target}; run 'worldaakit setup' first"
            )
        locked = read_json(target)
        current = self.inspect(plan)
        expected = {
            item["fingerprint"]: item.get("observed_fingerprint")
            for item in locked.get("actions", ())
            if item.get("status") == "ready"
        }
        observed = {
            item.fingerprint: item.observed_fingerprint
            for item in current.actions
            if item.status == "ready"
        }
        if locked.get("plan_id") != plan.id or not locked.get("ready"):
            raise RuntimeError(f"setup lock is not ready for plan {plan.id}")
        if not current.ready or observed != expected:
            raise RuntimeError("environment or asset state changed since setup")
        return current


__all__ = [
    "Probe",
    "Provider",
    "Requirement",
    "SetupAction",
    "SetupManager",
    "SetupReport",
]
