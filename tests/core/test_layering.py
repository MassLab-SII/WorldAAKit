"""Layering: models and benchmarks never reference each other; both meet only in core.

- ``models/`` never imports ``worldaakit.benchmarks`` or names a module or file under it, and
  ``benchmarks/`` never does so for ``worldaakit.models``. Their only shared vocabulary is
  ``worldaakit.protocols`` and the port semantics of ``worldaakit.contracts``.
- Plugins are independent: an entry (a top-level module) never imports another entry; a backend
  (``_backends/<name>/``) imports no entry and no other backend; ``_shared/`` imports neither. So
  deleting an entry, with the backend only it uses, leaves every other entry working.
- Neither imports or names ``worldaakit._engine``, nor touches the ``sys._worldaakit_*`` hooks
  (``harness.audit.checkpoint`` is the public API).
- Neither spells its own absolute module path in a string (pass callables, use relative
  imports or ``__package__``), so code moves never change behaviour or identity.
- ``Path(__file__)`` stays inside the file's own backend (or ``_shared/``); an entry reaches its
  files through constants its backend exports.
- Core never imports models or benchmarks (only the registry and scaffold name the two roots).
- ``protocols/`` imports only the standard library, ``jsonschema`` and ``worldaakit.contracts``.
- ``harness/`` names no model, benchmark or robot outside docstrings and comments.
- Every entry defines an adapter; everything else lives under ``_shared/`` or ``_backends/``.
"""
from __future__ import annotations

import ast
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "worldaakit"
SIDES = ("models", "benchmarks")
VENDORED = ("_vendor", "_evaluator")
HARNESS_NAMES = re.compile(
    r"libero|robotwin|robodojo|robodawn|droid|openpi|openwam|cosmos|qwen|pi05|xpolicylab|isaac|sapien|"
    r"internvla|lawam|starvla|dreamzero|roboprobe", re.I)


def _module(path: Path) -> str:
    relative = path.relative_to(PACKAGE).with_suffix("")
    parts = relative.parts[:-1] if relative.name == "__init__" else relative.parts
    return ".".join(("worldaakit", *parts))


def _imports(tree: ast.AST, path: Path, module: str):
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node, alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)] if node.level > 1 else base
                target = ".".join([*base, *([node.module] if node.module else [])])
            else:
                target = node.module or ""
            yield node, target
            for alias in node.names:  # `from worldaakit import models`
                yield node, f"{target}.{alias.name}"


def _docstrings(tree: ast.AST) -> set[int]:
    nodes = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
                nodes.add(id(body[0].value))
    return nodes


def _strings(tree: ast.AST):
    docstrings = _docstrings(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            yield node, node.value


def _file_ancestor(node: ast.AST) -> int | None:
    """How many directories above ``__file__``'s own directory a ``Path(__file__)`` expression
    climbs: ``.parent`` chains and ``.parents[n]``, through ``.resolve()``/``.absolute()``."""
    depth = -1  # Path(__file__) itself is the file; its first .parent is depth 0
    while True:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr in ("resolve", "absolute"):
            node = node.func.value
        elif isinstance(node, ast.Attribute) and node.attr == "parent":
            depth, node = depth + 1, node.value
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) \
                and node.value.attr == "parents" and isinstance(node.slice, ast.Constant):
            depth, node = depth + 1 + node.slice.value, node.value.value
        else:
            break
    found = isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Path" and node.args \
        and isinstance(node.args[0], ast.Name) and node.args[0].id == "__file__"
    return depth if found and depth >= 0 else None


def _plugin_root(path: Path, side: str) -> Path | None:
    """The directory a file's plugin owns: its backend, ``_shared/``, or none for an entry."""
    parts = path.relative_to(PACKAGE / side).parts
    if parts[0] == "_backends" and len(parts) > 2:
        return PACKAGE / side / "_backends" / parts[1]
    return PACKAGE / side / parts[0] if len(parts) > 1 else None


def _owner(module: str, side: str) -> tuple[str, str] | None:
    """``("entry"|"backend"|"shared", name)`` of a module under ``worldaakit.<side>``."""
    parts = module.split(".")
    if parts[:2] != ["worldaakit", side] or len(parts) < 3:
        return None
    if parts[2] == "_backends":
        return ("backend", parts[3]) if len(parts) > 3 else None
    return ("shared", "") if parts[2] == "_shared" else ("entry", parts[2])


def _parents_escape(tree: ast.AST, path: Path, side: str) -> list[int]:
    """Line numbers of ``Path(__file__)`` ancestors that leave the file's plugin directory."""
    family = _plugin_root(path, side)
    lines, inner = [], set()
    for node in ast.walk(tree):
        depth = _file_ancestor(node)
        if depth is None or id(node) in inner:
            continue
        for child in ast.walk(node):  # report the outermost expression of a chain once
            if child is not node:
                inner.add(id(child))
        target = path.parents[depth]
        if family is None or not target.is_relative_to(family):
            lines.append(node.lineno)
    return lines


def violations() -> list[tuple[str, int, str]]:
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(PACKAGE)
        top = rel.parts[0] if len(rel.parts) > 1 else None
        vendored = any(part in VENDORED for part in rel.parts)
        module = _module(path)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        where = rel.as_posix()

        def add(node, message):
            found.append((where, getattr(node, "lineno", 0), message))

        for node, target in _imports(tree, path, module):
            if top in SIDES:
                other = "benchmarks" if top == "models" else "models"
                if target == f"worldaakit.{other}" or target.startswith(f"worldaakit.{other}."):
                    add(node, f"{top} imports {target}")
                mine, theirs = _owner(module, top), _owner(target, top)
                # An entry uses the backend of its family: libero_openpi.py uses _backends/libero.
                own_backend = mine and theirs and mine[0] == "entry" and theirs[0] == "backend" \
                    and mine[1].startswith(theirs[1])
                if not vendored and mine and theirs and mine != theirs and theirs[0] != "shared" and not own_backend:
                    add(node, f"{mine[0]} {mine[1] or '_shared'} imports {theirs[0]} {theirs[1]}")
                if target.startswith("worldaakit._engine"):
                    add(node, f"{top} imports {target}")
            elif top == "protocols" and node.col_offset == 0:  # importable without optional packages
                root = target.split(".")[0]
                if root not in sys.stdlib_module_names and root != "jsonschema" and not (
                        target.startswith("worldaakit.contracts") or target.startswith("worldaakit.protocols")):
                    add(node, f"protocols imports {target}")
            elif rel.as_posix() not in ("registry.py", "scaffold.py") and target.startswith(
                    ("worldaakit.models", "worldaakit.benchmarks")):
                add(node, f"core imports {target}")
        if top in SIDES:
            other = "benchmarks" if top == "models" else "models"
            for node, value in _strings(tree):
                if f"worldaakit.{other}" in value or f"worldaakit/{other}" in value or value.startswith(f"{other}/"):
                    add(node, f"{top} names {other}: {value[:60]!r}")
                if "worldaakit.integrations" in value or "integrations/" in value:
                    add(node, f"{top} names the removed integrations package: {value[:60]!r}")
                if "worldaakit._engine" in value or value.startswith("_worldaakit_"):
                    add(node, f"{top} names engine internals: {value[:60]!r}")
                if not vendored and f"worldaakit.{top}." in value:
                    add(node, f"{top} spells its own module path; pass a callable: {value[:60]!r}")
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr.startswith("_worldaakit_"):
                    add(node, f"{top} uses sys.{node.attr}; use harness.audit.checkpoint")
                if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "package_file":
                    add(node, f"{top} uses package_file; locate own files with Path(__file__)")
            for line in _parents_escape(tree, path, top):
                found.append((where, line, "Path(__file__) leaves the file's own backend"))
        if top == "harness":
            for node, value in _strings(tree):
                if HARNESS_NAMES.search(value):
                    add(node, f"harness names a specific harness or model: {value[:60]!r}")
            for node in ast.walk(tree):
                name = getattr(node, "id", None) or getattr(node, "attr", None) or getattr(node, "name", None)
                if isinstance(name, str) and HARNESS_NAMES.search(name):
                    add(node, f"harness names a specific harness or model: {name}")
    return sorted(set(found))


def public_modules_without_adapters() -> list[str]:
    from worldaakit.adapter import BenchmarkAdapter, ModelAdapter

    import importlib
    import inspect

    missing = []
    for side in SIDES:
        for path in sorted((PACKAGE / side).rglob("*.py")):
            rel = path.relative_to(PACKAGE / side)
            if any(part.startswith("_") for part in rel.with_suffix("").parts if part != "__init__") \
                    or "__pycache__" in rel.parts:
                continue
            module = importlib.import_module(_module(path))
            classes = [value for _, value in inspect.getmembers(module, inspect.isclass)
                       if value.__module__ == module.__name__ and issubclass(value, (ModelAdapter, BenchmarkAdapter))]
            if not classes and path.name != "__init__.py":
                missing.append(f"{side}/{rel.as_posix()}")
    return missing


class LayeringTest(unittest.TestCase):
    def test_models_and_benchmarks_meet_only_in_core(self):
        self.assertEqual(violations(), [])

    def test_generated_judged_benchmarks_respect_layering(self):
        from worldaakit.scaffold import render, scaffold

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "worldaakit"
            with patch("worldaakit.scaffold.__file__", str(root / "scaffold.py")):
                entry = scaffold("benchmark", "my-bench", protocol="TEXT_TO_VIDEO", judge=True)
                scaffold("benchmark", "other-bench", protocol="worldaakit.protocols:CHAT",
                         judge=True, output=entry.parent)
            self.assertEqual(entry.read_text(), render("benchmark", "my-bench", protocol="TEXT_TO_VIDEO", judge=True))
            with patch.object(sys.modules[__name__], "PACKAGE", root):
                self.assertEqual(violations(), [])

    def test_public_modules_define_adapters_and_helpers_are_private(self):
        self.assertEqual(public_modules_without_adapters(), [])

    def test_the_removed_layouts_stay_removed(self):
        for name in ("integrations", "robotics", "resources/robotics", "resources/sources.json",
                     "resources/patches", "protocols/harnesses.py",
                     # the per-task policy-service launcher, its control mailbox and lease forwarding
                     "harness/services.py", "harness/control.py"):
            self.assertFalse((PACKAGE / name).exists(), name)

    def test_entries_are_top_level_modules_and_backends_are_named_after_an_entry_family(self):
        for side in SIDES:
            root = PACKAGE / side
            packages = sorted(path.name for path in root.iterdir()
                              if path.is_dir() and path.name not in ("_backends", "_shared", "__pycache__"))
            self.assertEqual(packages, [], f"{side}: entries are modules, private code lives in _backends")
            entries = {path.stem for path in root.glob("*.py") if not path.name.startswith("_")}
            for backend in (root / "_backends").iterdir():
                if backend.is_dir() and backend.name != "__pycache__":
                    self.assertTrue(any(entry.startswith(backend.name) for entry in entries),
                                    f"{side}/_backends/{backend.name} has no entry")


if __name__ == "__main__":
    unittest.main()
