"""Shared pytest fixtures. Discovery and registration tests use their own registries."""
import os

import pytest

from registry_fixture import builtin_registry
from repo_paths import EXAMPLES, FIXTURES, ROOT, SRC, TESTS


# pytest's pythonpath setting covers this process. Workers also need the checkout and fixtures.
_existing = os.environ.get("PYTHONPATH", "").split(os.pathsep)
os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(
    [str(SRC), str(TESTS), str(FIXTURES), *filter(None, _existing)]
))


@pytest.fixture(scope="session")
def registry():
    """Read-only by convention. Never register test adapters on this instance."""
    return builtin_registry()


@pytest.fixture
def isolated_registry():
    from worldaakit.registry import Registry

    return Registry()


@pytest.fixture(scope="session")
def repo_root():
    return ROOT


@pytest.fixture(scope="session")
def examples_root():
    return EXAMPLES


@pytest.fixture
def data_root(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    return root


@pytest.fixture
def models_root(tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    return root
