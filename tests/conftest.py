"""Shared pytest configuration for WorldAAKit tests."""
from __future__ import annotations

import os
import sys
from pathlib import Path

TESTS_ROOT = Path(__file__).resolve().parent
REPO_ROOT = TESTS_ROOT.parent
SRC_ROOT = REPO_ROOT / "src"
FIXTURES_ROOT = TESTS_ROOT / "fixtures"

_EXTRA_PATHS = (str(SRC_ROOT), str(TESTS_ROOT), str(FIXTURES_ROOT))
for path in _EXTRA_PATHS:
    if path not in sys.path:
        sys.path.insert(0, path)

_existing = [item for item in os.environ.get("PYTHONPATH", "").split(os.pathsep) if item]
_missing = [path for path in _EXTRA_PATHS if path not in _existing]
if _missing:
    os.environ["PYTHONPATH"] = os.pathsep.join((*_missing, *_existing))
