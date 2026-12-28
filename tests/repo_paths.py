"""Stable paths for test collection, subprocesses and unittest-based tests."""
from pathlib import Path

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
SRC = ROOT / "src"
PACKAGE = SRC / "worldaakit"
EXAMPLES = ROOT / "examples"
FIXTURES = TESTS / "fixtures"
