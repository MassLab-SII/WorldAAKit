"""Refactor guard: specs, model x benchmark pairings and a mock run stay as recorded."""
from __future__ import annotations

import unittest

from golden.snapshot import check


class GoldenTest(unittest.TestCase):
    maxDiff = None

    def test_adapter_specs_are_unchanged(self):
        expected, current = check("catalog")
        self.assertEqual(current, expected)

    def test_model_benchmark_pairings_are_unchanged(self):
        expected, current = check("compat")
        self.assertEqual(current, expected)

    def test_mock_suite_result_is_unchanged(self):
        expected, current = check("mock_suite")
        self.assertEqual(current, expected)


if __name__ == "__main__":
    unittest.main()
