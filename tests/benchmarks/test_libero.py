"""Scoring shared by the supported LIBERO protocols."""
import unittest

from worldaakit.benchmarks._backends.libero.base import aggregate_libero


class LiberoScoringTests(unittest.TestCase):
    def test_suite_mean_is_not_episode_weighted(self):
        rows = []
        for i, suite in enumerate(("libero_spatial", "libero_object", "libero_goal", "libero_10")):
            for episode in range(2 if i == 0 else 1):
                rows.append({"task": f"{suite}/0", "suite": suite, "episode_id": f"{suite}/{episode}", "success": i == 0})
        metrics, _, _ = aggregate_libero(rows)
        self.assertEqual(metrics["avg_success_rate"], 0.25)
        self.assertEqual(metrics["episode_success_rate"], 0.4)
