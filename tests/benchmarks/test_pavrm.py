from __future__ import annotations
import unittest

from worldaakit.benchmarks._backends.wbench.visual_judge import PAVRM


class PAVRMAllocationTest(unittest.TestCase):
    def test_pavrm_replica_groups_are_runtime_configuration(self):
        from worldaakit.runtime import compile_runtime
        model = PAVRM({"gpus": "2,3,4,5", "gpus_per_worker": 2, "checkpoint": "/fixture"})
        spec = compile_runtime(model).execution["predict"]
        self.assertTrue(spec.shard)
        self.assertEqual(spec.gpus_per_replica, 2)
        self.assertEqual(spec.gpus, "2,3,4,5")
