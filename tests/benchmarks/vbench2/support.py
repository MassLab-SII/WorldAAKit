from __future__ import annotations

import unittest

from worldaakit.benchmarks.vbench2 import (
    ALL_DIMENSIONS,
    VBench2,
)
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.io import write_json


class VBenchCase(unittest.TestCase):
    def fixture(self, root):
        rows = [
            {"prompt_en": "shared text", "dimension": [d]}
            for d in ALL_DIMENSIONS
            if d != "Diversity"
        ]
        rows += [
            {"prompt_en": f"diversity {i}", "dimension": ["Diversity"]}
            for i in range(2)
        ]
        write_json(root / "vbench2/VBench2_full_info.json", rows)
        bench = VBench2(
            {
                "data": str(root),
                "prompt_variant": "raw",
                "samples_per_prompt": 1,
                "diversity_samples_per_prompt": 20,
                "seed": 42,
                "gpu": "0,1,2,3,4,5,6,7",
            }
        )
        return bench, list(bench.cases(None))

    def predictions(self, root, cases):
        result = []
        for case in cases:
            source = root / f"{case.id}.mp4"
            source.write_bytes(b"fixture")
            result.append(
                ArtifactBundle(
                    case_id=case.id,
                    outputs={"video": Artifact.file("core.video", source)},
                )
            )
        return result
