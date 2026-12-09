from __future__ import annotations

from worldaakit.protocols import DEMO_ECHO
from worldaakit.adapter import BenchmarkAdapter
from worldaakit.contracts import ArtifactBundle, Case
from worldaakit.io import read_json
from worldaakit.options import Option


class MockBenchmark(BenchmarkAdapter):
    id = "mock"
    name = "Mock exact match"
    protocol = DEMO_ECHO
    options = {"dataset": Option(path=True)}
    targets = {"answer": "core.text"}
    tags = ("test",)

    def case_files(self):
        dataset = self.path("dataset", required=False)
        return {"dataset": dataset} if dataset else {}

    def cases(self, context):
        del context
        dataset = self.path("dataset", required=False)
        rows = (
            read_json(dataset)
            if dataset
            else [
                {"id": "hello", "prompt": "hello", "answer": "hello"},
                {"id": "world", "prompt": "world", "answer": "world"},
            ]
        )
        limit = self.options.get("limit")
        if limit is not None:
            rows = rows[: int(limit)]
        for row in rows:
            yield self.case(
                str(row["id"]),
                inputs={"prompt": row["prompt"]},
                targets={"answer": row["answer"]},
            )

    def evaluate(
        self,
        cases: tuple[Case, ...],
        predictions: tuple[ArtifactBundle, ...],
        context,
    ):
        del context
        targets = {case.id: case.targets["answer"].data for case in cases}
        correct = sum(
            prediction.outputs["answer"].data == targets[prediction.case_id]
            for prediction in predictions
        )
        return {"exact_match": correct / len(cases) if cases else 0.0}


__all__ = ["MockBenchmark"]
