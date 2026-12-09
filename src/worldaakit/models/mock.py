"""A test model: echoes the prompt, optionally prefixed."""
from __future__ import annotations

from worldaakit.protocols import DEMO_ECHO
from worldaakit.adapter import ModelAdapter
from worldaakit.contracts import Request
from worldaakit.options import Option


class MockModel(ModelAdapter):
    id = "mock"
    name = "Mock echo model"
    protocol = DEMO_ECHO
    options = {'prefix': Option()}
    tags = ("test",)

    def predict(self, request: Request):
        prompt = request.inputs["prompt"]
        prefix = str(self.options.get("prefix", ""))
        return {"answer": prefix + str(prompt.data)}


__all__ = ["MockModel"]
