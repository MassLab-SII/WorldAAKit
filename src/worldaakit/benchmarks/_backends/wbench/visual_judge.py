"""The official PAVRM video reward model, behind a generic reward endpoint."""
from __future__ import annotations

import importlib.util
import math

from worldaakit.adapter import ModelAdapter
from worldaakit.options import Option
from worldaakit.runtime import Runtime

SOURCE = {"id": "pavrm-source", "url": "https://github.com/meituan-longcat/WBench.git",
          "revision": "8c8ab6743e97b851edfdcdebf43f8918bf302127"}


class PAVRM(ModelAdapter):
    id = "pavrm-qwen3vl-a3b"
    name = "PAVRM Qwen3-VL-A3B"
    protocol = "understanding.video_reward"
    inputs = {"video": "core.video"}
    outputs = {"scores": "core.scores"}
    options = {
        "checkpoint": Option(path=True, default="$WORLDAAKIT_MODELS/meituan-longcat/WBench-weights/qwen3vl-a3b-visual-plausibility"),
        "fps": Option(float, default=2.0),
    }
    runtime = Runtime(
        environment="worldaakit-wbench-vp", sources=(SOURCE,),
        imports=("torch", "transformers", "torchvision", "av", "numpy", "accelerate"),
        checks=("from transformers import Qwen3VLMoeForConditionalGeneration",),
        assets=("{checkpoint}/config.json",), shard=True,
    )

    def start(self, context):
        super().start(context)
        # Load only the upstream model implementation, without importing the
        # benchmark package or its registration side effects.
        path = self.source_path(SOURCE["id"]) / "src/metrics/physical/visual_plausibility.py"
        spec = importlib.util.spec_from_file_location("_pavrm_native", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.evaluator = module.PhysicalPlausibilityEvaluator(model_path=str(self.path("checkpoint")))

    def predict(self, request):
        result = self.evaluator.score_video(request.inputs["video"].uri, fps=self.option("fps"))
        if result.get("error") or any(
            result.get(key) is None or not math.isfinite(float(result[key]))
            for key in ("score", "raw_score")
        ):
            raise RuntimeError(f"PAVRM scoring failed: {result.get('error') or result}")
        return {"scores": {"score": result["score"], "raw_score": result["raw_score"]}}
