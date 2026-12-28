from worldaakit.protocols import CHAT
from worldaakit.options import Option
from worldaakit.runtime import Runtime
from ._shared.manifest import SampledBenchmark
from ._backends.vlabench_static import SCORE_PROTOCOLS


class VlabenchStatic(SampledBenchmark):
    protocol = CHAT.flags("image", "multi_image", "interleaved")
    outputs = {"message": CHAT.outputs["message"]}
    massworld_entry = "VLABench"
    tags = ("T1",)
    id = "vlabench-static"
    name = "vlabench-static"
    runtime = Runtime(imports=("networkx", "matplotlib"))
    options = {
        "data": Option(path=True, default="$WORLDAAKIT_DATA/vlabench-static"),
        "scoring_protocol": Option(
            str, default=SCORE_PROTOCOLS[0], choices=SCORE_PROTOCOLS, scope="evaluate"
        ),
    }

    def case_requirements(self):
        return {"paths": [str(self.path("data") / "dataset/vlm_evaluation_v1.0")]}

    def cases(self, context):
        from ._backends.vlabench_static.adapter import static_cases

        return static_cases(self, self.path("data"))

    def evaluate(self, cases, predictions, context):
        from ._backends.vlabench_static.adapter import evaluate

        return evaluate(self, cases, predictions, context)
