"""WBench local Qwen3-VL alternative to its hosted VLM judge."""
from worldaakit.adapter import ModelAdapter
from worldaakit.options import Option
from worldaakit.protocols import CHAT
from worldaakit.runtime import OFFLINE, Runtime


_NATIVE_SOURCE = {
    "id": "qwen3-vl-native-source",
    "url": "https://github.com/alibaba-damo-academy/WorldOlympiad.git",
    "revision": "bb2e240918d15d822250a33b3504672be545d10d",
}


class Qwen3VLNative(ModelAdapter):
    id = "qwen3-vl-8b-native"
    endpoints = {
        "default": CHAT.flags(*CHAT.available_flags).endpoint(
            inputs={"messages": CHAT.inputs["messages"]},
            parameters={"type": "object", "additionalProperties": False},
        )
    }
    name = "Qwen3-VL-8B-Instruct (native WorldOlympiad backend)"
    version = _NATIVE_SOURCE["revision"] + "+worldaakit1"
    options = {"checkpoint": Option(path=True, default="$WORLDAAKIT_MODELS/Qwen/Qwen3-VL-8B-Instruct")}
    runtime = Runtime(
        environment="worldaakit-worldolympiad", sources=(_NATIVE_SOURCE,), shard=True,
        python_paths=("{source:qwen3-vl-native-source}",),
        imports=("torch", "transformers", "cv2", "numpy", "requests"),
        checks=("from transformers import Qwen3VLForConditionalGeneration",),
        assets=("{checkpoint}",), variables=OFFLINE,
    )

    def start(self, context):
        super().start(context)
        from model import qwenvl
        self.native = qwenvl

    def predict(self, request):
        response = self.native.chat_qwenvl_call(
            messages=request.inputs["messages"].data, model_name=str(self.path("checkpoint")), max_retries=1)
        outputs = {"message": response["choices"][0]["message"], "usage": response.get("usage", {})}
        return {name: outputs[name] for name in request.outputs}

    def close(self):
        if getattr(self, "native", None) is not None:
            self.native.clear_qwenvl_model_cache()
            self.native = None
        super().close()
