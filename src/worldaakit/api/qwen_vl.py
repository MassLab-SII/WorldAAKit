"""Native Qwen-VL weights, processors and generation shared by model and judge adapters."""
from .chat import Reply, generation_finish_reason

from worldaakit.options import Option
from worldaakit.runtime import OFFLINE, Runtime


class Qwen3Weights:
    name = "Qwen3-VL-8B-Instruct"
    version = "Qwen/Qwen3-VL-8B-Instruct"
    runtime = Runtime(environment="worldaakit-core", assets=("{checkpoint}",), shard=True, variables=OFFLINE, checks=(
        "import torch, transformers, qwen_vl_utils; from transformers import Qwen3VLForConditionalGeneration",))
    options = {"checkpoint": Option(path=True, default="$WORLDAAKIT_MODELS/" + version)}

    def start(self, context):
        super().start(context)
        self._model = self._processor = None

    def _load(self):
        if self._model is None:
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

            checkpoint = str(self.path("checkpoint"))
            self._processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
            self._model = Qwen3VLForConditionalGeneration.from_pretrained(
                checkpoint, dtype="auto", device_map="auto", local_files_only=True).eval()
        return self._processor, self._model

    @staticmethod
    def _messages(messages):
        kinds = {"text": lambda part: {"type": "text", "text": part["text"]},
                 "image": lambda part: {"type": "image", "image": str(part["path"])},
                 "video": lambda part: {"type": "video", "video": str(part["path"])}}
        return [{"role": message["role"], "content": [kinds[part["type"]](part) for part in message["content"]]}
                for message in messages]

    def generate(self, messages, parameters, *, scores=False):
        import torch

        processor, model = self._load()
        inputs = self._prepare_inputs(processor, messages).to(model.device)
        temperature = float(parameters.get("temperature", 0))
        budget = int(parameters.get("max_tokens", 512))
        if parameters.get("seed") is not None:
            torch.manual_seed(int(parameters["seed"]))
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=budget,
                                    do_sample=temperature > 0, **({"temperature": temperature} if temperature > 0 else {}),
                                    output_scores=scores, return_dict_in_generate=True)
        prompt_length = inputs["input_ids"].shape[1]
        generated = output.sequences[0, prompt_length:]
        text = processor.batch_decode([generated], skip_special_tokens=True)[0]
        usage = {"prompt_tokens": int(prompt_length), "completion_tokens": int(generated.numel())}
        reply = Reply(text, usage=usage, provenance={"finish_reason": generation_finish_reason(generated, budget, model)})
        return reply, output.scores[0][0] if scores else None

    def _prepare_inputs(self, processor, messages):
        return processor.apply_chat_template(self._messages(messages), tokenize=True, add_generation_prompt=True,
                                             return_dict=True, return_tensors="pt")

    def close(self):
        self._model = self._processor = None
        super().close()


_NATIVE_SOURCE = {
    "id": "qwen3-vl-native-source",
    "url": "https://github.com/alibaba-damo-academy/WorldOlympiad.git",
    "revision": "bb2e240918d15d822250a33b3504672be545d10d",
}


class NativeQwenChat:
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
