"""Private Qwen3-VL judge. Adapt the prompt and parser to the benchmark's scoring rules."""
from dataclasses import replace

from worldaakit.api.chat import Reply, generation_finish_reason
from worldaakit.options import Option
from worldaakit.runtime import OFFLINE, Runtime
from worldaakit.benchmarks._shared.chat_judges import ChatJudge


class Qwen3VL8BInstruct(ChatJudge):
    id = "qwen3-vl-8b"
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

    def complete(self, messages, parameters, request):
        candidates = parameters.get("candidates")
        reply, logits = self.generate(messages, parameters, scores=bool(candidates))
        scores = None
        if candidates:
            import torch

            logprobs = torch.log_softmax(logits.float(), dim=-1)
            scores = {candidate: logprobs[self._processor.tokenizer.encode(candidate)[0]].item()
                      for candidate in candidates}
        return replace(reply, scores=scores)

    def close(self):
        self._model = self._processor = None
        super().close()


SCORERS = {"judge": ((Qwen3VL8BInstruct, "default", ("text",)),)}


def evaluate(session, case, answer):
    rubric = case.targets["rubric"].data
    inputs = {"prompt": f"Does the candidate satisfy this rubric? Reply YES or NO.\n{rubric}"}
    if answer.type_id == "core.image":
        inputs["images"] = [answer]
    elif answer.type_id == "core.video":
        inputs["video"] = answer
    else:
        inputs["prompt"] += f"\nCandidate: {answer.data}"
    verdict = session.invoke(inputs)
    reply = verdict.outputs["text"].data.strip().upper()
    if reply not in ("YES", "NO"):
        raise ValueError(f"case {case.id}: expected YES or NO, got {reply!r}")
    return reply, reply == "YES"
