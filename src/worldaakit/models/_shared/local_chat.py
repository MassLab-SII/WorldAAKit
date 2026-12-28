from pathlib import Path
import base64
import io
import time
from worldaakit import ModelAdapter, Artifact, ArtifactBundle, Option, Runtime
from worldaakit.api.chat import generation_finish_reason
from worldaakit.harness.recovery import verified_checkpoint
from worldaakit.io import digest_file
from worldaakit.protocols import CHAT
from worldaakit.protocols.chat import ordered_parts
from .chat_media import image_url, sample_video


def checkpoint_content(checkpoint):
    """Identify local chat weights across inference engines."""
    p = checkpoint.resolve()
    identity = {"checkpoint": str(p)}
    config = p / "config.json"
    if config.is_file():
        identity["config_sha256"] = digest_file(config)
    weights = verified_checkpoint(p)
    if weights is not None:
        identity["weights"] = weights
    return identity


class LocalChatModel(ModelAdapter):
    protocol = CHAT.flags("image", "multi_image", "video", "interleaved", "frame_labels")
    options = {
        "checkpoint": Option(path=True, required=True),
        "video_frames": Option(int, default=32),
        "max_image_edge": Option(default=768),
        "image_transport": Option(str, default="jpeg90"),
        "enable_thinking": Option(bool, default=False),
        "max_context_tokens": Option(int, default=32768),
        "video_input_style": Option(str, default="frames-as-images-v1"),
    }
    runtime = Runtime(
        imports=("torch", "transformers", "cv2", "PIL"),
        assets=("{checkpoint}",),
        shard=True,
    )
    kind = "auto"

    def configuration(self, p):
        return {}

    def start(self, context):
        super().start(context)
        self.model = None

    def content_identity(self):
        return checkpoint_content(self.path("checkpoint")) if self.options.get("checkpoint") else None

    def load(self):
        import torch
        import transformers

        torch.set_num_threads(2)
        p = self.path("checkpoint")
        kw = self.configuration(p)
        self.processor = transformers.AutoProcessor.from_pretrained(
            p, local_files_only=True, trust_remote_code=self.kind == "hy"
        )
        cls = (
            transformers.Cosmos3OmniForConditionalGeneration
            if self.kind == "omni"
            else transformers.AutoModelForImageTextToText
        )
        self.model, info = cls.from_pretrained(
            p,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            local_files_only=True,
            trust_remote_code=self.kind == "hy",
            attn_implementation="eager" if self.kind == "hy" else "sdpa",
            output_loading_info=True,
            **kw,
        )
        if info.get("missing_keys") or info.get("mismatched_keys"):
            raise RuntimeError("Incomplete parameter loading: " + str(info))
        if any(
            str(x) in ("cpu", "disk")
            for x in getattr(self.model, "hf_device_map", {}).values()
        ):
            raise RuntimeError("Insufficient GPU memory: CPU/disk offload is disabled")
        self.model.eval()
        self.processor.tokenizer.padding_side = "left"

    def predict(self, request):
        import torch
        from PIL import Image

        if self.model is None:
            self.load()
        images = []
        converted = []
        trace = []
        native_metadata = []
        transport = []
        messages = request.inputs["messages"].data
        content = ordered_parts(messages[-1])
        ip = request.inputs.get("images", ())
        vp = request.inputs.get("videos", ())

        def image(url):
            transport.append(__import__("hashlib").sha256(url.encode()).hexdigest())
            im = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert(
                "RGB"
            )
            images.append(im)
            converted.append({"type": "image", "image": im})

        for part in content:
            if part["type"] == "text":
                converted.append({"type": "text", "text": part["text"]})
                continue
            index = part["index"]
            media = ip if part["type"] == "image" else vp
            if type(index) is not int or index < 0 or index >= len(media):
                raise ValueError("Invalid media reference")
            path = Path(media[index].uri)
            if part["type"] == "image":
                if self.option("image_transport") == "original-png":
                    im = Image.open(path).convert("RGB")
                    images.append(im)
                    converted.append({"type": "image", "image": im})
                else:
                    image(image_url(path, self.option("max_image_edge")))
            else:
                frames = sample_video(
                    path, self.option("video_frames"), self.option("max_image_edge")
                )
                if self.option("video_input_style") == "native-video-v2":
                    if not self.native_video or self.option("enable_thinking"):
                        raise ValueError("Unsupported native video mode")
                    ims = [
                        Image.open(
                            io.BytesIO(base64.b64decode(url.split(",", 1)[1]))
                        ).convert("RGB")
                        for _, _, url in frames
                    ]
                    import cv2
                    import numpy as np
                    from transformers.video_utils import VideoMetadata

                    cap = cv2.VideoCapture(str(path))
                    try:
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    finally:
                        cap.release()
                    if fps <= 0 or total <= 0:
                        raise ValueError("Invalid source video metadata")
                    frames_array = np.stack([np.asarray(im) for im in ims])
                    native_metadata.append(
                        VideoMetadata(
                            total_num_frames=total,
                            fps=fps,
                            width=frames_array.shape[2],
                            height=frames_array.shape[1],
                            duration=total / fps,
                            frames_indices=[i for i, _, _ in frames],
                        )
                    )
                    converted.append({"type": "video", "video": frames_array})
                    trace.extend({"frame": i, "seconds": s} for i, s, _ in frames)
                else:
                    for i, s, url in frames:
                        if part.get("frame_labels"):
                            converted.append(
                                {
                                    "type": "text",
                                    "text": f"Video frame {i}, time {s:.3f}s:"
                                    if s is not None
                                    else f"Video frame {i}:",
                                }
                            )
                        image(url)
                        trace.append({"frame": i, "seconds": s})
        messages = list(messages[:-1])
        messages.append({"role": "user", "content": converted})
        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.option("enable_thinking"),
        )
        kwargs = {"text": [prompt], "return_tensors": "pt", "truncation": False}
        if images:
            kwargs["images"] = images
        native = [p["video"] for p in converted if p["type"] == "video"]
        if native:
            kwargs.update(
                videos=native, video_metadata=native_metadata, do_sample_frames=False
            )
        inputs = self.processor(**kwargs)
        width = inputs["input_ids"].shape[-1]
        budget = int(request.parameters.get("max_tokens", 512))
        if width + budget > self.option("max_context_tokens"):
            raise ValueError("Context overflow; input is never truncated")
        inputs = {
            k: v.to(self.model.device, dtype=torch.bfloat16)
            if torch.is_floating_point(v)
            else v.to(self.model.device)
            for k, v in inputs.items()
        }
        torch.manual_seed(int(request.parameters.get("seed", 20261001)))
        started = time.monotonic()
        grid_key = "video_grid_thw" if native else "image_grid_thw"
        pixel_key = "pixel_values_videos" if native else "pixel_values"
        expected = inputs[grid_key].detach().cpu().tolist() if images or native else []
        if not native and len(expected) != len(images):
            raise ValueError("Processor dropped image positions")
        visual = next(
            (
                m
                for n, m in self.model.named_modules()
                if n
                in ("model.visual", "visual", "vit", "model.vit", "model.vision_tower")
            ),
            None,
        )
        if (images or native) and visual is None:
            raise ValueError("Vision encoder unavailable for input audit")
        calls = []

        def audit(module, args, kwargs):
            pixels = kwargs.get(
                "pixel_values", kwargs.get("hidden_states", args[0] if args else None)
            )
            grid = kwargs.get(
                "grid_thw",
                kwargs.get("image_grid_thw", args[1] if len(args) > 1 else None),
            )
            calls.append((list(pixels.shape), grid.detach().cpu().tolist()))

        hook = visual.register_forward_pre_hook(audit, with_kwargs=True) if expected else None
        try:
            with torch.inference_mode():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=budget,
                    do_sample=float(request.parameters.get("temperature", 0)) > 0,
                    **(
                        {"temperature": float(request.parameters["temperature"])}
                        if float(request.parameters.get("temperature", 0)) > 0
                        else {}
                    ),
                    use_cache=True,
                )
        finally:
            if hook is not None:
                hook.remove()
        if expected and (not calls or calls[0] != (list(inputs[pixel_key].shape), expected)):
            raise ValueError("Vision forward boundaries differ from processor inputs")
        tokens = out[0, width:]
        finish_reason = generation_finish_reason(tokens, budget, self.model)
        raw = self.processor.decode(
            tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        final = self.processor.decode(
            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        # Decoding without special tokens can hide an unfinished block.
        if raw.rfind("<think>") > raw.rfind("</think>"):
            final = ""
        elif self.option("enable_thinking"):
            if "</think>" in raw:
                end = self.processor.tokenizer.convert_tokens_to_ids("</think>")
                pos = max(i for i, t in enumerate(tokens.tolist()) if t == end)
                final = self.processor.decode(
                    tokens[pos + 1 :],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
            else:
                final = ""
        elif "</think>" in final:
            final = final.rsplit("</think>", 1)[1].strip()
        elif "<think>" in final:
            final = ""
        outputs = {
            "message": Artifact.value("core.json", {"role": "assistant", "content": final}),
            "raw_text": Artifact.value("core.text", raw),
            "trace": Artifact.value(
                "core.json",
                {
                    "frames": trace,
                    "transport_sha256": transport,
                    "prompt_sha256": __import__("hashlib")
                    .sha256(prompt.encode())
                    .hexdigest(),
                    "vision_forward_verified": bool(expected),
                    "image_count": len(images),
                    "input_tokens": width,
                    "output_tokens": len(tokens),
                    "hit_output_limit": finish_reason == "length",
                },
            ),
        }
        return ArtifactBundle(
            request.case_id,
            outputs={k: outputs[k] for k in request.outputs if k in outputs},
            request_id=request.id,
            timings={"inference_seconds": time.monotonic() - started},
            provenance={
                "model": self.id,
                "finish_reason": finish_reason,
                "raw_text": raw,
                "trace": outputs["trace"].data,
            },
        )

    native_video = False

    def close(self):
        self.model = None
        import gc

        gc.collect()
