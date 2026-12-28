"""The pinned RoboProbe EEF scaffold in RoboDojo's simulator process, with its completions
answered by the lane's chat model through the channel.

The scaffold (RoboDojo_Agent_L3_Inspect_EEF of the RoboProbe reference) keeps its agent, tools
and planner; only its client changes: each completion is one ``CHAT`` call with the messages and
tools exactly as the scaffold wrote them, its data-URI images sent as the encoded bytes, and the
assistant message, usage and response identifiers returned in the chat-completions shape. Every
request and answer is recorded next to the episode's trace.
"""
import base64
import binascii
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import time

# The scaffold's request settings (its reference client): one tool call per completion, medium
# reasoning, at most 8192 output tokens and 100 completions per episode.
PARAMETERS = {"parallel_tool_calls": False, "reasoning_effort": "medium", "max_tokens": 8192}
BUDGET = 100
EXECUTION_PROFILES = ("reference", "bounded_joint_path_v1", "diagnostic_half_step")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def outline(messages, directory):
    """``messages`` with each data-URI image part replaced by ``image:<i>``, and the image files."""
    images = []

    def part(value):
        url = (value.get("image_url") or {}).get("url", "") if value.get("type") == "image_url" else ""
        if not url.startswith("data:"):
            return value
        header, _, data = url.partition(",")
        mime = header[len("data:"):].split(";")[0]
        try:
            content = base64.b64decode(data, validate=True)
        except binascii.Error as error:
            raise ValueError("the scaffold sent an image that is not base64") from error
        if base64.b64encode(content).decode() != data or header != f"data:{mime};base64":
            raise ValueError("the scaffold's image data URI would not round-trip byte for byte")
        path = directory / (hashlib.sha256(content).hexdigest() + (mimetypes.guess_extension(mime) or ".png"))
        if mimetypes.guess_type(path.name)[0] != mime:
            raise ValueError(f"unsupported image type {mime}")
        path.write_bytes(content)
        images.append(path)
        return {**value, "image_url": {**value["image_url"], "url": f"image:{len(images) - 1}"}}

    return [{**message, "content": [part(item) for item in message["content"]]}
            if isinstance(message.get("content"), list) else message for message in messages], images


class ChannelToolClient:
    """The scaffold's completion client: one channel call per completion, no retry, no rewrite."""

    def __init__(self, url, output):
        from worldaakit.api.channel import connect

        output = Path(output)
        attempt = 0
        while True:
            candidate = output if attempt == 0 else output.with_name(output.name + f"-attempt-{attempt:03d}")
            try:
                candidate.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                attempt += 1
        self.output = candidate
        (self.output / "attempt.json").write_text(json.dumps({"attempt": attempt, "logical_output": str(output),
            "created_at": time.time(), "resume_policy": "fresh controller for unfinished native episode"}))
        self.channel = connect(url, directory=self.output / "images")
        self.calls, self.responder = 0, None

    def complete(self, messages, tools):
        if self.calls >= BUDGET:
            raise RuntimeError("RoboProbe completion budget exhausted")
        index = self.calls
        self.calls += 1
        sent, images = outline(messages, self.channel.directory)
        request = {"messages": sent, "tools": tools, "parameters": PARAMETERS,
                   "images": [path.name for path in images]}
        (self.output / f"request-{index:04d}.json").write_text(canonical(request))
        record = {"call": index, "at": time.time(), "request_sha256": hashlib.sha256(canonical(request).encode()).hexdigest()}
        try:
            answer = self.channel.invoke({"messages": sent, "images": images, "tools": tools}, parameters=PARAMETERS)
            provenance = self.channel.provenance
            record.update(usage=answer.get("usage"), message=answer["message"], provenance=provenance)
            responder = (provenance.get("model"), provenance.get("response_model"), provenance.get("system_fingerprint"))
            if self.responder is not None and responder != self.responder:
                raise ValueError("the answering model or its system fingerprint changed within the episode")
            self.responder = responder
            message = answer["message"]
            if "content" not in message and not message.get("tool_calls"):
                # A hosted model that answers with reasoning only leaves ``content`` out. The scaffold reads
                # an empty assistant reply and runs its bounded repair; the record keeps what the provider sent.
                message = {**message, "content": ""}
                record["empty_reply_normalized"] = True
            record["reasoning_observed"] = bool(message.get("reasoning_content") or message.get("reasoning"))
            # Reasoning visibility is telemetry, not an extra condition imposed on the native scaffold.
            if not answer.get("usage"):
                raise ValueError("the model reported no usage")
            record["status"] = "received"
            return {"id": provenance.get("response_id"), "model": provenance.get("response_model"),
                    "system_fingerprint": provenance.get("system_fingerprint"), "usage": answer["usage"],
                    "choices": [{"index": 0, "finish_reason": provenance.get("finish_reason"), "message": message}]}
        except Exception as error:
            record.update(status="error", error_type=type(error).__name__, error=str(error))
            raise
        finally:
            record["latency_seconds"] = time.time() - record["at"]
            (self.output / f"response-{index:04d}.json").write_text(json.dumps(record, indent=2, default=str))

    def provider_status(self):
        return {"provider": "lane_chat_model", "requests": self.calls, "transport_retries": 0,
                "model": self.channel.model}


@contextmanager
def success_is_terminal(task_env):
    """End the episode once the task publishes ``success``.

    Some RoboDojo tasks set ``success`` before the generic ``is_episode_end`` helper observes it, and
    the scaffold would otherwise issue one more chat request on a finished episode.
    """
    original = task_env.is_episode_end

    def is_episode_end():
        if original():
            return True
        success = getattr(task_env, "success", None)
        if success is None:
            return False
        if isinstance(success, (list, tuple)):
            return any(bool(value) for value in success)
        try:
            return bool(success[0])
        except (IndexError, TypeError, KeyError):
            return bool(success)

    task_env.is_episode_end = is_episode_end
    try:
        yield
    finally:
        task_env.is_episode_end = original


def eval_one_episode(task_env, model_client, config_path):
    from XPolicyLab.policy.RoboDojo_Agent_L3_Inspect import deploy as joint
    from XPolicyLab.policy.RoboDojo_Agent_L3_Inspect import policy as common
    from XPolicyLab.policy.RoboDojo_Agent_L3_Inspect_EEF.deploy import _planner
    from XPolicyLab.policy.RoboDojo_Agent_L3_Inspect_EEF.docs import eef_docs_from_joint_docs
    from XPolicyLab.policy.RoboDojo_Agent_L3_Inspect_EEF.policy import EefAgentPolicy
    config = json.loads(Path(config_path).read_text())
    profile = config.get("execution_profile", "reference")
    if profile not in EXECUTION_PROFILES:
        raise ValueError(f"Unknown RoboProbe execution_profile: {profile!r}")
    # The scaffold's planner registry names the provider it reports; its completions come from
    # the client below.
    common.PLANNERS["worldaakit-channel"] = common.Planner(
        config["model"], "chat", "", provider="openai", pin_session=False, reasoning_effort="medium")
    options = {
        "L3_INSPECT_PLANNER": "worldaakit-channel", "L3_INSPECT_MODEL": config["model"],
        "L3_INSPECT_BASE_URL": config["policy"], "L3_INSPECT_API_KEY_ENV": "INF_API_KEY",
        "L3_INSPECT_API_STYLE": "chat", "L3_INSPECT_REASONING_EFFORT": "medium",
        "L3_INSPECT_MAX_LLM_CALLS": str(BUDGET), "L3_INSPECT_KEEP_ALL_IMAGES": "0",
        "L3_INSPECT_IMAGE_HORIZON": "2", "L3_INSPECT_USE_RECIPE": "1", "L3_INSPECT_DEPTH": "off",
        "L3_INSPECT_TRACE_DIR": config["trace_dir"],
    }
    # The reference locates the simulator checkout through ROBODOJO_ROOT, which the harness sets.
    if not os.environ.get("ROBODOJO_ROOT"):
        raise ValueError("RoboProbe runs inside the RoboDojo harness, which sets ROBODOJO_ROOT")
    # Reject inherited experimental modes rather than silently running them.
    forbidden = [k for k, v in os.environ.items() if k.startswith("L3_INSPECT_") and v and k not in options]
    if forbidden:
        raise ValueError("unexpected inherited RoboProbe options: " + str(forbidden))
    os.environ.update(options)
    if int(task_env.num_envs) != 1:
        raise ValueError("RoboProbe reference requires exactly one native environment")
    initial = int(task_env.env_seeds[0])

    def factory(*, action_spec, env, task_env):
        planner = _planner(task_env)
        if config.get("diagnostic_programs"):
            from .diagnostics import ScriptedTools, instrument
            client = ScriptedTools(config, Path(config["trace_dir"]) / f"scripted-layout-{initial}")
            planner = instrument(task_env, planner, Path(config["trace_dir"]) / f"tracking-layout-{initial}")
        else:
            client = ChannelToolClient(config["policy"], Path(config["trace_dir"]) / f"api-layout-{initial}")
        policy_class = EefAgentPolicy
        if profile != "reference":
            from .tracking import bounded_policy
            slow = profile == "diagnostic_half_step"
            if slow and not config.get("diagnostic_programs"):
                raise ValueError("half-step profile is diagnostic only")
            policy_class = bounded_policy(EefAgentPolicy, step_scale=0.5 if slow else 1.0)
        return policy_class(action_spec=replace(action_spec, docs=eef_docs_from_joint_docs(action_spec.docs)),
                            env=env, planner=planner, client=client)
    with success_is_terminal(task_env):
        return joint.eval_one_episode(task_env, model_client, policy_factory=factory)
