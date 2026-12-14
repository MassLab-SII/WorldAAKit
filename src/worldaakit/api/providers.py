"""Request profiles of hosted chat APIs: how a client rewrites an OpenAI chat-completions request
for one provider, as our hosted-API results sent it.

A profile is named by ``request_profile`` (an ``openai-chat`` option, or a field of a feedback
controller's ``external_api``). Every profile removes ``seed``, ``chat_template_kwargs`` and
``temperature``, sets ``reasoning_effort: high`` and ``stream: false``, and turns a JSON-schema
output (``structured_outputs`` or ``response_format: json_schema``) into
``response_format: json_object``, appending the schema to the system instruction. Then:

- ``deepseek``: ``thinking: {type: enabled}``
- ``kimi``: ``temperature: 1``
- ``minimax``: ``temperature: 1`` and ``thinking: {type: adaptive}``
- ``claude``: the request as an Anthropic Messages request (``POST /messages``, streamed): system
  text joined into ``system``, inline images as base64 image blocks, the same ``max_tokens``,
  ``thinking: {type: adaptive, display: summarized}`` and ``output_config: {effort: high}``. The
  reply is read back as a chat completion whose ``reasoning_content`` is the thinking summary.

Everything else in the request is sent as it is.
"""
import copy
import json

PROFILES = ("deepseek", "kimi", "minimax", "claude")
REMOVED = ("seed", "chat_template_kwargs", "temperature")
SCHEMA_NOTE = "\nReturn one JSON object satisfying the following output schema: "
ANTHROPIC_VERSION = "2023-06-01"


def check(profile):
    if profile is not None and profile not in PROFILES:
        raise ValueError(f"request_profile must be one of {', '.join(PROFILES)}")
    return profile


def rewrite(profile, body):
    """``body`` (an OpenAI chat-completions request) as ``profile`` sends it."""
    check(profile)
    body = copy.deepcopy(body)
    for field in REMOVED:
        body.pop(field, None)
    body.update(reasoning_effort="high", stream=False)
    if profile == "deepseek":
        body["thinking"] = {"type": "enabled"}
    elif profile in ("kimi", "minimax"):
        body["temperature"] = 1
        if profile == "minimax":
            body["thinking"] = {"type": "adaptive"}
    schema = (body.pop("structured_outputs", None) or {}).get("json")
    if (body.get("response_format") or {}).get("type") == "json_schema":
        schema = body["response_format"]["json_schema"]["schema"]
    if schema:
        system = body["messages"][0]
        if system["role"] != "system" or not isinstance(system["content"], str):
            raise ValueError("a JSON-schema request needs a leading system instruction")
        body["response_format"] = {"type": "json_object"}
        system["content"] += SCHEMA_NOTE + json.dumps(schema, separators=(",", ":"))
    return messages_request(body) if profile == "claude" else body


def messages_request(body):
    """Apply the published Claude feedback profile to the converted messages."""
    return {**messages_payload(body), "stream": True,
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": body.get("reasoning_effort", "high")}}


def messages_payload(body):
    """Convert system, text and image blocks independently of sampling and streaming."""
    system, messages = [], []
    for message in body["messages"]:
        content = message.get("content")
        if content is None:
            continue
        if message["role"] == "system":
            system.append(content if isinstance(content, str)
                          else "".join(part["text"] for part in content if part["type"] == "text"))
            continue
        if isinstance(content, list):
            blocks = []
            for part in content:
                if part["type"] == "text":
                    blocks.append({"type": "text", "text": part["text"]})
                elif part["type"] == "image_url":
                    head, data = part["image_url"]["url"].split(",", 1)
                    if not head.startswith("data:") or ";base64" not in head:
                        raise ValueError("the claude profile sends inline base64 images only")
                    blocks.append({"type": "image", "source": {"type": "base64",
                                                               "media_type": head[5:].split(";")[0], "data": data}})
                else:
                    raise ValueError(f"the claude profile cannot send a {part['type']} part")
            content = blocks
        messages.append({"role": message["role"], "content": content})
    if (body.get("response_format") or {}).get("type") == "json_object" and system and "JSON" not in system[-1]:
        system[-1] += "\nReturn one JSON object."
    request = {"model": body["model"], "max_tokens": body["max_tokens"], "messages": messages}
    if system:
        request["system"] = "\n".join(system)
    return request


def headers(api_key):
    """The headers of a Messages request."""
    return {"Content-Type": "application/json", "x-api-key": api_key, "anthropic-version": ANTHROPIC_VERSION}


class StreamOverloaded(ValueError):
    """The provider reported temporary overload after opening the event stream."""


class IncompleteStream(ValueError):
    """The connection ended before the provider supplied a stop reason."""


def read_stream(lines):
    """The message a streamed Messages reply (server-sent event lines) assembles to."""
    message, blocks, event = None, {}, None
    for raw in lines:
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        if line.startswith("event:"):
            event = line[6:].strip()
            continue
        if not line.startswith("data:"):
            continue
        try:
            data = json.loads(line[5:])
        except json.JSONDecodeError:
            if line.endswith(("\r", "\n")):
                raise
            break  # EOF partway through the last event.
        kind = data.get("type", event)
        if kind == "message_start":
            message = dict(data["message"], content=[])
        elif kind == "content_block_start":
            blocks[data["index"]] = dict(data["content_block"])
        elif kind == "content_block_delta":
            block, delta = blocks.setdefault(data["index"], {}), data["delta"]
            if delta.get("type") == "text_delta":
                block["text"] = block.get("text", "") + delta["text"]
            elif delta.get("type") == "thinking_delta":
                block["thinking"] = block.get("thinking", "") + delta["thinking"]
        elif kind == "message_delta":
            if message is None:
                raise ValueError("stream delta before message_start")
            message.update({k: v for k, v in (data.get("delta") or {}).items() if v is not None})
            message["usage"] = {**(message.get("usage") or {}), **(data.get("usage") or {})}
        elif kind == "error":
            error = data.get("error")
            detail = "stream error: " + json.dumps(error)[:300]
            if isinstance(error, dict) and error.get("type") == "overloaded_error":
                raise StreamOverloaded(detail)
            raise ValueError(detail)
        elif kind == "message_stop":
            if not message or not message.get("stop_reason"):
                raise ValueError("stream received message_stop without a stop reason")
            break
    if not message or not message.get("stop_reason"):
        raise IncompleteStream("stream ended without a complete message")
    message["content"] = [blocks[index] for index in sorted(blocks)]
    return message


def token_usage(usage):
    """Map native token counts to Chat Completions, preserving reported zeros."""
    counts = {key: value for key, value in (usage or {}).items() if type(value) is int and value >= 0}
    result = {}
    if "input_tokens" in counts:
        result["prompt_tokens"] = sum(counts.get(key, 0) for key in (
            "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    if "output_tokens" in counts:
        result["completion_tokens"] = counts["output_tokens"]
    if "total_tokens" in counts:
        result["total_tokens"] = counts["total_tokens"]
    elif "prompt_tokens" in result and "completion_tokens" in result:
        result["total_tokens"] = result["prompt_tokens"] + result["completion_tokens"]
    return result


def completion(message):
    """A Messages reply as a chat completion; its thinking summary becomes ``reasoning_content``."""
    if message.get("type") != "message":
        return {"model": message.get("model")}
    text = "".join(b.get("text", "") for b in message.get("content", []) if b.get("type") == "text")
    thinking = "\n".join(b["thinking"] for b in message.get("content", [])
                         if b.get("type") == "thinking" and b.get("thinking"))
    reply = {"role": "assistant", "content": text}
    if thinking:
        reply["reasoning_content"] = thinking
    finish = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}.get(
        message.get("stop_reason"), message.get("stop_reason"))
    return {"id": message.get("id"), "object": "chat.completion", "model": message.get("model"),
            "choices": [{"index": 0, "message": reply, "finish_reason": finish}],
            "usage": token_usage(message.get("usage")),
            "stop_reason": message.get("stop_reason")}
