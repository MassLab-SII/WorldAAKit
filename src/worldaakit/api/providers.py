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
    """A rewritten chat-completions request as an Anthropic Messages request."""
    system, messages = [], []
    for message in body["messages"]:
        content = message["content"]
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
    request = {"model": body["model"], "max_tokens": body["max_tokens"], "messages": messages, "stream": True,
               "thinking": {"type": "adaptive", "display": "summarized"},
               "output_config": {"effort": body.get("reasoning_effort", "high")}}
    if system:
        request["system"] = "\n".join(system)
    return request


def headers(api_key):
    """The headers of a Messages request."""
    return {"Content-Type": "application/json", "x-api-key": api_key, "anthropic-version": ANTHROPIC_VERSION}


def read_stream(lines):
    """The message a streamed Messages reply (server-sent event lines) assembles to."""
    message, blocks, event = None, {}, None
    for raw in lines:
        line = (raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw).rstrip("\r\n")
        if line.startswith("event:"):
            event = line[6:].strip()
            continue
        if not line.startswith("data:"):
            continue
        data = json.loads(line[5:].strip())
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
            raise ValueError("stream error: " + json.dumps(data.get("error"))[:300])
        elif kind == "message_stop":
            break
    if message is None or not message.get("stop_reason"):
        raise ValueError("stream ended without a complete message")
    message["content"] = [blocks[index] for index in sorted(blocks)]
    return message


def completion(message):
    """A Messages reply as a chat completion; its thinking summary becomes ``reasoning_content``."""
    if message.get("type") != "message":
        return {"model": message.get("model")}
    text = "".join(b.get("text", "") for b in message.get("content", []) if b.get("type") == "text")
    thinking = "\n".join(b["thinking"] for b in message.get("content", [])
                         if b.get("type") == "thinking" and b.get("thinking"))
    usage = message.get("usage") or {}
    prompt = sum(usage.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    reply = {"role": "assistant", "content": text}
    if thinking:
        reply["reasoning_content"] = thinking
    finish = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}.get(
        message.get("stop_reason"), message.get("stop_reason"))
    return {"id": message.get("id"), "object": "chat.completion", "model": message.get("model"),
            "choices": [{"index": 0, "message": reply, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": usage.get("output_tokens"),
                      "total_tokens": prompt + (usage.get("output_tokens") or 0)},
            "stop_reason": message.get("stop_reason")}
