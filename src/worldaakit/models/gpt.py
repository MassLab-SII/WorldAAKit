"""GPT via the Responses API."""
from worldaakit import Option
from worldaakit.api.providers import token_usage
from ._shared.hosted_chat import HostedChat, HostedClient


class _Responses(HostedClient):
    route = "/responses"
    omitted_parameters = ("seed", "temperature", "tool_choice", "parallel_tool_calls")

    def encode_request(self, body):
        items = []
        for message in body["messages"]:
            content = message.get("content")
            if content is None:
                continue
            if isinstance(content, list):
                content = [
                    {"type": "input_image", "image_url": part["image_url"]["url"]}
                    if part["type"] == "image_url" else {"type": "input_text", "text": part["text"]}
                    for part in content
                ]
            items.append({"role": message["role"], "content": content})
        payload = {"model": self.model, "input": items, "store": False}
        if "max_tokens" in body:
            payload["max_output_tokens"] = body["max_tokens"]
        if "reasoning_effort" in body:
            payload["reasoning"] = {"effort": body["reasoning_effort"]}
        return payload

    def decode_response(self, response):
        status = response.get("status")
        reason = (response.get("incomplete_details") or {}).get("reason")
        truncated = status == "incomplete" and reason == "max_output_tokens"
        if status != "completed" and not truncated:
            raise ValueError(f"Responses API did not complete (status={status}, reason={reason})")
        text = "".join(part.get("text") or "" for item in response.get("output") or [] if item["type"] == "message"
                       for part in item.get("content") or [] if part["type"] == "output_text")
        if not text and not truncated:
            raise ValueError("Responses API returned no text")
        return {"id": response.get("id"), "model": response.get("model"),
                "choices": [{"message": {"role": "assistant", "content": text},
                             "finish_reason": "length" if truncated else "stop"}],
                "usage": token_usage(response.get("usage"))}


class GPT6Astra(HostedChat):
    id = "gpt-6-astra"
    name = "GPT-6 Astra"
    clients = {"responses": _Responses, "chat_completions": HostedClient}
    endpoints = {"chat": HostedChat.chat}
    options = {"model": Option(str, default=id), "api_format": Option(str, default="responses")}
