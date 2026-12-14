"""Claude via the Anthropic Messages API."""
from worldaakit import Option
from worldaakit.api import providers
from ._shared.hosted_chat import HostedChat, HostedClient


class _Messages(HostedClient):
    route = "/messages"
    RETRYABLE = HostedClient.RETRYABLE | {529}
    stream = False
    omitted_parameters = ("seed", "temperature", "tool_choice", "parallel_tool_calls")

    def __init__(self, http, **kwargs):
        super().__init__(http, **kwargs)
        http.headers.pop("Authorization", None)
        http.headers.update(providers.headers(http.secret))

    def encode_request(self, body):
        payload = providers.messages_payload({"max_tokens": 4096, **body})
        return {**payload, "stream": self.stream, "output_config": {"effort": body["reasoning_effort"]}}

    def send(self, payload):
        if payload["stream"]:
            return self.http.stream("POST", self.route, payload, providers.read_stream)
        return super().send(payload)

    def decode_response(self, response):
        return providers.completion(response)


class ClaudeFable5p2(HostedChat):
    id = "claude-fable-5.2"
    name = "Claude Fable 5.2"
    key_env = "ANTHROPIC_API_KEY"
    clients = {"messages": _Messages, "chat_completions": HostedClient}
    endpoints = {"chat": HostedChat.chat}
    options = {
        "api_format": Option(str, default="messages"),
        "stream": Option(bool, default=False, scope="runtime",
                         description="Stream native Messages replies"),
        "base_url": Option(str, default="https://api.anthropic.com/v1"),
        "model": Option(str, default="claude-fable-5-2"),
    }

    def __init__(self, options=None):
        super().__init__(options)
        if self.api_format == "chat_completions" and not self.options.get("base_url"):
            raise ValueError("Claude Chat Completions requires a compatible gateway base_url")
        if self.api_format != "messages" and self.options.get("stream"):
            raise ValueError("Claude streaming requires api_format=messages")

    def start(self, context):
        super().start(context)
        if self.api_format == "messages":
            self.client.stream = self.option("stream")
