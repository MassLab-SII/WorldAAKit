"""DeepSeek Flash via its Chat Completions API."""
from worldaakit import Option
from ._shared.hosted_chat import HostedChat, HostedClient


class _DeepSeekChat(HostedClient):
    omitted_parameters = ("seed",)


class DeepSeekV4p1Flash(HostedChat):
    id = "deepseek-v4.1-flash"
    name = "DeepSeek V4.1 Flash"
    key_env = "DEEPSEEK_API_KEY"
    clients = {"chat_completions": _DeepSeekChat}
    endpoints = {"chat": HostedChat.chat}
    options = {
        "base_url": Option(str, default="https://api.deepseek.com"),
        "model": Option(str, default="deepseek-flash"),
    }
