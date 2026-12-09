"""OpenAI-compatible chat, or the same deployment as an external harness service."""
from worldaakit.api.http import base_url
from worldaakit.api.openai_chat import OpenAIConnection
from worldaakit.protocols import CHAT, SERVICE_OPENAI_CHAT_COMPLETIONS


class OpenAIChat(OpenAIConnection):
    id = "openai-chat"
    endpoints = {
        "chat": CHAT.flags("image", "multi_image", "video", "interleaved", "multi_turn", "tools", "usage"),
        "policy": SERVICE_OPENAI_CHAT_COMPLETIONS,
    }
    endpoint_aliases = {"default": "chat"}

    def service_spec(self):
        """The ``policy`` endpoint: the harness calls this API itself, requesting ``model``."""
        if self.options.get("extra_body"):
            raise ValueError(f"{self.id}: extra_body shapes VISION_CHAT requests only; "
                             "an agent harness sends its own requests")
        model = str(self.options["model"])
        if not model.strip():
            raise ValueError(f"{self.id}: model must be nonempty")
        url = str(self.option("base_url"))
        base_url(url, allow_http=self.options.get("allow_http", False))
        spec = {"endpoint": url, "served_model": model}
        key = self._api_key_env(url)
        if key:
            spec["api_key_env"] = key
        if self.options.get("request_profile"):
            # The harness's own client rewrites each request for the provider (api.providers).
            spec["request_profile"] = self.options["request_profile"]
        return spec
