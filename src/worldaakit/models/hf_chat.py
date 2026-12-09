"""Generic local Hugging Face vision-language chat adapter."""

from ._shared.local_chat import LocalChatModel


class HFChat(LocalChatModel):
    """Run any local Transformers AutoModelForImageTextToText checkpoint."""

    id = "hf-chat"
    name = "Hugging Face Local Chat"
    kind = "auto"
