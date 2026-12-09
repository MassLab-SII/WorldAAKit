from ._shared.local_chat import LocalChatModel


class HYEmbodiedVLM(LocalChatModel):
    id = "hy-embodied-vlm-1.0-a3b"
    kind = "hy"

    def configuration(self, p):
        from ._backends.hy_embodied_vlm.compat import load_config

        config, info = load_config(p)
        return {"config": config, "key_mapping": info["key_mapping"]}
