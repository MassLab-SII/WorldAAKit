"""Pieces shared by closed-loop control policies run from their own source trees (VPP2,
InternW0-Delta): a camera frame reader and an adapter whose environment may need extra paths."""

from dataclasses import replace

from worldaakit.adapter import ModelAdapter


class ExtrasModel(ModelAdapter):
    """A model whose own environment may lack the framework's base packages; ``python_extras`` is a
    directory put first on its path (as XPolicyLab models allow)."""

    def runtime_for_run(self):
        runtime = self.runtime
        if self.options.get("python_extras"):
            runtime = replace(runtime, python_paths=("{python_extras}", *runtime.python_paths))
        return runtime


def frame(artifact):
    """An observed camera image as HWC uint8 RGB."""
    import numpy as np
    from PIL import Image

    return np.asarray(Image.open(artifact.uri).convert("RGB"))
