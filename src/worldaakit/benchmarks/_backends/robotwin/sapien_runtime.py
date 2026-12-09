"""SAPIEN rendering setup for the RoboTwin simulator process (a hook for ``audited_entry``).

Imports only the standard library: it runs inside the simulator before SAPIEN loads.
"""
from contextlib import nullcontext
import os
from pathlib import Path
import sys


def sapien_egl_vendor(python):
    """Deduplicate version-directory aliases before choosing the packaged EGL ICD."""
    prefix = Path(python).parent.parent
    paths = sorted({path.resolve() for path in prefix.glob(
        "lib/python*/site-packages/sapien/vulkan_library/10_nvidia.json")})
    if len(paths) > 1:
        raise ValueError("ambiguous SAPIEN EGL libraries in the declared runtime: " + ", ".join(map(str, paths)))
    return str(paths[0]) if paths else None


def sapien_egl_scope():
    """Native hook: pin the running interpreter's packaged EGL ICD before SAPIEN loads."""
    icd = sapien_egl_vendor(sys.executable)
    if icd:
        os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = icd
    return nullcontext()
