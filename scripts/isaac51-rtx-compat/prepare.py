#!/usr/bin/env python3
"""Prepare a process-local Khronos Profiles layer for Isaac 5.1 on R595.

Root-cause report: https://github.com/isaac-sim/IsaacSim/issues/568#issuecomment-4415180467
This does not install a driver or register a system-wide Vulkan layer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
from pathlib import Path

PROFILE = "VP_MASSWORLD_ISAAC51_R595"
LIMIT = 4 * 1024**3 - 2 * 1024**2


def checked(data, expected):
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise RuntimeError(f"checksum mismatch: {actual} != {expected}")
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer", type=Path, required=True, help="locally built Khronos layer")
    parser.add_argument("--layer-sha256", required=True, help="SHA-256 identity of --layer")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    library = checked(args.layer.read_bytes(), args.layer_sha256)
    layer_sha = args.layer_sha256
    layer = root / "libVkLayer_khronos_profiles.so"
    layer.write_bytes(library)
    layer.chmod(0o755)
    write_profile(root, layer, layer_sha)


def write_profile(root, layer, layer_sha):
    profiles = root / "profiles"
    data_root = root / "xdg-data"
    manifests = data_root / "vulkan/implicit_layer.d"
    profiles.mkdir(exist_ok=True)
    manifests.mkdir(parents=True, exist_ok=True)
    profile = {
        "$schema": "https://schema.khronos.org/vulkan/profiles-0.8-latest.json#",
        "capabilities": {"allocation_limit": {"properties": {
            "VkPhysicalDeviceMaintenance3Properties": {"maxMemoryAllocationSize": LIMIT}}}},
        "profiles": {PROFILE: {"version": 1, "api-version": "1.1.0",
            "label": "MassWorld Isaac 5.1 allocation compatibility", "description": "Finite allocation bound for the R595 sentinel regression.",
            "contributors": {"MassWorld": {"github": "https://github.com/MassLab-SII"}},
            "history": [{"revision": 1, "date": "2026-09-07", "author": "MassWorld", "comment": "Process-local allocation property workaround."}],
            "capabilities": ["allocation_limit"]}},
    }
    manifest = {"file_format_version": "1.2.1", "layer": {
        "name": "VK_LAYER_KHRONOS_profiles", "type": "GLOBAL", "library_path": str(layer),
        "api_version": "1.4.341", "implementation_version": "1", "description": "Khronos Profiles layer",
        "enable_environment": {"MASSWORLD_ISAAC51_VULKAN_COMPAT": "1"},
        "disable_environment": {"MASSWORLD_ISAAC51_VULKAN_COMPAT_DISABLE": ""}}}
    (profiles / (PROFILE + ".json")).write_text(json.dumps(profile, indent=2) + "\n")
    (manifests / "VkLayer_KHRONOS_profiles.json").write_text(json.dumps(manifest, indent=2) + "\n")
    env = {"MASSWORLD_ISAAC51_VULKAN_COMPAT": "1", "VK_KHRONOS_PROFILES_PROFILE_NAME": PROFILE,
           "VK_KHRONOS_PROFILES_SIMULATE_CAPABILITIES": "SIMULATE_PROPERTIES_BIT",
           "VK_KHRONOS_PROFILES_DEBUG_REPORTS": "DEBUG_REPORT_ERROR_BIT",
           "VK_KHRONOS_PROFILES_PROFILE_DIRS": str(profiles),
           "VK_ADD_IMPLICIT_LAYER_PATH": str(manifests),
           "XDG_DATA_DIRS": str(data_root) + ":" + os.environ.get("XDG_DATA_DIRS", "/usr/local/share:/usr/share")}
    (root / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    (root / "activate.sh").write_text("\n".join(f"export {key}={shlex.quote(value)}" for key, value in env.items()) + "\n")
    (root / "manifest.json").write_text(json.dumps({"layer_sha256": layer_sha, "locally_built": True,
        "source_revision": "a400d0b10059b2cc3cd285475593eee79975a5c4",
        "maxMemoryAllocationSize": LIMIT, "scope": "explicitly enabled child processes only"}, indent=2) + "\n")
    print("VULKAN_COMPAT_PREPARED", root, flush=True)


if __name__ == "__main__":
    main()
