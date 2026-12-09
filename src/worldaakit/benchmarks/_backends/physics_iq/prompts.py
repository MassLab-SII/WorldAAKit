"""Read immutable, scenario-keyed prompt assets without accessing reference videos."""
import hashlib
import json
import re


def load_prompts(path, expected_sha256, scenarios):
    if not re.fullmatch(r"[0-9a-f]{64}", str(expected_sha256)):
        raise ValueError("frozen_expanded requires a lowercase SHA-256 prompt_sha256")
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"Prompt asset SHA-256 mismatch: {path}")
    records = json.loads(content)
    if not isinstance(records, list):
        raise ValueError("Prompt asset must be a list of named records")
    prompts = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Prompt asset records must be objects")
        name = record.get("name")
        if not isinstance(name, str) or name in prompts:
            raise ValueError("Prompt asset contains an invalid or duplicate name")
        if not isinstance(record.get("prompt"), str) or not record["prompt"].strip():
            raise ValueError(f"Prompt asset has empty text for {name}")
        if not isinstance(record.get("negative_prompt", ""), str):
            raise ValueError(f"Prompt asset has invalid negative text for {name}")
        prompts[name] = record
    expected = {s.removesuffix(".mp4").replace("_take-1_", "_") for s in scenarios}
    if set(prompts) != expected:
        raise ValueError("Prompt asset names must match all take-1 scenarios exactly")
    return prompts, digest
