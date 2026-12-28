"""Tiny checkouts for the native entry and channel deployment tests."""
import json

from worldaakit.sources import MARKER


def pinned(root, files, *, inventory=False):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    record = {"source_fingerprint": root.name}
    if inventory:
        record["files"] = {name: {"sha256": "fixture"} for name in files}
    (root / MARKER).write_text(json.dumps(record))
    return root
