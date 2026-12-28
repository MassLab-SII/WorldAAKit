from __future__ import annotations

from pathlib import Path

from evaluation_fixtures import touch

from worldaakit.io import write_json


def record(identifier: str, interactions: list[dict]) -> dict:
    return {
        "id": identifier,
        "settings": {"initial_image": f"images/case_{identifier}.jpg"},
        "interactions": interactions,
    }


def fixture(root: Path) -> dict:
    repo = root / "repo"
    touch(repo / "main.py")
    touch(repo / "src" / "metrics" / "__init__.py")
    touch(repo / "tools" / "run_visual_plausibility.py")
    touch(repo / "src/metrics/vlm/vlm_evaluator.py", b"class VLMClient:\n"
          b"    def __init__(self): pass\n"
          b"    def _encode_image(self, image): pass\n"
          b"    def _call_ark(self, *args): pass\n"
          b"    def _call_openai(self, *args): pass\n")
    write_json(
        repo / "data" / "cases" / "case_1.json",
        record(
            "1",
            [
                {"turn": 1, "type": "navigation", "action": "W"},
                {"turn": 2, "type": "navigation", "action": "right"},
            ],
        ),
    )
    write_json(
        repo / "data" / "cases" / "case_2.json",
        record("2", [{"turn": 1, "type": "event_edit", "action": "a truck"}]),
    )
    touch(repo / "data" / "images" / "case_1.jpg")
    touch(repo / "data" / "images" / "case_2.jpg")
    return {
        "cache_dir": str(root),
        "data": str(repo / "data"),
        "weights": str(touch(root / "weights" / "clip").parent),
        "expected_samples": 2,
    }
