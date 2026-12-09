"""Pinned VidMan/CALVIN evaluation resources; no simulator imports here."""

import hashlib
import json
from pathlib import Path

VIDMAN = {
    "id": "vidman-calvin-client",
    "url": "https://github.com/jirufengyu/VidMan.git",
    "revision": "72c4231d361447b543d7bd3982e8ce10597a88ed",
}
CALVIN = {
    "id": "calvin-vidman",
    "url": "https://github.com/mees/calvin.git",
    "revision": "fa03f01f19c65920e18cf37398a9ce859274af76",
    "submodules": {
        "calvin_env": {
            "url": "https://github.com/mees/calvin_env.git",
            "revision": "1431a46bd36bde5903fb6345e68b5ccc30def666",
            "submodules": {
                "tacto": {
                    "url": "https://github.com/lukashermann/tacto.git",
                    "revision": "dd53360d9a8c186f0d6439372ec0be0fa5e21731",
                }
            },
        }
    },
}
POPULATION = 1000
CHAIN_LENGTH = 5
MAX_STEPS = 360
SCHEMA = "worldaakit.vidman-calvin.result/v1"
MANIFEST_SHA256 = "bb269ea3320c2c0854b35e4ac76ca39821b8752913e878981db5f15a83f601bd"
SOURCE_SHA256 = {
    "evaluator": "4852b0b1bc6af80c91a8c627d636bfbfa0a2097ee9e3a7b657e39c563f00118f",
    "sequences": "fbd08f8501b1c96ce564b085881e31a48396e9ab1aebdda1e75570e3387fad29",
    "initial_state": "35e444a68a4a2cc9a8b3195a4f9ad957c2384d7096306e113557d3c0dd8788e8",
    "tasks": "6e905de3ca05118efdd8a51f8a7756ec6e61ffdb2b9b6a2843f0b7e0e9e51dcf",
    "annotations": "d14b0bf960f65158c5815b10ff11d2464073f26ac9b62c9f54e5c90ca352ccfa",
    "scene": "75c1c15067e4bd543d1b69a654769836f6cbbf55c4e44ae30da255c45609523f",
}


def sequence_manifest():
    """The official get_sequences(1000), materialized using numpy==1.26.3.

    Initial-condition pairs deliberately preserve insertion order: CALVIN uses
    str(initial_condition.values()) in its deterministic reset seed.
    """
    data = (Path(__file__).parent / "sequences.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ValueError("pinned CALVIN sequence manifest changed")
    return json.loads(data)


def integer(value, name, *, minimum=1, maximum=None):
    if (
        type(value) is not int
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        raise ValueError(
            f"{name} must be an integer in [{minimum}, {maximum or 'unbounded'}]"
        )
    return value
