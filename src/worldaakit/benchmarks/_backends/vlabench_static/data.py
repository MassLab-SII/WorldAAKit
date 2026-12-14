"""Pinned VLABench vlm_evaluation_v1.0 release -> the episode tree the adapter reads.

No manifest is built: the adapter reads episodes directly, so ``validate`` mirrors its glob.
"""

from pathlib import Path

from ..._shared.data_release import Release, hf_snapshot, link, raw_dir, record_release

DIMS = ("CommenSence", "Complex", "M&T", "PhysicsLaw", "Semantic", "Spatial")

EPISODE_FILES = (
    "input/input.png",
    "input/input_mask.png",
    "input/instruction.txt",
    "output/operation_sequence.json",
)


def download(spec, dest):
    hf_snapshot(
        spec,
        raw_dir(dest),
        ["**/input/*", "**/output/operation_sequence.json", "*.zip", "*.tar.gz"],
    )
    record_release(dest, spec)


def prepare(dest, resources):
    release = Release(dest)
    for p in release.files:
        if "input" in p.parts or "output" in p.parts:
            for dim in DIMS:
                if dim in p.parts:
                    link(p, dest / "dataset/vlm_evaluation_v1.0" / Path(*p.parts[p.parts.index(dim):]))
                    break


def validate(dest):
    data = dest / "dataset/vlm_evaluation_v1.0"
    episodes = [
        p.parent.parent
        for d in DIMS
        for p in sorted((data / d).glob("*/example*/input/instruction.txt"))
    ]
    if len(episodes) != 4500:
        raise ValueError(f"Expected 4500 static episodes, found {len(episodes)}")
    for episode in episodes:
        for relative in EPISODE_FILES:
            path = episode / relative
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(path)
    print("4500 static episodes present")


if __name__ == "__main__":
    import sys
    from pathlib import Path as _Path
    from ..._shared.data_release import run_data_cli

    run_data_cli("vlabench-static", sys.modules[__name__], _Path(__file__).resolve().parent)
