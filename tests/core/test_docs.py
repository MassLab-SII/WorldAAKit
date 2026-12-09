"""Generated documentation stays in sync, and local links resolve."""
import re
from pathlib import Path

from worldaakit.cli import catalog_docs
from worldaakit.registry import Registry
from worldaakit.suite import load_suite

ROOT = Path(__file__).resolve().parents[2]


def test_catalog_matches_the_registry():
    registry = Registry.discover(strict=True)
    for lang in ("en", "zh"):
        expected = catalog_docs(registry, lang=lang)
        assert (ROOT / "docs" / lang / "catalog.md").read_text(encoding="utf-8") == expected, (
            "run: worldaakit catalog docs")


def test_catalog_groups_registered_variants_by_official_task():
    catalog = Registry.discover(strict=True).catalog(kind="benchmarks")
    entries = {track: set() for track in ("T1", "T2", "T3", "T4")}
    extensions = set()
    for record in catalog["benchmarks"]:
        track = record["category"]
        tags = set(record["tags"]).intersection(entries)
        if track in entries:
            assert tags == {track} and record["massworld_entry"]
            entries[track].add(record["massworld_entry"])
        else:
            assert not tags and record["massworld_entry"] is None
            if record["id"] == "mock":
                assert track == "框架自检"
            else:
                assert track == "框架扩展"
                extensions.add(record["id"])
    assert {k: len(v) for k, v in entries.items()} == {"T1": 9, "T2": 4, "T3": 7, "T4": 4}
    assert len(set.union(*entries.values())) == 24
    assert extensions == set()


def test_catalog_documents_bundled_paths_without_the_installation_directory():
    import worldaakit

    text = catalog_docs(Registry.discover(strict=True))
    assert str(Path(worldaakit.__file__).resolve().parent) not in text
    assert "$PACKAGE/benchmarks/_backends/stevo/camera_profiles" in text


def test_local_markdown_links_resolve():
    pages = [
        ROOT / "README.md",
        ROOT / "README_zh-CN.md",
        *(ROOT / "docs" / "en").rglob("*.md"),
        *(ROOT / "docs" / "zh").rglob("*.md"),
        ROOT / "examples" / "README.md",
        ROOT / "examples" / "README_zh-CN.md",
        ROOT / "worldaakit_data" / "README.md",
        ROOT / "worldaakit_models" / "README.md",
    ]
    broken = []
    for page in pages:
        text = re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.S)
        for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text):
            if "://" in target or target.startswith("mailto:"):
                continue
            if not (page.parent / target).exists():
                broken.append(f"{page.relative_to(ROOT)} -> {target}")
    assert broken == []


def test_getting_started_suite_commands_load_shipped_configs():
    guides = [
        ROOT / "README.md",
        ROOT / "README_zh-CN.md",
        ROOT / "docs/en/first-evaluation.md",
        ROOT / "docs/zh/first-evaluation.md",
    ]
    for guide in guides:
        commands = re.findall(r"^worldaakit suite \w+\s+--config (examples/[^\s]+)", guide.read_text(), re.M)
        assert commands, guide
        for config in set(commands):
            assert load_suite(ROOT / config).runs
