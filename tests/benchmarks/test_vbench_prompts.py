from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from worldaakit.benchmarks._backends.vbench2.prompts import AUGMENTED, METADATA, RAW, SHA256
from worldaakit.benchmarks.vbench2 import VBench2
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.io import read_json, write_json


@pytest.fixture
def prompt_suite(tmp_path, monkeypatch):
    short, long = "Second in the official file.", "a" * 180 + " long prompt."
    rows = [{"dimension": [dimension], "prompt_en": short, "auxiliary_info": "expected"}
            for dimension in VBench2.dimensions]
    rows.append({"dimension": ["Composition"], "prompt_en": long})
    write_json(tmp_path / METADATA, rows)
    for relative, lines in [(RAW, [long, short]), *[(path, [name + " long", name + " short"])
                            for name, path in AUGMENTED.items()]]:
        file = tmp_path / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("\n".join(lines), encoding="utf-8")
        monkeypatch.setitem(SHA256, relative, sha256(file.read_bytes()).hexdigest())
    return {"data": str(tmp_path), "samples_per_prompt": 3, "diversity_samples_per_prompt": 2}


@pytest.mark.parametrize("variant", list(AUGMENTED))
def test_augmented_generation_raw_scoring_and_seed_pairing(tmp_path, prompt_suite, variant):
    bench = VBench2({**prompt_suite, "prompt_variant": variant})
    cases = list(bench.cases(None))
    raw_cases = list(VBench2({**prompt_suite, "prompt_variant": "raw"}).cases(None))
    predictions = []
    for case, raw in zip(cases, raw_cases, strict=True):
        assert (case.id, case.parameters) == (raw.id, raw.parameters)
        record = case.metadata["record"]
        assert raw.inputs["prompt"].data == record["prompt_en"]
        suffix = " short" if record["prompt_en"].startswith("Second") else " long"
        assert case.inputs["prompt"].data == variant + suffix
        assert case.metadata["prompt_variant"] == variant
        video = tmp_path / f"{case.id}.mp4"
        video.write_bytes(case.id.encode())
        predictions.append(ArtifactBundle(case_id=case.id, outputs={"video": Artifact.file("core.video", video)}))
    assert len({case.parameters['seed'] for case in cases}) == len(cases)

    def score(target, job, **kwargs):
        from worldaakit.benchmarks.vbench2 import result_paths

        rows = read_json(job["manifest"])
        for row in rows:
            short = row["prompt_en"].startswith("Second")
            if short:
                assert row["auxiliary_info"] == "expected"
            for sample, path in enumerate(map(Path, row["video_list"])):
                assert path.name == f"{row['prompt_en'][:180]}-{sample}.mp4"
                assert path.parent.name == row["dimension"][0]
                assert path.read_bytes().startswith(b"vbench2-")
        return {dim: [0.5, [{"video_path": path, "video_results": 0.5} for path in result_paths(rows, dim)]]
                for dim in job["dimensions"]}

    result = bench.evaluate(cases, predictions, SimpleNamespace(run_dir=tmp_path, call=score))
    assert result.metadata["prompt_variant"] == variant
    assert result.metrics["Total_Score"] == 0.5


def test_default_and_shipped_model_configs_use_original_prompts(prompt_suite, monkeypatch):
    from worldaakit.suite import load_suite

    monkeypatch.setenv("VBENCH2_PROMPT", "wanx_aug")
    bench = VBench2(prompt_suite)
    assert set(bench.case_files()) == {METADATA}
    assert all(case.inputs["prompt"].data == case.metadata["record"]["prompt_en"] for case in bench.cases(None))
    configs = sorted((Path(__file__).resolve().parents[2] / "examples/vbench2").glob("*.yaml"))
    assert configs
    for config in configs:
        suite = load_suite(config)
        for run in suite.runs:
            assert run.benchmark.options["prompt_variant"] == "raw", config
            assert "vbench2" in suite.output_dir.parts, config


def test_invalid_or_missing_augmentation_never_falls_back_to_raw(tmp_path, prompt_suite):
    def generate(variant):
        return list(VBench2({**prompt_suite, "prompt_variant": variant}).cases(None))

    with pytest.raises(ValueError, match="prompt_variant"):
        generate("aug")
    manifest = tmp_path / METADATA
    rows = read_json(manifest)
    rows[0]["prompt_en"] = "no such prompt"
    write_json(manifest, rows)
    with pytest.raises(ValueError, match="no such prompt"):
        generate("wanx_aug")
    asset = tmp_path / AUGMENTED["wanx_aug"]
    asset.write_text("bad\norder", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        generate("wanx_aug")
    asset.unlink()
    with pytest.raises(FileNotFoundError, match="docs/en/benchmarks/vbench2"):
        generate("wanx_aug")
    assert generate("raw")
