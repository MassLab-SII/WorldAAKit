"""Offline license, notice completeness, local scorer, and PEP 639 packaging checks."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
from unittest.mock import patch
import zipfile

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "worldaakit"

FORBIDDEN_ARCHIVE_SUBSTRINGS = (
    "resources/licenses",
    "lingbot_world_v2/_vendor",
    "pio/upstream",
    "video_mme_v2/upstream",
    "vbench2/_vendor/_arcface.py",
    "vbench2/_vendor/_dense_match",
)


def test_minimal_root_license_layout_and_no_scattered_package_licenses():
    assert (ROOT / "LICENSE").is_file()
    assert (ROOT / "THIRD-PARTY-NOTICES.md").is_file()
    assert not (ROOT / "LICENSES").exists()
    assert not (ROOT / "REUSE.toml").exists()
    assert not (SRC / "resources").exists()

    stray = [
        str(p.relative_to(ROOT))
        for p in SRC.rglob("*")
        if p.is_file()
        and re.match(r"^(?:LICEN[CS]E|NOTICE|COPYING|THIRD[-_]PARTY)", p.name, re.I)
    ]
    assert stray == [], f"Consolidate license/notice files into root THIRD-PARTY-NOTICES.md: {stray}"


def test_pyproject_pep639_and_required_notice_texts():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    expr = project["license"]
    assert isinstance(expr, str), "PEP 639 requires a string SPDX expression"
    assert not any(
        c.startswith("License ::") for c in project.get("classifiers", [])
    ), "PEP 639 forbids mixing License classifiers with SPDX license expression"

    # Disallow NonCommercial / ShareAlike / copyleft licenses inside the public Apache-2.0 package.
    assert not re.search(r"\b(NC|SA|GPL|AGPL|LGPL)\b|-NC|-SA", expr), expr
    assert project.get("license-files") == ["LICENSE", "THIRD-PARTY-NOTICES.md"]

    notice = (ROOT / "THIRD-PARTY-NOTICES.md").read_text(encoding="utf-8")
    # Ensure required license texts, copyrights, and verbatim upstream notices are present.
    for required in (
        "MIT License",
        "Permission is hereby granted, free of charge",
        "BSD 3-Clause License",
        "Copyright (c) 2020, princeton-vl",
        "OpenMDW License Agreement, version 1.1 (OpenMDW-1.1)",
        "Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES",
        "https://creativecommons.org/licenses/by/4.0/legalcode",
        "This is not an official Google product.",
        "Copyright (c) 2025 LMMs-Lab",
    ):
        assert required in notice, f"missing required notice clause: {required}"


def test_externalized_restricted_texts_are_not_bundled_in_source():
    wmb_text = (SRC / "benchmarks" / "worldmodelbench.py").read_text(encoding="utf-8")
    wmb_text += (SRC / "benchmarks" / "_backends" / "worldmodelbench" / "judge.py").read_text(encoding="utf-8")
    assert "Violation of Newton's Law" not in wmb_text
    assert "Poor Aesthetics:" not in wmb_text
    lingbot_text = (SRC / "models" / "lingbot_world_v2.py").read_text(encoding="utf-8")
    assert "色调艳丽" not in lingbot_text


def test_local_pio_scoring_matches_geometric_definition():
    from worldaakit.benchmarks._backends.pio.scoring import normalized_bbox_iou

    info = {
        "type_point": "bbx",
        "width": 100,
        "height": 100,
        "polygon": [[10.0, 20.0, 50.0, 20.0, 50.0, 60.0, 10.0, 60.0]],
        "ans": [0.1, 0.2, 0.5, 0.6],
    }
    assert normalized_bbox_iou(info, human_error=0.0) == pytest.approx(1.0)

    half_overlap = {**info, "ans": [0.3, 0.2, 0.7, 0.6]}
    # pred=[30,20,70,60], gt=[10,20,50,60]: inter=20*40=800, union=1600+1600-800=2400 -> 1/3
    assert normalized_bbox_iou(half_overlap, human_error=0.0) == pytest.approx(1.0 / 3.0)


def test_epipolar_match_guards_invalid_flow_and_decoder_length_mismatch():
    from worldaakit.benchmarks._backends.vbench2._epipolar_match import evaluate_epipolar_consistency

    assert evaluate_epipolar_consistency("unused.mp4", -1, 30, -1, 16) == -1
    assert evaluate_epipolar_consistency("unused.mp4", -1, 30, 0.0, 16) == -1
    assert evaluate_epipolar_consistency("unused.mp4", -1, 30, float("nan"), 16) == -1
    assert evaluate_epipolar_consistency("unused.mp4", -1, 30, 10.0, 0.0) == -1

    # Decord reports 40 frames while OpenCV decodes fewer: must not raise IndexError.
    with patch(
        "worldaakit.benchmarks._backends.vbench2._epipolar_match._ransac_inlier_count",
        return_value=0.0,
    ):
        with patch(
            "worldaakit.benchmarks._backends.vbench2._epipolar_match._decode_bgr_frames",
            return_value=[np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(15)],
        ):
            assert evaluate_epipolar_consistency("short15.mp4", -1, 40, 20.0, 16.0) == 0.0
        with patch(
            "worldaakit.benchmarks._backends.vbench2._epipolar_match._decode_bgr_frames",
            return_value=[np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(11)],
        ):
            assert evaluate_epipolar_consistency("short11.mp4", -1, 40, 20.0, 16.0) == -1


def test_sdist_and_wheel_carry_pep639_licenses_and_exclude_forbidden_paths(tmp_path):
    from setuptools import build_meta

    # Stage a clean copy in tmp_path so setuptools never writes egg-info into the repo.
    stage = tmp_path / "src_copy"
    stage.mkdir()
    for name in (
        "pyproject.toml",
        "MANIFEST.in",
        "LICENSE",
        "THIRD-PARTY-NOTICES.md",
        "README.md",
        "README_zh-CN.md",
    ):
        shutil.copy2(ROOT / name, stage / name)
    shutil.copytree(
        ROOT / "src",
        stage / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"),
    )

    sdist_dir = tmp_path / "sdist"
    wheel_dir = tmp_path / "wheel"
    unpack_dir = tmp_path / "unpack"
    sdist_dir.mkdir()
    wheel_dir.mkdir()
    unpack_dir.mkdir()

    expected_license_rel = ("LICENSE", "THIRD-PARTY-NOTICES.md")

    prev = Path.cwd()
    try:
        os.chdir(stage)
        sdist_name = build_meta.build_sdist(str(sdist_dir))
        sdist_path = sdist_dir / sdist_name
        with tarfile.open(sdist_path, "r:gz") as tar:
            sdist_members = tar.getnames()
            tar.extractall(unpack_dir, filter="data")

        pkg_info_path = next(unpack_dir.rglob("PKG-INFO"))
        pkg_info = pkg_info_path.read_text(encoding="utf-8")
        assert (
            "License-Expression: Apache-2.0 AND MIT AND BSD-3-Clause AND CC-BY-4.0 AND LicenseRef-OpenMDW-1.1"
            in pkg_info
        )
        for rel in expected_license_rel:
            assert f"License-File: {rel}" in pkg_info, f"missing License-File in PKG-INFO: {rel}"
            assert any(m.endswith(f"/{rel}") for m in sdist_members), f"missing in sdist: {rel}"
        for forbidden in FORBIDDEN_ARCHIVE_SUBSTRINGS:
            assert not any(forbidden in m for m in sdist_members), f"forbidden in sdist: {forbidden}"

        extracted_roots = [p for p in unpack_dir.iterdir() if p.is_dir()]
        assert len(extracted_roots) == 1
        os.chdir(extracted_roots[0])
        wheel_name = build_meta.build_wheel(str(wheel_dir))
    finally:
        os.chdir(prev)

    wheel_path = wheel_dir / wheel_name
    with zipfile.ZipFile(wheel_path, "r") as zf:
        names = zf.namelist()
        assert "worldaakit/benchmarks/_judge_template.py" in names
        meta_name = next(n for n in names if n.endswith(".dist-info/METADATA"))
        metadata = zf.read(meta_name).decode("utf-8")
        assert (
            "License-Expression: Apache-2.0 AND MIT AND BSD-3-Clause AND CC-BY-4.0 AND LicenseRef-OpenMDW-1.1"
            in metadata
        )
        for rel in expected_license_rel:
            assert f"License-File: {rel}" in metadata, f"missing License-File in METADATA: {rel}"
            assert any(n.endswith(f".dist-info/licenses/{rel}") for n in names), f"missing in wheel: {rel}"
        for forbidden in FORBIDDEN_ARCHIVE_SUBSTRINGS:
            assert not any(forbidden in n for n in names), f"forbidden in wheel: {forbidden}"
