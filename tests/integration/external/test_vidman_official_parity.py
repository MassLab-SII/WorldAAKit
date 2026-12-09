"""Parity against the pinned VidMan evaluator and CALVIN reset helper."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from vidman_calvin_fixture import exercise_loop, initial_state

from worldaakit.benchmarks._backends.vidman_calvin import SOURCE_SHA256, sequence_manifest
from worldaakit.benchmarks._backends.vidman_calvin.native import load_initial_state, load_official_loops
from worldaakit.io import digest_file

pytestmark = pytest.mark.external


def test_actual_pinned_reset_helper_keeps_order_and_rng_without_model_imports(
    monkeypatch,
):
    evaluator = os.environ.get("WORLDAAKIT_TEST_VIDMAN_EVALUATOR")
    if not evaluator:
        pytest.skip(
            "set WORLDAAKIT_TEST_VIDMAN_EVALUATOR to test pinned CALVIN reset helpers"
        )
    import numpy as np

    source = (
        Path(os.environ["WORLDAAKIT_TEST_CALVIN_RESET"])
        if os.environ.get("WORLDAAKIT_TEST_CALVIN_RESET")
        else (
            Path(evaluator).parents[2]
            / "dependencies/calvin/calvin_models/calvin_agent/evaluation/utils.py"
        )
    )
    if not source.is_file():
        pytest.skip("pinned CALVIN checkout is not next to VidMan")
    seen = []

    def hash_spy(value):
        seen.append(value)
        return 42

    # The real pyhash extension is a native-environment dependency. This spy
    # checks the original helper's seed input; it does not claim seed parity.
    monkeypatch.setitem(
        sys.modules, "pyhash", SimpleNamespace(fnv1_32=lambda: hash_spy)
    )
    reset = load_initial_state(source)
    condition = dict(sequence_manifest()[0]["initial_condition"])
    state = np.random.get_state()
    robot, scene = reset(condition)
    assert robot.shape == (15,)
    assert scene.shape == (24,)
    assert seen == [str(condition.values())]
    assert np.array_equal(np.random.get_state()[1], state[1])
    assert np.random.get_state()[2:] == state[2:]
    repeated = reset(condition)
    assert np.array_equal(robot, repeated[0])
    assert np.array_equal(scene, repeated[1])


def test_actual_pinned_official_loop_with_fixture_environment(tmp_path):
    path = os.environ.get("WORLDAAKIT_TEST_VIDMAN_EVALUATOR")
    if not path:
        pytest.skip(
            "set WORLDAAKIT_TEST_VIDMAN_EVALUATOR to test the pinned external evaluator"
        )
    assert digest_file(path) == SOURCE_SHA256["evaluator"]
    exercise_loop(tmp_path, load_official_loops(path, initial_state))
