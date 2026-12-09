from pathlib import Path
from unittest.mock import patch

import pytest

from worldaakit._engine.worker import WorkerContext
from worldaakit.context import state_dir


def test_state_directories_are_named_and_persistent(tmp_path):
    directory = state_dir(tmp_path / "state", "provider/receipts")
    (directory / "operation.json").write_text("accepted")
    assert directory == (tmp_path / "state/provider/receipts").resolve()
    assert state_dir(tmp_path / "state", "provider/receipts") == directory
    assert (directory / "operation.json").read_text() == "accepted"
    assert state_dir(tmp_path / "state", "other") != directory


@pytest.mark.parametrize("name", (
    "", ".", "..", "../escape", "a/../escape", "a/./b", "/absolute", "a//b",
    "a/", "C:/absolute", "C:relative", r"a\b", r"\\server\share", "bad\x00name",
))
def test_state_directories_reject_unsafe_names_without_creating_files(tmp_path, name):
    with pytest.raises(ValueError, match="relative path"):
        state_dir(tmp_path / "state", name)
    assert list(tmp_path.iterdir()) == []


def test_state_directories_reject_non_string_names(tmp_path):
    with pytest.raises(TypeError, match="must be a string"):
        state_dir(tmp_path, Path("provider"))


def test_state_directories_reject_symlinks_outside_the_root(tmp_path):
    root = tmp_path / "state"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "provider").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="stay within its root"):
        state_dir(root, "provider/receipts")
    assert list(outside.iterdir()) == []


def test_worker_state_belongs_to_the_output_root_not_call_directories(tmp_path):
    contexts = [WorkerContext({
        "run_dir": str(tmp_path / "run"),
        "work_dir": str(tmp_path / "run/.calls" / name),
        "history_root": str(tmp_path / "history"),
    }) for name in ("first", "retry")]
    try:
        first, retry = contexts
        assert first.work_dir != retry.work_dir
        assert first.state_dir("provider") == retry.state_dir("provider")
        # Durable state belongs to the output root, so every later run resumes it.
        assert first.state_dir("provider") == (tmp_path / "history/.state/provider").resolve()
        assert not (tmp_path / "run/state").exists()
    finally:
        for context in contexts:
            context.close()


def test_worker_ranks_and_deferred_cleanup_remain_process_owned(tmp_path):
    with patch.dict("os.environ", {"RANK": "1", "LOCAL_RANK": "1", "WORLD_SIZE": "2"}):
        context = WorkerContext({"run_dir": str(tmp_path), "work_dir": str(tmp_path / "work")})
    callbacks = []
    try:
        assert (context.rank, context.local_rank, context.world_size) == (1, 1, 2)
        assert context.resources["rank"] == 1
        context.after_commit(lambda: callbacks.append("first"))
        context.after_commit(lambda: callbacks.append("second"))
        context.state_dir("native")
        assert not callbacks
        with patch("worldaakit._engine.worker.report_progress") as progress:
            context.report_progress(1, 2)
            progress.assert_not_called()
        context.close()
        assert not callbacks
        context.finish()
        context.finish()
        assert callbacks == ["second", "first"]
    finally:
        context.close()
