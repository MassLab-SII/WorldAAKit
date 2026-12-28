from __future__ import annotations

from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pytest

from worldaakit._engine.progress import StageProgress, progress
from worldaakit._engine.runtime import ProgressReader, RuntimeExecutor
from worldaakit.contracts import RuntimeSpec


class Terminal(io.StringIO):
    def isatty(self):
        return True


class ProgressTest(unittest.TestCase):
    def test_sources_are_absolute_and_aggregate(self):
        with tempfile.TemporaryDirectory() as directory:
            reporter = StageProgress("evaluate", Path(directory))
            reporter.update(2, 4, source="a", unit="样本")
            reporter.update(1, 6, source="b", unit="样本")
            reporter.update(2, 4, source="a", unit="样本")
            self.assertIn("3/10", reporter.render())
            self.assertIn("30%", reporter.render())
            reporter.update(2, None, source="b", unit="样本")
            self.assertNotIn("%", reporter.render())
            with self.assertRaises(ValueError):
                reporter.update(11, 10)

    def test_terminal_cleanup_preserves_partial_count_on_failure(self):
        stream = Terminal()
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(stream):
            with self.assertRaises(RuntimeError):
                with StageProgress("evaluate", Path(directory)) as reporter:
                    reporter.update(2, 10, description="评分")
                    reporter.emit()
                    progress("worker", "信息")
                    raise RuntimeError("failed")
            self.assertFalse(reporter.thread.is_alive())
        self.assertIn("2/10", stream.getvalue())
        self.assertNotIn("100%", stream.getvalue())
        self.assertIn("\r\033[2K", stream.getvalue())

    def test_redirected_output_has_no_ansi_or_per_sample_spam(self):
        stream = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(stream):
            with StageProgress("predict", Path(directory)) as reporter:
                for i in range(100):
                    reporter.update(i + 1, 100)
            self.assertEqual(len(stream.getvalue().splitlines()), 2)
            self.assertNotIn("\x1b", stream.getvalue())
            self.assertIn("100/100", stream.getvalue())
            records = reporter.event_path.read_text().splitlines()
            self.assertEqual(len(records), 100)

    def test_progress_reader_ignores_malformed_and_preserves_partial_events(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.jsonl"
            path.write_text('bad\n{"completed": 1,')
            events = []
            reader = ProgressReader(path, events.append)
            reader.poll()
            self.assertEqual(events, [])
            with path.open("a") as stream:
                stream.write('"total": 2}\n{"completed": 2,"unknown": true}\n')
            reader.poll()
            reader.poll()
            self.assertEqual(events, [{"completed": 1, "total": 2}])

    def test_external_process_reports_through_generic_channel(self):
        with tempfile.TemporaryDirectory() as directory:
            events = []
            result = RuntimeExecutor(RuntimeSpec()).run(
                [
                    "python",
                    "-c",
                    "import os,json; p=os.environ['WORLDAAKIT_PROGRESS_FILE']; "
                    "open(p,'a').write(json.dumps({'completed':3,'total':5})+'\\n'); print('ordinary log')",
                ],
                cwd=directory,
                log_dir=directory,
                name="custom-bench",
                on_progress=events.append,
            )
            self.assertEqual(events, [{"completed": 3, "total": 5}])
            self.assertEqual(Path(result.stdout).read_text().strip(), "ordinary log")

    def test_watchdog_does_not_filter_other_callers_progress_events(self):
        for options in ({}, {"inactivity_timeout_seconds": 2}):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                events = []
                result = RuntimeExecutor(RuntimeSpec()).run(
                    ["python", "-c", "import os,json; p=os.environ['WORLDAAKIT_PROGRESS_FILE']; "
                     "open(p,'a').write(json.dumps({'completed':None,'description':'loading'})+'\\n'"
                     "+json.dumps({'completed':1})+'\\n')"],
                    cwd=directory, log_dir=directory, name="custom-progress",
                    on_progress=events.append, **options,
                )
                self.assertEqual(result.returncode, 0)
                self.assertEqual(events, [{"completed": None, "description": "loading"}, {"completed": 1}])

    @pytest.mark.slow
    def test_startup_only_watchdog_stops_after_first_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            result = RuntimeExecutor(RuntimeSpec()).run(
                ["python", "-c", "import os,json,time; p=os.environ['WORLDAAKIT_PROGRESS_FILE']; "
                 "open(p,'a').write(json.dumps({'completed':1})+'\\n'); time.sleep(1.2)"],
                cwd=directory, log_dir=directory, name="startup-only",
                progress_startup_timeout_seconds=1,
            )
            self.assertEqual(result.returncode, 0)

    def test_missing_progress_file_does_not_mask_worker_result(self):
        from worldaakit._engine.runtime import CommandFailed

        for code in (0, 1):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as directory:
                command = [
                    "python", "-c",
                    "import os,sys; os.unlink(os.environ['WORLDAAKIT_PROGRESS_FILE']); "
                    f"print('worker finished'); sys.exit({code})",
                ]
                executor = RuntimeExecutor(RuntimeSpec())
                kwargs = dict(cwd=directory, log_dir=directory, name="missing", on_progress=lambda event: None)
                if code:
                    with self.assertRaises(CommandFailed):
                        executor.run(command, **kwargs)
                else:
                    self.assertEqual(executor.run(command, **kwargs).returncode, 0)

    def test_progress_reader_recovers_after_truncation_and_recreation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.jsonl"
            events = []
            reader = ProgressReader(path, events.append)
            reader.poll()
            path.write_text('{"completed": 100,"total": 200}\n')
            reader.poll()
            path.write_text('{"completed": 1}\n')
            reader.poll()
            path.unlink()
            reader.poll()
            path.write_text('{"completed": 2}\n')
            reader.poll()
            self.assertEqual([item["completed"] for item in events], [100, 1, 2])

    def test_worker_helper_is_optional_outside_harness(self):
        from worldaakit._engine.progress_events import report_progress

        with patch.dict("os.environ", {}, clear=True):
            report_progress(1, 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            path.touch()
            with patch.dict("os.environ", {"WORLDAAKIT_PROGRESS_FILE": str(path)}):
                report_progress(1, 2)
            self.assertEqual(json.loads(path.read_text())["completed"], 1)
