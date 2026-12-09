"""Adapter-neutral progress events and a shared stderr renderer."""

from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import sys
import threading
import time

from .progress_events import report_progress as report_external_progress

_LOCK = threading.RLock()
_ACTIVE = None


def progress(scope: str, message: str) -> None:
    message = " ".join(str(message).split())
    with _LOCK:
        if _ACTIVE is not None:
            _ACTIVE.clear()
        print(
            f"[{datetime.now().astimezone():%H:%M:%S}] [WorldAA] [{scope}] {message}",
            file=sys.stderr,
            flush=True,
        )


class StageProgress:
    """Absolute counts per source; adapters declare totals, never inferred from logs."""

    def __init__(self, scope: str, root: Path):
        self.scope = scope
        self.event_path = Path(root) / "evidence" / "progress" / f"{scope}.jsonl"
        self.sources = {}
        self.stream = sys.stderr
        self.tty = self.stream.isatty()
        self.started = time.monotonic()
        self.stop_event = threading.Event()
        self.thread = None
        self.visible = False

    def update(
        self,
        completed: int,
        total: int | None = None,
        *,
        description: str = "",
        source: str = "default",
        unit: str = "items",
    ):
        if type(completed) is not int or completed < 0:
            raise ValueError("completed must be a nonnegative integer")
        if total is not None and (type(total) is not int or total < completed):
            raise ValueError("total must be an integer >= completed, or None")
        if not isinstance(source, str) or not source or not isinstance(unit, str):
            raise ValueError(
                "source and unit must be strings; source must not be empty"
            )
        record = {
            "completed": completed,
            "total": total,
            "description": " ".join(str(description).split())[:120],
            "source": source,
            "unit": unit,
        }
        with _LOCK:
            self.sources[source] = record
            self.event_path.parent.mkdir(parents=True, exist_ok=True)
            with self.event_path.open("a", encoding="utf-8") as output:
                output.write(
                    json.dumps(
                        {
                            "timestamp": datetime.now().astimezone().isoformat(),
                            **record,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    def clear(self):
        if self.tty and self.visible:
            self.stream.write("\r\033[2K")
            self.stream.flush()
            self.visible = False

    def render(self):
        with _LOCK:
            records = list(self.sources.values())
        elapsed = int(time.monotonic() - self.started)
        spinner = "|/-\\"[elapsed % 4]
        status = f"[{spinner}] running (total unknown)"
        if records:
            description = records[-1]["description"]
            units = {r["unit"] for r in records}
            if len(units) == 1 and all(r["total"] is not None for r in records):
                completed = sum(r["completed"] for r in records)
                total = sum(r["total"] for r in records)
                fraction = completed / total if total else 1.0
                filled = int(20 * fraction)
                status = f"[{'#' * filled}{'-' * (20 - filled)}] {completed}/{total} {records[0]['unit']} ({fraction:.0%})"
            else:
                status = f"[{spinner}] running (total unknown or mixed units)"
            if description:
                status += f" {description}"
        return f"[WorldAA] [{self.scope}] {status} | elapsed {elapsed}s"

    def emit(self):
        message = self.render()
        with _LOCK:
            if self.tty:
                self.clear()
                # Keep one physical terminal line; wrapping defeats cursor clearing.
                import shutil

                width = shutil.get_terminal_size(fallback=(120, 24)).columns
                used = 0
                clipped = []
                import unicodedata

                for character in message:
                    used += (
                        2
                        if unicodedata.east_asian_width(character) in {"W", "F"}
                        else 1
                    )
                    if used >= width:
                        break
                    clipped.append(character)
                self.stream.write("\r" + "".join(clipped))
                self.stream.flush()
                self.visible = True
            else:
                print(message, file=self.stream, flush=True)

    def _loop(self):
        while not self.stop_event.wait(0.5 if self.tty else 30.0):
            try:
                self.emit()
            except (OSError, ValueError):
                return

    def __enter__(self):
        global _ACTIVE
        with _LOCK:
            self.previous = _ACTIVE
            _ACTIVE = self
        self.emit()
        self.thread = threading.Thread(
            target=self._loop, daemon=True, name="stage-progress"
        )
        self.thread.start()
        return self

    def __exit__(self, *_):
        global _ACTIVE
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        self.emit()  # Show last reported count, never force 100% on failure.
        with _LOCK:
            if self.tty and self.visible:
                self.stream.write("\n")
                self.stream.flush()
                self.visible = False
            _ACTIVE = self.previous


@contextmanager
def stage_progress(stage, context):
    if stage.uses not in {"model.predict", "benchmark.evaluate"}:
        yield
        return
    run = context.services.get("run")
    with StageProgress(stage.id, context.run_dir) as reporter:
        previous = getattr(run, "_progress_reporter", None)
        if run is not None:
            run._progress_reporter = reporter
        try:
            yield
        finally:
            if run is not None:
                run._progress_reporter = previous


__all__ = ["progress", "report_external_progress", "StageProgress"]
