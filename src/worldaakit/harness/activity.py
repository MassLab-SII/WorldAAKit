"""Turn lines a native process prints into the explicit progress channel.

Only opted-in harness processes use this: a benchmark passes a hook (see
``audit.audited_entry``) that returns ``output_progress(parse)`` with its own line parser.
Ordinary output, timestamps, repeated counters and a live process are not progress.
"""
import builtins
from contextlib import nullcontext
import json
import os
import re


class OutputProgress:
    """Counts printed lines that ``parse(line, state)`` accepts. ``parse`` returns the unit of an
    event that advanced (e.g. ``"action events"``) or None; ``state`` is a dict it may keep
    between lines, e.g. to ignore repeated counters."""

    def __init__(self, target, parse):
        self.target, self.parse = target, parse
        self.state, self.counter = {}, 0
        self.original = builtins.print

    def observe(self, text):
        text = re.sub(r"\x1b\[[0-9;]*m", "", text).strip()
        unit = self.parse(text, self.state)
        if not unit:
            return
        self.counter += 1
        payload = (json.dumps({"completed": self.counter, "total": None,
                               "description": text, "unit": unit}) + "\n").encode()
        fd = os.open(self.target, os.O_WRONLY | os.O_APPEND)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)

    def print(self, *args, **kwargs):
        self.original(*args, **kwargs)
        self.observe(str(kwargs.get("sep", " ")).join(str(value) for value in args))

    def __enter__(self):
        builtins.print = self.print
        return self

    def __exit__(self, *_):
        builtins.print = self.original


def output_progress(parse):
    """Progress from printed lines while the framework collects progress; otherwise a no-op."""
    target = os.environ.get("WORLDAAKIT_PROGRESS_FILE")
    return OutputProgress(target, parse) if target else nullcontext()
