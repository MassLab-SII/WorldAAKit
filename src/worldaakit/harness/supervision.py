"""One recorded outcome for every native unit of work, whatever happens to its process.

A harness benchmark drives a third-party simulator it cannot make reliable. A unit (an episode)
therefore ends, within a bounded number of attempts, in exactly one of: the native result, or an
*abnormal* record when the process did not deliver one (it hung, crashed or timed out) on every
allowed attempt. Abnormal is decided by the process alone and never by a score, so a policy that
simply fails its task is neither retried nor relabelled. Attempts are counted across runs
(``AttemptLedger``), so a job killed mid-unit does not start the count again, and a streak of
abnormal units that no earlier run confirms is treated as a fault of the lane (``FaultGuard``).
An abnormal unit is scored as a failure and reported: one line when it happens, a summary and a
JSON record at evaluation, and a reminder when the abnormal share of an evaluation is high.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

from worldaakit._engine.runtime import CommandFailed, CommandStalled
from worldaakit.harness.episodes import atomic_json
from worldaakit.options import Option

POLICY = "abnormal_episode_as_failure_v1"
HANG, CRASH, TIMEOUT = "simulator_hang", "simulator_crash", "simulator_timeout"
# Kinds a harness adds when the process alone does not tell (``diagnose``): the model API the
# episode calls gave up, or the provider refused its content.
API, REJECTED = "api_failure", "content_rejected"
RESOURCE = "resource_pressure"
# What the error and the end of the failed command's output show about the cause, first match
# first: a GPU without memory for the unit, a provider's content inspection, an API gateway that
# gave up after its own retries.
SIGNS = ((RESOURCE, re.compile(r"cannot create buffer|out of memory", re.IGNORECASE)),
         (REJECTED, re.compile(r"DataInspectionFailed")),
         (API, re.compile(r"gateway_terminal_error")))
# Declared by a harness benchmark that supervises its units. None of them changes what a native
# unit returns, so none enters a stage or checkpoint identity.
OPTIONS = {
    "abnormal_episodes": Option(scope="runtime", description=(
        "fail (default): an episode whose simulator hangs, crashes or times out on every allowed "
        "attempt is recorded and scored as a failure; raise: its task fails instead and recorded "
        "abnormal episodes are refused")),
    "abnormal_attempts": Option(scope="runtime", description=(
        "attempts an episode gets before it is abnormal, earlier runs included (default 2)")),
    "abnormal_streak_limit": Option(scope="runtime", description=(
        "consecutive abnormal episodes of one task, none confirmed by an earlier run, that stop "
        "the task as a lane fault instead of being counted (default 3)")),
    "abnormal_warn_ratio": Option(scope="runtime", description=(
        "abnormal share of the scored episodes above which the evaluation prints a reminder (default 0.1)")),
}
DEFAULTS = {"abnormal_episodes": "fail", "abnormal_attempts": 2, "abnormal_streak_limit": 3,
            "abnormal_warn_ratio": 0.1}
# A watched process that stops reporting progress is killed after this long unless the benchmark
# sets its own limit: without one a hung unit would never end.
STALL_SECONDS = 900.0


def settings(options):
    """The validated supervision options of ``options`` (an adapter's option mapping)."""
    value = {name: options.get(name, default) for name, default in DEFAULTS.items()}
    if value["abnormal_episodes"] not in ("fail", "raise"):
        raise ValueError("abnormal_episodes must be fail or raise")
    for name in ("abnormal_attempts", "abnormal_streak_limit"):
        if type(value[name]) is not int or value[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    ratio = value["abnormal_warn_ratio"]
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0 < ratio <= 1:
        raise ValueError("abnormal_warn_ratio must be a fraction in (0, 1]")
    return value


class DeadlineExhausted(TimeoutError):
    """The budget of the whole task ran out; no unit is to blame and nothing is recorded."""


class LaneFault(RuntimeError):
    """Too many abnormal units in a row that no earlier run confirms: the lane is suspect."""


class ResourcePressure(RuntimeError):
    """The lane's GPU had no memory for the unit (out of memory, no render buffer): other
    processes hold it. No unit is to blame and nothing is recorded; whoever runs the task waits
    for the device and runs it again."""


@dataclass(frozen=True)
class Abnormal:
    kind: str
    error: BaseException
    attempts: int
    confirmed: bool  # the unit also failed in an earlier run, so this lane is not the cause


def diagnose(error, texts=(), tail=65536):
    """Refine what the process alone tells about a failed command, from ``error``, ``texts`` (what
    a harness's worker reported) and the end of the logs ``error`` names. Raises
    ``ResourcePressure`` when they show the lane's GPU ran out of memory; otherwise returns
    ``error``, which carries the kind ``classify`` reports when they show a more specific cause."""
    found = re.search(r"; see (\S+)", str(error))
    texts = [str(error), *map(str, texts)]
    if found:
        first = Path(found.group(1))
        for path in dict.fromkeys((first, first.with_name(first.name.replace(".stderr.log", ".stdout.log")),
                                   first.with_name(first.name.replace(".stdout.log", ".stderr.log")))):
            try:
                with path.open("rb") as stream:
                    stream.seek(max(0, path.stat().st_size - tail))
                    texts.append(stream.read().decode(errors="replace"))
            except OSError:
                continue
    for kind, sign in SIGNS:
        if any(sign.search(text) for text in texts):
            if kind == RESOURCE:
                raise ResourcePressure(f"the lane's GPU had no memory for the unit; nothing is recorded: "
                                       f"{str(error)[:300]}") from error
            error.abnormal_kind = kind
            break
    return error


def classify(error):
    """What the failed process did, from the error ``context.command`` raised; a cause that
    ``diagnose`` found is reported instead."""
    if getattr(error, "abnormal_kind", None):
        return error.abnormal_kind
    if isinstance(error, CommandStalled):
        return HANG
    if isinstance(error, TimeoutError):
        return TIMEOUT
    return CRASH if isinstance(error, CommandFailed) else "unknown"


class AttemptLedger:
    """Failed attempts per unit as JSON lines under ``root``, so the count survives a killed job;
    without ``root`` it lasts for this process. ``run`` names the run that records."""

    def __init__(self, root=None, run=""):
        self.root, self.run, self._memory = (Path(root) if root else None), str(run), {}

    def records(self, unit):
        if self.root is None:
            return list(self._memory.get(unit, ()))
        try:
            lines = (self.root / f"{unit}.jsonl").read_text().splitlines()
        except FileNotFoundError:
            return []
        rows = []
        for line in lines:
            try:
                rows.append(json.loads(line))
            except ValueError:  # the torn last line of a killed job
                continue
        return rows

    def record(self, unit, kind, error):
        """Add one failed attempt; returns how many the unit has now."""
        row = {"at": datetime.now(timezone.utc).isoformat(), "run": self.run, "kind": kind,
               "error": str(error)[:300]}
        if self.root is None:
            self._memory.setdefault(unit, []).append(row)
        else:
            self.root.mkdir(parents=True, exist_ok=True)
            path = self.root / f"{unit}.jsonl"
            # A killed job may have left a torn last line; the new record starts on its own line.
            torn = path.is_file() and path.stat().st_size and not path.read_bytes().endswith(b"\n")
            with path.open("a", encoding="utf-8") as stream:
                stream.write(("\n" if torn else "") + json.dumps(row) + "\n")
        return len(self.records(unit))

    def confirmed(self, unit):
        """Whether the unit also failed in another run (a record that names no run is older)."""
        return any(row.get("run") != self.run for row in self.records(unit))

    def forget(self, unit):
        """Drop what this run recorded for ``unit``: its failures turned out not to be the unit's."""
        rows = [row for row in self.records(unit) if row.get("run") != self.run]
        if self.root is None:
            self._memory.pop(unit, None)
        elif rows:
            temporary = self.root / f"{unit}.jsonl.tmp"
            temporary.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            temporary.replace(self.root / f"{unit}.jsonl")
        else:
            (self.root / f"{unit}.jsonl").unlink(missing_ok=True)


def supervise(run, *, unit, attempts, ledger, recover=None, alive=None, failed=None):
    """Call ``run(attempt)`` until it returns or ``unit`` has failed ``attempts`` times, earlier
    runs included. Returns ``(result, None)`` or ``(None, Abnormal)``. Only what the process did
    counts (``CommandFailed``, ``TimeoutError``); ``DeadlineExhausted`` and every other error
    propagate. ``failed(attempt, error)`` sees each failure and ``recover()`` puts the policy back
    before a retry. ``alive()`` must succeed before a unit is declared abnormal: when it or
    ``recover()`` raises, the model no longer answers, so this run's failures are not the unit's;
    they are forgotten and the error propagates."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return run(attempt), None
        except DeadlineExhausted:
            raise
        except (CommandFailed, TimeoutError) as error:
            kind = classify(error)
            count = ledger.record(unit, kind, error)
            if failed is not None:
                failed(attempt, error)
            check = alive if count >= attempts else recover
            if check is not None:
                try:
                    check()
                except BaseException:
                    ledger.forget(unit)
                    raise
            if count >= attempts:
                return None, Abnormal(kind, error, count, ledger.confirmed(unit))


class FaultGuard:
    """Holds abnormal units back until the lane has proved itself: they are kept at the next
    native result of the same execution, or when it ends. ``limit`` of them in a row, not
    counting units an earlier run confirms, raise ``LaneFault`` with none of the held units kept:
    a dead GPU or model service must not turn a task into failures."""

    def __init__(self, limit, what):
        self.limit, self.what, self.pending, self.streak = limit, what, [], []

    def abnormal(self, item, label, confirmed):
        """Hold an abnormal unit; raises ``LaneFault`` at the limit."""
        self.pending.append(item)
        if confirmed:
            return
        self.streak.append(label)
        if len(self.streak) >= self.limit:
            raise LaneFault(
                f"{self.what}: {len(self.streak)} consecutive abnormal episodes ({', '.join(map(str, self.streak))}) "
                "that no earlier run confirms; none is counted. Check this lane's GPU and model service, "
                "then run again: episodes that fail again are counted as failures.")

    def release(self):
        """The units to keep now: call after a native result, and when the execution ends."""
        items, self.pending, self.streak = self.pending, [], []
        return items


def evidence(error, directory):
    """Hashed copies, under ``directory``, of the logs the failed command's error names."""
    found = re.search(r"; see (\S+)", str(error))
    if not found:
        return []
    first, logs = Path(found.group(1)), []
    for path in dict.fromkeys((first, first.with_name(first.name.replace(".stderr.log", ".stdout.log")),
                               first.with_name(first.name.replace(".stdout.log", ".stderr.log")))):
        if path.is_file():
            data = path.read_bytes()
            checksum = hashlib.sha256(data).hexdigest()
            Path(directory).mkdir(parents=True, exist_ok=True)
            (Path(directory) / f"{checksum}.log").write_bytes(data)
            logs.append({"original_path": str(path), "path": str(Path(directory) / f"{checksum}.log"),
                         "sha256": checksum})
    return logs


def notify(context, message):
    """One line on the run's terminal, now (the run's progress output, else stderr)."""
    log = getattr(context, "log", None)
    if callable(log):
        log(message)
    else:
        print(message, file=sys.stderr, flush=True)


def abnormal_statistics(rows):
    """What a harness marked abnormal in ``rows`` (``failure_kind`` set, ``native_observation``
    False): counts per kind and task, the native count and the abnormal share; None without any."""
    marked = [row for row in rows if row.get("failure_kind")]
    if not marked:
        return None
    kinds, tasks = {}, {}
    for row in marked:
        if row.get("success") is not False or row.get("native_observation") is not False or not row.get("accounting_policy"):
            raise ValueError(f"invalid abnormal episode row: {row.get('episode_id')}")
        kinds[row["failure_kind"]] = kinds.get(row["failure_kind"], 0) + 1
        tasks.setdefault(row["task"], []).append(row["episode_id"])
    return {"policies": sorted({row["accounting_policy"] for row in marked}), "root_cause": "undetermined",
            "kinds": dict(sorted(kinds.items())), "failed_tasks": len(tasks), "failed_episodes": len(marked),
            "native_episodes": len(rows) - len(marked), "ratio": len(marked) / len(rows),
            "tasks": [{"task": task, "failed_episodes": len(ids), "episodes": ids} for task, ids in sorted(tasks.items())]}


def report_abnormal(context, statistics, warn_ratio):
    """Save and print what was counted as a failure; a reminder above ``warn_ratio``."""
    atomic_json(Path(context.run_dir) / "abnormal-episodes.json", {**statistics, "warn_ratio": warn_ratio})
    kinds = ", ".join(f"{kind}={count}" for kind, count in statistics["kinds"].items())
    print(f"Abnormal episodes counted as failure: tasks={statistics['failed_tasks']}, "
          f"episodes={statistics['failed_episodes']} ({kinds}); native episodes={statistics['native_episodes']}; "
          f"abnormal ratio={statistics['ratio']:.2%}", file=sys.stderr, flush=True)
    if statistics["ratio"] > warn_ratio:
        print(f"REMINDER: {statistics['ratio']:.1%} of the scored episodes are abnormal (above {warn_ratio:.0%}). "
              "They are scored as failures; check the simulator environment before relying on these scores.",
              file=sys.stderr, flush=True)
