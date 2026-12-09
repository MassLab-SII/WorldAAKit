"""Process context for worker isolation tests."""

from worldaakit._engine.runtime import RuntimeExecutor
from worldaakit.contracts import RuntimeSpec


class ProcessContext:
    def __init__(self, directory):
        self.run_dir = directory
        self.history_root = directory
        self._active_executors = {"core": RuntimeExecutor(RuntimeSpec())}

    def command(self, arguments, *, runtime, name, python, **kwargs):
        command = ["python", *arguments] if python else list(arguments)
        return self._active_executors[runtime].run(
            command, log_dir=self.run_dir / "logs", name=name, **kwargs
        )
