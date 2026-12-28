"""Split evaluation: ``--skip-score`` on one machine, ``--score-from`` on another."""

from __future__ import annotations

from pathlib import Path

from worldaakit.io import read_json, write_json
from worldaakit.suite import SuiteRunner, load_suite


class SplitRunMixin:
    """A suite run that stops after prediction, and one that scores recorded predictions."""

    def write_suite(self, name, models, benchmarks):
        config = self.root / f"{name}.json"
        write_json(config, {"name": name, "output_dir": str(self.root / name),
                            "models": models, "benchmarks": benchmarks})
        return config

    def run_suite(self, config, **options):
        return SuiteRunner(load_suite(config, registry=self.registry), self.registry, **options).run()

    def cell_runs(self, report):
        return [Path(cell["run_dir"]) for cell in report["cells"]]

    def result(self, report, index=0):
        return read_json(self.cell_runs(report)[index] / "result.json")

    def coverage(self, report, index=0):
        return self.result(report, index)["metadata"]["generation_coverage"]
