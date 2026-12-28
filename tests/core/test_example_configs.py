"""Exercise every shipped example through suite loading and binding, offline."""
import pytest

from repo_paths import EXAMPLES
from worldaakit.suite import SuiteRunner, load_suite

# These examples require a user-provided model. Keep the exception specific to the file and ID.
TEMPLATES = {
    "vidman-calvin/feedback.yaml": "${CALVIN_MODEL}",
    "vidman-calvin/vidman_calvin.yaml": "your-calvin-policy",
    "worldolympiad/template.yaml": "${WORLDOLYMPIAD_MODEL}",
}
EXAMPLE_FILES = sorted(
    path.relative_to(EXAMPLES).as_posix()
    for path in EXAMPLES.rglob("*")
    if path.suffix in {".yaml", ".yml"} and not {"outputs", "results"}.intersection(path.relative_to(EXAMPLES).parts)
)


@pytest.mark.parametrize("example", EXAMPLE_FILES)
@pytest.mark.parametrize("test_mode", [False, True], ids=["normal", "test"])
def test_example_config(example, test_mode, registry, examples_root, monkeypatch):
    for key in ("CALVIN_MODEL", "WORLDOLYMPIAD_MODEL"):
        monkeypatch.delenv(key, raising=False)
    config = load_suite(examples_root / example, registry=registry, test_mode=test_mode)
    if example in TEMPLATES:
        run, = config.runs
        assert run.model.id == TEMPLATES[example]
        registry.benchmark(run.benchmark.id)(run.benchmark.options)
        return

    suite = SuiteRunner(config, registry)
    with suite._roots.activate():
        cells = list(suite._cells())
    assert len(cells) == len(config.runs)
    for cell in cells:
        assert cell.match.status == "runnable", (cell.model_spec.id, cell.benchmark_spec.id, cell.match.reasons)
