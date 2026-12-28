# Writing tests

Use pytest functions for new tests. Prefer plain assertions, `pytest.raises` and
parametrized cases with meaningful IDs. Existing `unittest` classes can migrate as a unit.

- Put framework behavior in `core/`. The adapter contracts check registered declarations,
  and the example tests load normal and test configurations without starting models.
- Put plugin-specific inputs, scoring, failure and recovery checks in `models/` or
  `benchmarks/`. Add a small fixture with a known outcome. Keep private helpers nearby.
- Keep the default suite offline and CPU-only. Tests needing extra dependencies, hardware
  or upstream checkouts belong in [integration/](integration/README.md).

Use `registry` for read-only lookups (`builtin_registry()` in existing unittest classes).
Use `isolated_registry` to register test plugins.
Discovery tests should create their own registry. Use `repo_root` and `examples_root`
for shipped files, and `tmp_path`, `data_root` or `models_root` for scratch files.
The latter two are empty directories and do not change environment variables.
For module-level paths, import constants from `repo_paths`.

## Running tests

```sh
python -m pytest -m "not slow"                 # quick checks
python -m pytest -ra                           # full default suite
python -m pytest -n 4 --dist=worksteal         # same suite with pytest-xdist
```

Mark expensive CPU or process lifecycle checks with `@pytest.mark.slow`.
Use `-m slow` to run them separately and `--durations=20` to find bottlenecks.
Keep shared fixtures in `fixtures/` and plugin helpers in the plugin's test directory.
See the [development guide](../docs/en/development.md) for intentional golden updates.
