# Development and Documentation Maintenance

## Setting Up a Development Environment

From `WorldAAKit/`, run:

```bash
python -m pip install -e '.[dev,test,docs]'
```

The development environment is for lightweight checks, while model and simulator test dependencies remain in their respective isolated environments. For integration workflows, see [Adding a Model](adding-a-model.md) and [Adding a Benchmark](adding-a-benchmark.md).

## Directory Structure and Responsibilities

| Directory | What to Edit |
|---|---|
| `src/worldaakit/models/` | Model entry points and capability declarations |
| `src/worldaakit/models/_backends/<name>/` | Model-private loading, inference, native servers, and patches |
| `src/worldaakit/benchmarks/` | Datasets, protocols, scoring, and interactive entry points |
| `src/worldaakit/benchmarks/_backends/<name>/` | Official scorers/harnesses, clients, task lists, and patches |
| `protocols/`, `contracts/` | Types, ports, and shared protocols used by both sides |
| `harness/` | Generic native-evaluation machinery independent of model/benchmark names |
| `api/` | Generic HTTP, async task driver, serving, and model channels |
| `_engine/` | Internal planner, executor, cache, and workers |
| `examples/` | Runnable suites and helper scripts |
| `docs/` | Usage, integration, and reference documentation |

Peer plugin entry points never import each other, and models and benchmarks never import each other or reference each other by string path.
Shared code on the same side belongs in its `_shared/` directory, while dependencies specific to one plugin stay in its own backend.
Auto-discovery relies on public adapter classes and unique IDs, and new integrations never add dispatch branches to the core framework.

## Integration Workflow

1. Audit the model's native I/O or the benchmark's official protocol and pick a shared protocol plus required port semantics.
2. Generate a scaffold with `worldaakit new` and implement logic inside your own entry point/backend.
3. Declare `options`, `Runtime`, pinned sources, and assets. Import heavy dependencies inside runtime methods so catalog discovery stays fast and lightweight.
4. Add small-sample fixtures testing compatible/incompatible pairings, data vs. private target boundaries, failures, and resume behavior.
5. Add a suite example and benchmark/model guide, regenerate the built-in catalog, and verify the real end-to-end path in the target environment.

For models, verify preprocessing, parameter mapping, output validation, state handling, and resource cleanup. For benchmarks, verify splits, official repetition counts, grouping, scoring formulas, denominators, and coverage. For APIs, also verify recovery of accepted tasks. For robotics, verify observation/action semantics and official episode protocols.

## Auto-Generated Catalog

```bash
worldaakit catalog docs
PYTHONPATH=src:tests python -m pytest tests/core/test_docs.py tests/core/test_doc_examples.py
```

`docs/en/catalog.md` and `docs/zh/catalog.md` are generated from the registry (`worldaakit catalog docs`) and must not be edited by hand. Regenerate them and inspect the diff whenever adding or modifying models, benchmarks, default paths, or pinned sources.
When changing protocols, options, or registry entries, refresh `tests/core/test_golden.py` snapshots with `WORLDAAKIT_UPDATE_GOLDEN=1`.

## Running Checks

```bash
python -m pytest tests/core/test_layering.py tests/core/test_plugins.py
python -m pytest -ra
ruff check src tests
```

`pytest` defaults to the pure-CPU PR gate (`tests/core`, `tests/models`, `tests/benchmarks`) with `--strict-markers`. Optional heavy-dependency CPU tests (`integration`), opt-in CUDA smoke tests (`gpu`), and pinned upstream checkout parity tests (`external`) live under `tests/integration/` (see `tests/integration/README.md`).

Run targeted tests for your change first, then run the full default test suite and linter. When opening a PR, note the scope you verified (unit tests, smoke run, or full evaluation).

## Previewing and Building Docs

Documentation uses MkDocs Material configured in `mkdocs.yml`. After installing the `docs` extra from the repository root:

```bash
python -m pip install -e '.[docs]'
python -m mkdocs serve --dev-addr 127.0.0.1:8000
```

Open `http://127.0.0.1:8000` in a browser (choose another port if a model server is already using 8000).
The `docs` extra includes Jieba so Chinese search indexing tokenizes Chinese terms automatically.
Saving Markdown triggers live rebuilds. Restart the dev server if needed after editing `examples/README.md` or `examples/README_zh-CN.md`.

Build static HTML with strict validation:

```bash
python -m mkdocs build --strict
```

Output is written to `site/`, ready for static hosting or a custom Read the Docs build. The config does not bind a production domain or auto-publish. Set `site_url` when deploying. `site/` is gitignored—commit only source docs, configs, and scripts.

The build uses MkDocs [file events](https://www.mkdocs.org/dev-guide/plugins/#on_files) and [hooks](https://www.mkdocs.org/user-guide/configuration/#hooks): `docs/_hooks.py` maps `examples/README.md`, `examples/README_zh-CN.md`, and `assets/` into site pages to avoid duplicated files. Local relative links remain browsable inside the Git repo, while the build rewrites out-of-docs links (source files, YAMLs, etc.) to GitHub URLs targeting the configured `main` branch.

## Documentation Review Checklist

Docs use a mirrored per-language directory layout (`mkdocs-static-i18n` in `folder` mode): English pages live under `docs/en/` (default locale) and Chinese pages live under `docs/zh/`. When adding or editing pages, update both `docs/en/` and `docs/zh/` along with `nav` and `nav_translations` in `mkdocs.yml`, and document working directories, inputs, and expected outputs for commands. Keep CLI flags and setup instructions aligned with the current implementation.

```bash
PYTHONPATH=src:tests python -m pytest tests/core/test_docs.py tests/core/test_doc_examples.py
python -m mkdocs build --strict
```

The doc tests validate catalog tables, repository links, and Python snippets in the integration guides, while `mkdocs build --strict` verifies site navigation, internal links, and heading anchors.
Whenever modifying tutorial commands, confirm actual behavior with mocks or the appropriate target environment.
