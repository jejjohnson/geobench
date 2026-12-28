---
paths:
  - "tests/**"
---

# Tests

## Test tiers

- One marker, `slow`: a test over 5 s, here a whole scenario run through the plan selection chose. CI ("CI", `ci.yml`) leaves the slow tests out on a pull request, runs every test on Ubuntu on a push to `main`, and adds macOS once a week. A failure on `main` or in the weekly run files a `ci-failure` issue that the next passing run of the same kind closes. Before merging a change to a runner, a backend, a world or a scenario, run the slow tests of what you changed (`pixi run pytest -m slow tests/kb/test_<name>.py -o addopts=`), or all of them in CI with `gh workflow run ci.yml --ref <branch>`. The test job uploads `coverage.xml` and gates nothing on it.
- `filterwarnings = ["error", "ignore::DeprecationWarning"]` turns any other warning into a failure; `xfail_strict = true`.
- Keep tests fast and offline. A test that needs data, a network or minutes of compute gets a marker: `slow` when it is compute, else a new one registered under `markers` in `[tool.pytest.ini_options]`.
- The pipeline itself is checked by `reproducibility.yml` (`dvc repro`), not by pytest.

## Tests that assert on random draws

- **Incidental randomness** (any draw would do): a fixed seed (`np.random.default_rng(0)`).
- **Behaviour under test** (a sampler, a detection rate): bound the statistic by its own sampling distribution (a number of standard errors), not a tolerance tuned on one draw, and say in a comment where the bound came from.

## What enforces the rules

| Check | Enforces |
|---|---|
| `tests/kb/test_*_sentence*.py`, `test_applications.py` | Every variant of every scenario behaves as the scenario expects with the NumPy backend; the steps agree with their closed forms |
| `tests/kb/test_*_geostack.py` | The GeoStack backend gives what the NumPy one does (skipped outside the `geostack` environment; CI runs them in it) |
| `tests/kb/conftest.py` | The bench tests skip, with a message, when the `references/geoknowledge` submodule is not checked out |
| `tests/kb/test_costs.py` | The timing helpers; every strategy a cost batch times gives the right answer at its check's size (a library's strategy skips outside the `libraries` environment; CI runs it in it) |
| `tests/kb/test_results_page.py` | The results page's tables are what the committed metrics files give |
| `tests/kb/test_record.py` | Metrics are flat numbers; every scenario has a stage; every committed metrics file has as many variants as expected as it has variants |
| `tests/tutorials/test_settings.py` | Every setting a report's script reads is in `configs/reports/`; every stage of a report declares its settings and the package code it imports |
| `tests/test_capabilities.py` | `docs/api/capabilities.md` is current; no name bound to two objects |
| `tests/test_review_guidelines.py` | Copilot's review instructions carry the current "Review guidelines" of `AGENTS.md` |
| ruff (`pixi run lint`), ty (`pixi run typecheck`) | Lint (`E F I UP B SIM RUF`) and types on `src/` |
| `.pre-commit-config.yaml` (`pixi run precommit`) | ruff, ruff-format, whitespace, YAML / JSON syntax, files over 5 MB |
| `notebooks.yml` | `notebooks/*.py` parse; warns on committed `.ipynb` |
| `dvc-check.yml` | `dvc status` and `dvc dag` run on PRs touching the pipeline |
| `experiment-report.yml` | A PR comment with `dvc metrics diff`, `dvc params diff`, `dvc status` |
| `reproducibility.yml` | The whole pipeline (`dvc repro`) weekly and on demand |
| `citation.yml` | `CITATION.cff` validates |
| `conventional-commits.yml` | PR titles are Conventional Commits with a lowercase subject |

The runners' scenario-level tests take minutes, so they are marked `slow` ("Test tiers"). The GeoStack backend's libraries (plumax and the stack under it) are only in the `geostack` environment, installed from git at the commits the pinned geostack holds (the `dependency-overrides` in `pyproject.toml`; `tests/kb/test_record.py` checks them); CI's `geostack` job runs `tests/kb/test_*_geostack.py` there.
