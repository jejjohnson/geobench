# AGENTS.md

Standing instructions for **every** coding agent working in this repository (Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth: `CLAUDE.md` and `.github/copilot-instructions.md` point here.

The house style (Python, maths notation, prose, pseudocode, reports) comes from the maintainer's personal skills in [jejagents](https://github.com/jejjohnson/jejagents); "House style" and "Personal skills" below say which skill covers what and carry the essentials, so an agent without those skills installed can still follow them. Where a skill and this file disagree, this file wins.

> **Template note.** This repository is a GitHub template for research projects. Passages that describe the bundled example (the `geobench` package, its configs, its DVC stages, its notebooks) start with an HTML comment `<!-- template-example: … -->`; after adopting the template, rewrite each of them from your own code (the `adopt-template` skill walks through the whole adoption). List them with `grep -rnE '(<!--|#) template-example:' --exclude-dir=.git --exclude-dir=.venv --exclude-dir=.pixi .`. Everything without the marker is a rule for every project made from the template.

## What this repo is

A reproducible benchmark: scenarios with a known truth, runners that put a method to them and score it, and the results each run writes. An installable Python package holds the reusable code, thin scripts run it, a DVC pipeline ties the code, the scenarios and the results together, and MyST docs write it up. The package is the project's library of primitives: a referee, an observer or a backend step written once there is reused by every runner, and anything a script or a notebook needs twice moves into it.

Its first bench runs the plans that the GeoStack knowledge base ([geoknowledge](https://github.com/jejjohnson/geoknowledge), `kb/`) selects, so it reads that knowledge base from the `references/geoknowledge` submodule, and runs the GeoStack libraries at the commits the `references/geostack` submodule pins. What geobench is and how it is organised is [`docs/design/structure.md`](docs/design/structure.md) (a bench for methods, with the knowledge base as its first user); where results live is [`docs/design/bench_results.md`](docs/design/bench_results.md).

| Path | Owns |
|---|---|
| `src/geobench/core/record.py` | What a run writes, whatever the bench measures: `outcome_metrics` (`<variant>.<quantity>` keys, `variants`, `as_expected`), `summary_metrics` (min, max, mean, count of repeated measurements), `write_metrics`, `write_rows` |
| `src/geobench/core/timing.py` | What a call costs on this machine: `best_seconds`, `peak_bytes`, `arithmetic_rate` (operations per second of `w ← x ⊙ y + z`), `constant_of` (the constant and spread of a cost c·f(n)), `held_bytes` (the arrays and byte buffers a call is given), `combine_rounds` (the rounds of a strategy as medians per size), `Timed` (one strategy's measurements, as `outcome_metrics` writes them) |
| `src/geobench/worlds/referees/` | The truth of a scenario: `gaussian_plume` (a steady plume and its column, the ppm m to kg m⁻² factor), `random_field` (Matérn-3/2 covariance), `fourier_field` (Matérn draws by random Fourier features, with their exact gradient and Hessian), `linear_system` (modes that propagate and decay), `generalised_extreme_value` (yearly maxima whose location moves with a covariate, and their exact tail chances) |
| `src/geobench/worlds/observers/` | What an instrument sees of the truth: `spectrometer` (a linear methane absorption with noise), `tracks` (altimeter ground tracks), `soundings` (scattered soundings) |
| `src/geobench/kb/knowledge.py` | `load(root, scenarios)`: the knowledge base's entries and the scenarios, as one dict; the only module that reads the knowledge base's files |
| `src/geobench/kb/runners/` | One runner per kind of sentence (`methane_flux`, `plume_detection`, `mapping`, `detection_curve`, `detector_comparison`, `annual_emissions`, `currents`, `gap_filling`, `forecast`, `attribution`): run every variant of a scenario with the plan selection chose, and score it against the truth |
| `src/geobench/kb/backends/` | The steps of each plan, as a backend runs them: `numpy/` as the knowledge base's notation states them (`statistics.py`: the curves and tests on yes-or-no outcomes, the binned detection fraction the cost batch times among them; `ocean.py`, `gaps.py`, `forecast.py`: currents, gap filling and forecasts; `extremes.py`: the probability ratio of a GEV), `geostack/` by radtrax, plumax, kernellib and gaussx (needs those libraries); `steps.py` is the interface of the methane steps; `numpy/costs.py` holds the strategies the cost batches time (`CASES`: the notation, the inputs a size calls for, a check against a reference); `libraries/costs.py` holds those the knowledge base states with scikit-learn, statsmodels, NumPyro, Optax or Dask (`LIBRARY_CASES`, run in the `libraries` environment, `REQUIRES` naming the module each imports), `libraries/emissions.py` the thinned point process in NumPyro, and `libraries/extremes.py` the GEV with a moving location, sampled by HMC in NumPyro |
| `configs/scenarios/` | The scenarios: a sentence, a truth, what the solver may see, the variants (each with the `label` the results page shows) and what each is expected to do, and a `measure` block for what the knowledge base records; knowledge base entries of the part `scenario` |
| `configs/costs/` | The cost batches: strategies of the knowledge base to time, the sizes for each (bracketing the sizes its clauses ask for), a small size to check the output at, the seed and the repeats; `packages_default.json` and `packages_libraries.json` are the locked packages each environment's batches run on, written by the `cost_packages` stage from `pixi.lock` |
| `references/geoknowledge/` | geoknowledge as a shallow git submodule, pinned; the bench reads `kb/` from it and installs its tool, `geokb` (the `geoknowledge` distribution), from it |
| `references/geostack/` | geostack as a shallow git submodule, pinned; its own submodules give the commits of the GeoStack libraries the `geostack` environment installs |
| `scripts/` | Entry points: `run_scenario.py <scenario>` (one scenario's metrics and per-draw values; `pixi run bench`), `results_tables.py` (the results page's tables; `pixi run results-tables`), `cost_packages.py` (the packages of the cost environments, from `pixi.lock`), `time_costs.py <batch>` (what each strategy of a cost batch costs at each size, timed in rounds minutes apart with the machine's rate measured beside each size, so the knowledge base can keep a time only if its form holds in every round; `pixi run costs`), `convert_notebooks.py` (jupytext → `.ipynb`), `capabilities.py` (the capability index), `review_guidelines.py` (Copilot's copy of the review guidelines) |
| `dvc.yaml` | The pipeline: `kb_scenario@<scenario>`, one stage per scenario, writes `results/metrics/kb/<scenario>.json` (committed) and `results/figures/kb/<scenario>.csv`; `kb_scenario_libraries@<scenario>` runs those whose plan is stated with a library in the `libraries` environment and writes the same; `kb_geostack@<scenario>` runs the scenarios that have a GeoStack backend in the `geostack` environment and writes the same under `geostack/`; `kb_costs@<batch>` writes `results/metrics/kb/costs/<batch>.json` (committed) and `results/figures/kb/costs/<batch>.csv`, which the knowledge base fits the constants of its cited forms to; `kb_costs_libraries@<batch>` times the library cases the same way in the `libraries` environment; the scenario stages' deps include `configs/knowledge_base.yaml` (the commits of the two submodules) and `pixi.lock`, and the cost stages' deps are the files the batches import (not the whole package) and their environment's `configs/costs/packages_<environment>.json` (written from `pixi.lock` by `cost_packages`) in place of the lock, so one commit pins every number and a lock change that moves no package of theirs reruns no batch |
| `data/{raw,processed,external}/`, `results/{metrics,figures,tables}/` | DVC-managed data and outputs: gitignored except the `.gitkeep` files, `.dvc` pointers and the `cache: false` metrics JSON |
| `notebooks/` | Jupytext percent-format `.py` notebooks (`01_eda.py`, `02_results.py`) |
| `marimo_notebooks/` | marimo notebooks (`01_exploration.py`) |
| `docs/`, `myst.yml`, `references.bib` | MyST documentation (design, notes, tutorials, API pages, capability index) and its bibliography |
| `docs/kb/results.md` | What the bench measured: tables written from `results/metrics/kb/` between `<!-- table: <scenario> <kind> -->` markers (`pixi run results-tables`), prose by hand |
| `CITATION.cff` | How to cite the project |

The scenarios are plain YAML read whole by a runner, not Hydra configs: nothing in them is swept (decision 2 of the design).

### Boundaries

These hold for every project made from the template:

- **Dependencies point one way: scripts and notebooks → package.** The package never imports a script, Hydra, DVC or a notebook. It takes plain arguments (numbers, paths, arrays), not a `DictConfig`, so it can be tested and reused without a config.
- **Side effects live in scripts.** Reading configs, choosing paths, writing metrics and figures happen in `scripts/`; the package computes. A function that a script and a notebook both need belongs in the package.
- **Data and results never go into git.** They are DVC outputs or `dvc add` pointers; `.gitignore` keeps `data/*` and `results/*` out.
- **No GeoML-stack library is a dependency of the template.** A project that builds on one (gaussx, pyrox, xtremax, …) lists it in `UPSTREAM` in `scripts/capabilities.py` so its API joins the capability index.

## What it is built on

Each tool brings a rule. Breaking one runs fine once on your machine and fails on the next run, the next machine or in CI.

| Tool | Used for | The rule it brings |
|---|---|---|
| **pixi** (`[tool.pixi.*]` in `pyproject.toml`, `pixi.lock`) | The one environment manager and task runner: Python, NumPy, SciPy, xarray, netCDF4, matplotlib, DVC, hydra-core, hydra-zen, OmegaConf (conda-forge first, PyPI second), the dev tools (pytest, ruff, ty, pre-commit) in the default environment, and extra environments `docs`, `jupyterlab`, `marimo` | Everything runs through `pixi run <task>`, locally and in CI; `pixi task list` shows the tasks. A dependency goes into `[tool.pixi.dependencies]` (or a feature) and the lock is regenerated (`pixi lock`, commit `pixi.lock`); one the package imports also goes into `[project] dependencies`, so the package installs on its own. Never `pip install` / `conda install` into an environment by hand, and never run the system Python. |
| **Hydra** + **OmegaConf** (`configs/`, `scripts/train.py`) | Every setting of a run, composed from config groups and overridden on the command line | No hard-coded hyperparameter, seed, split or path in a script; read it from `cfg`. Outputs the pipeline tracks go to fixed project-root paths (`get_original_cwd()`), not into Hydra's run directory. |
| **hydra-zen** (`scripts/train_zen.py`) | Configs generated from Python signatures (`builds`, `make_config`, `ZenStore`) | The structured config is built from the class it configures (`builds(TheClass, populate_full_signature=True)`), so the two cannot drift apart. |
| **DVC** (`dvc.yaml`, `.dvc/`, `.dvcignore`) | Data versioning and the pipeline from raw data to metrics | Every stage declares everything it reads (`deps`, `params`) and everything it writes (`outs`, `metrics`, `plots`); commit `dvc.lock` and `.dvc` pointer files, never the data. |
| **NumPy** / `random` (optionally PyTorch) | Numerics and random draws | Seed once per run, from the config, with the package's seeding helper (`seed_everything(cfg.training.seed)` in the example); in new code prefer an explicit `np.random.default_rng(seed)` passed down. |
| **jupytext** / **marimo** | Notebooks as plain `.py` files | No `.ipynb` is committed (`*.ipynb` is gitignored); notebooks import from the package instead of defining reusable code. |
| **MyST** (`mystmd`, `myst.yml`) | Documentation and the write-up, with citations from `references.bib` | Pages are MyST Markdown listed in the `myst.yml` toc; cite with `[@key]`. |
| **pytest**, **ruff**, **ty** | Tests, lint and format (line length 88), type checks | See "Before every commit". |

## Reuse before you write

Before writing a loader, a model, a training step, a metric or a helper — in the package, a script or a notebook — find out whether it exists:

1. **Search the capability index.** [`docs/api/capabilities.md`](docs/api/capabilities.md) lists every public name in the package, once, with a one-line summary. It is generated (`pixi run capabilities`) and checked by `tests/test_capabilities.py`, so it is current.
2. **Search the scripts and configs**: an entry point may already do it (`scripts/`), and a setting may already exist (`configs/`).
3. **If it is missing, add it to the package** in the subpackage that owns the concept (data loading, models, training, utilities), with a test, not inline in the one script or notebook that needs it today.
4. **One object, one name.** Two modules never export the same name for different things (`tests/test_capabilities.py`); a deliberate exception goes into `ALLOWED_SHARED_NAMES` in `scripts/capabilities.py` with its reason.

| You are about to write… | Use instead |
|---|---|
| A plume, a random field or another truth in a test, a notebook or a runner | `geobench.worlds.referees` (extend it) |
| Simulated radiance, tracks or soundings | `geobench.worlds.observers` |
| A matched filter, a mask, a flux, a plume test or an interpolation in a runner | `geobench.kb.backends.numpy`, or the `geostack` backend for the linked library code |
| Reading the knowledge base's `kb/` or the scenarios | `geobench.kb.knowledge.load` |
| `random.seed(…)`, `np.random.seed(…)` | an explicit `np.random.default_rng(seed)`, with the seed from the scenario |
| A literal tolerance, seed, grid size or noise level in a runner | a key of the scenario in `configs/scenarios/` |
| A shell script that runs the steps in order | a stage in `dvc.yaml`, run with `dvc repro` |
| A loop calling `jupytext` / `nbconvert` to make `.ipynb` files | `scripts/convert_notebooks.py` (`pixi run notebooks-to-ipynb`) |
| `os.path.join`, string paths | `pathlib.Path` |
| A reference typed into a page | an entry in `references.bib`, cited with `[@key]` |

## The contracts

The step-by-step for each is a skill (see "Recipes").

### 1. The package: pure, typed, tested

- Reusable code lives in `src/<package>/`, one concept per subpackage; the public functions and classes have type hints and Google-style docstrings in the `python-style` layout (a one-line summary, the defining equation in Unicode, `Algorithm:` for a method, `Args:` with each name's meaning and symbol, `Returns:`, `Raises:`, `Examples:`) and appear in the capability index.
- Functions take plain arguments (paths as `str | Path`, numbers, arrays) and return values; they do not read configs, environment variables or global state, and do not write files unless that is their job and the path is an argument.
- Randomness comes from a seed or generator the caller passes, or from `seed_everything` called once by the entry point.
- Every public function or class has a test in `tests/`.

### 2. Configs: every setting in `configs/`

- `configs/train.yaml` is the entry config; alternatives are config groups (`configs/model/`, `configs/data/`) chosen with `model=<name>` / `data=<name>` and composed through its `defaults` list.
- A script reads every value from `cfg`; a new hyperparameter is a new key, with its default in the YAML, never a literal in Python.
- A config group option must provide every key the script reads from that group (in the example, `train.py` builds `cfg.model` with `hydra.utils.instantiate`, so every `configs/model/*.yaml` names its class in `_target_` and lists that class's constructor arguments; `tests/test_configs.py` builds every option).
- Sweeps are Hydra multirun (`-m training.lr=0.001,0.01`); a sweep whose jobs write to the same fixed output path overwrites itself, so give each job its own output or use DVC experiments.
- The hydra-zen path (`scripts/train_zen.py`) generates its configs from signatures; keep the two entry points configuring the same objects.

### 3. The pipeline: DVC stages declare everything

- Each stage in `dvc.yaml` has a `cmd` and lists as `deps` the script, the package code it imports and the data it reads; as `params` the config keys it uses (keys that exist in the params file — a Hydra defaults group such as `model` is not a key of `configs/train.yaml`; depend on the group file instead); as `outs` what it writes. An output path must not contain files git tracks: DVC refuses to reproduce such a stage (no `.gitkeep` inside an output directory; the stage's script creates the directory).
- Metrics are flat JSON dicts of scalars (final or summary values) under `results/metrics/`, declared with `cache: false`; per-epoch or per-step values are plots (CSV or JSON) under `results/figures/`; the script writes exactly the paths the stage declares, and notebooks read those shapes.
- Raw data enters with `dvc add` (commit the `.dvc` pointer) and leaves with `dvc push`; `dvc.lock` is committed after `dvc repro`. The template itself ships no `dvc.lock` (it has no data and no remote, so the lock would pin placeholder outputs nobody can pull); commit one after your first `dvc repro`.
- What DVC expects in git must not be gitignored: the `.dvc` pointers and the `cache: false` metrics files (without them in `HEAD`, `dvc metrics diff` has nothing to compare). `git check-ignore -v <path>` shows the rule that hides a file; keep the template's `!data/raw/*.dvc` and `!results/metrics/*.json` exceptions when you change `.gitignore`.

### 4. Results: regenerable from a commit

- A number or figure in the docs or a paper comes from a pipeline output (or a notebook that reads one), never from a one-off session.
- Train / validation / test splits are made once, from config fractions and a seed, before any fitting; statistics used to transform data are fitted on the training split only.

### 5. Notebooks

- `notebooks/*.py` are jupytext percent-format scripts: a YAML header, then `# %%` / `# %% [markdown]` cells. `.ipynb` files are generated locally (`pixi run notebooks-to-ipynb`) and never committed.
- `marimo_notebooks/*.py` are marimo apps (`app = marimo.App(...)`, `@app.cell` functions) with a PEP 723 `# /// script` header listing their dependencies.
- Notebooks import from the package and read pipeline outputs; figures for the docs are saved under `docs/images/<notebook_name>/` and committed with the notebook.
- ruff skips both directories (`exclude` in `pyproject.toml`); CI only checks that `notebooks/*.py` parse.

### 6. Docs and citation

- Pages are MyST Markdown under `docs/`, each listed in the `myst.yml` toc; the bibliography is `references.bib`; `CITATION.cff` says how to cite the project and is validated in CI when it changes.

## What enforces them

| Check | Enforces |
|---|---|
| `tests/kb/test_*_sentence*.py`, `test_applications.py` | Every variant of every scenario behaves as the scenario expects with the NumPy backend; the steps agree with their closed forms |
| `tests/kb/test_*_geostack.py` | The GeoStack backend gives what the NumPy one does (skipped outside the `geostack` environment; CI runs them in it) |
| `tests/kb/conftest.py` | The bench tests skip, with a message, when the `references/geoknowledge` submodule is not checked out |
| `tests/kb/test_costs.py` | The timing helpers; every strategy a cost batch times gives the right answer at its check's size (a library's strategy skips outside the `libraries` environment; CI runs it in it) |
| `tests/kb/test_results_page.py` | The results page's tables are what the committed metrics files give |
| `tests/kb/test_record.py` | Metrics are flat numbers; every scenario has a stage; every committed metrics file has as many variants as expected as it has variants |
| `tests/test_capabilities.py` | `docs/api/capabilities.md` is current; no name bound to two objects |
| `tests/test_review_guidelines.py` | Copilot's review instructions carry the current "Review guidelines" of this file |
| ruff (`pixi run lint`), ty (`pixi run typecheck`) | Lint (`E F I UP B SIM RUF`) and types on `src/` |
| `.pre-commit-config.yaml` (`pixi run precommit`) | ruff, ruff-format, whitespace, YAML / JSON syntax, files over 5 MB |
| `notebooks.yml` | `notebooks/*.py` parse; warns on committed `.ipynb` |
| `dvc-check.yml` | `dvc status` and `dvc dag` run on PRs touching the pipeline |
| `experiment-report.yml` | A PR comment with `dvc metrics diff`, `dvc params diff`, `dvc status` |
| `reproducibility.yml` | The whole pipeline (`dvc repro`) weekly and on demand |
| `citation.yml` | `CITATION.cff` validates |
| `conventional-commits.yml` | PR titles are Conventional Commits with a lowercase subject |

The runners' scenario-level tests take minutes, so they are marked `slow` ("Test tiers"). The GeoStack backend's libraries (plumax and the stack under it) are only in the `geostack` environment, installed from git at the commits the pinned geostack holds (the `dependency-overrides` in `pyproject.toml`; `tests/kb/test_record.py` checks them); CI's `geostack` job runs `tests/kb/test_*_geostack.py` there.

## Recipes

Step-by-step recipes for the common jobs live as plain Markdown in `.claude/skills/<name>/SKILL.md` (Claude Code loads them automatically; any agent can read and follow them), and two read-only review checklists in `.claude/agents/`:

| Job | Recipe |
|---|---|
| Turn a fresh copy of the template into your project | `adopt-template` |
| Add an experiment: a config, a DVC stage, metrics, a sweep | `add-experiment` |
| Add a dataset: DVC-tracked raw data, a loader, a data config, splits | `add-dataset` |
| Add a model: a class, a config-group option, the training wiring | `add-model` |
| Add or update a jupytext or marimo notebook | `add-notebook` |
| Reproduce the results, or debug a pipeline that does not reproduce | `reproduce-results` |
| Write up methods and results in the MyST docs, cite, update `CITATION.cff` | `write-up-results` |
| Verify before a PR | `pre-pr-check` |
| Review a change | `geobench-review` (+ the read-only `.claude/agents/reuse-reviewer.md` and `reproducibility-reviewer.md`); every reviewer also reads "Review guidelines" below |
| Write a squash commit message | `squash-commit` |
| Link GitHub issues | `link-gh-issues` (templates in `.github/ISSUE_TEMPLATE/`; `pixi run gh-labels`, `gh-sub`, `gh-block`, `gh-show`) |

A research project is not a library other projects build on, so the template ships no downstream plugin or `llms.txt`; the skills above are for work inside the project.

## Working in the repo

pixi is the one environment manager and task runner. Its manifest is the `[tool.pixi.*]` tables in `pyproject.toml`, and `pixi.lock` is the lockfile of record.

```bash
pixi install                          # the default environment (-e <env> for another)
pixi run install-hooks                # pre-commit hooks, once per clone
pixi task list                        # every task with its description
pixi run test                         # pytest -v with coverage (what CI runs)
pixi run test-fast                    # the tests that are not slow, without coverage
pixi run lint                         # ruff check .   (entire repo; what CI runs)
pixi run format                       # ruff format . && ruff check --fix .
pixi run format-check                 # ruff format --check .
pixi run typecheck                    # ty check src/  (what CI runs)
pixi run check                        # lint + format-check + typecheck + test
pixi run precommit                    # pre-commit on every file
pixi run capabilities                 # regenerate docs/api/capabilities.md
pixi run preprocess                   # also: train, train-zen, evaluate
pixi run train training.lr=0.01 model=baseline   # Hydra overrides
pixi run dvc repro                    # the whole pipeline (dvc repro <stage>: one stage + upstream)
pixi run dvc status                   # what changed since dvc.lock
pixi run dvc dag                      # the stage graph
pixi run dvc add data/raw/<file>      # track a raw file (commit the .dvc pointer)
pixi run dvc push                     # upload data (dvc pull downloads); needs a remote
pixi run dvc metrics diff             # compare metrics with the last commit
pixi run notebooks-to-ipynb           # notebooks/*.py → .ipynb (local only)
pixi run -e docs docs-build           # myst build --html into _build/html (what pages.yml runs)
pixi run -e docs docs-serve           # myst start (live preview)
pixi run -e jupyterlab lab
pixi run -e marimo marimo-edit
```

Extra arguments after a task name go to its command (`pixi run test-fast tests/test_models.py -k baseline`); the GitHub tasks take positional arguments (`pixi run gh-sub 7 "42 43 44"`, `pixi run gh-block 44 43`).

`[tool.pixi.dependencies]` pins `python` below 3.14: Hydra 1.3 does not run on Python 3.14 (`ValueError: badly formed help string` from argparse). Lift the pin (and re-lock) only once the Hydra release in `pixi.lock` supports it.

Run one test with `pixi run pytest tests/test_models.py::test_baseline_model_init -v -o addopts=`.

### Test tiers

- One marker, `slow`: a test over 5 s, here a whole scenario run through the plan selection chose. CI ("CI", `ci.yml`) leaves the slow tests out on a pull request, runs every test on Ubuntu on a push to `main`, and adds macOS once a week. A failure on `main` or in the weekly run files a `ci-failure` issue that the next passing run of the same kind closes. Before merging a change to a runner, a backend, a world or a scenario, run the slow tests of what you changed (`pixi run pytest -m slow tests/kb/test_<name>.py -o addopts=`), or all of them in CI with `gh workflow run ci.yml --ref <branch>`. The test job uploads `coverage.xml` and gates nothing on it.
- `filterwarnings = ["error", "ignore::DeprecationWarning"]` turns any other warning into a failure; `xfail_strict = true`.
- Keep tests fast and offline. A test that needs data, a network or minutes of compute gets a marker: `slow` when it is compute, else a new one registered under `markers` in `[tool.pytest.ini_options]`.
- The pipeline itself is checked by `reproducibility.yml` (`dvc repro`), not by pytest.

### Tests that assert on random draws

- **Incidental randomness** (any draw would do): a fixed seed (`np.random.default_rng(0)`, `seed_everything(0)`).
- **Behaviour under test** (a sampler, a stochastic training step): bound the statistic by its own sampling distribution (a number of standard errors), not a tolerance tuned on one draw, and say in a comment where the bound came from.

### Before every commit

All of these must pass, from the repo root:

1. `pixi run check`: lint (the **entire** repo, including `tests/` and `scripts/`; notebooks are excluded by the ruff config), format check, types and the tests, with zero failures. `pixi run test-fast` is the quick loop while you work.
2. After changing a public name in the package: `pixi run capabilities`.
3. After changing `dvc.yaml`, a stage's script or its configs: `pixi run dvc status` and `pixi run dvc dag`, and `pixi run dvc repro` for the stages you touched (commit `dvc.lock`).
4. After changing a dependency: `pixi lock` and commit `pixi.lock`.
5. After changing `docs/`, `myst.yml` or `references.bib`: `pixi run -e docs docs-build`.

## Coding principles

1. **Think before coding.** State assumptions; if a request has several readings, name them instead of picking one silently; if something is unclear, stop and ask; push back when a simpler approach exists.
2. **Simplicity first.** The minimum code that solves the problem: no speculative features, no single-use abstractions, no configurability nobody asked for, no error handling for impossible cases.
3. **Surgical changes.** Touch only what the task needs; match the existing style; don't refactor or add docstrings to code you didn't change; remove only what your change made unused, and mention (don't delete) unrelated dead code.
4. **Goal-driven.** Turn the task into a check (a failing test, a reproduced bug, a metric to match) and loop until it passes; for multi-step work state the plan with a check per step.

These are the `karpathy-coding-principles` skill in four lines.

## House style

### Python

`python-style` is the house style. Its general rules hold for the package, the scripts and the notebooks:

- Python 3.12+, `from __future__ import annotations` in every module, type hints on every public function, `X | None` over `Optional`, `pathlib.Path` for filesystem work, specific exceptions with `raise … from …`, ruff with line length 88.
- Every module opens with a docstring saying what it holds, in one or two sentences.
- Docstrings follow the layout in contract 1 above; `Examples:` gives two or three cases (typical, edge, composition), and `References:` names the paper (a `references.bib` key) when one defines the method.
- Comments go above the line, never beside it. A mathematical line has its Unicode equation above it (`# ŷ = W x + b`), a long function is split into stages with step headers (`# --- whiten ---`), and every other comment says why, not what.
- Names are descriptive (`posterior_precision`, not `Lam`); the symbol lives only in the equation comment.
- One operation per line, no nested calls that hide an intermediate result.
- One package base error; subclasses are named by what failed.
- Extract only real duplicates (code that must change together); code that merely looks alike stays separate.
- Configs: objects round-trip through `get_config()` / `from_config()` where they are configured, and Hydra / hydra-zen builds the run configs on top (contract 2).

Its JAX/Equinox rules apply when the project uses JAX: logic under `src/<package>/_src/` with public modules that only re-export, jaxtyping with the shared dim vocabulary, einx instead of `axis=` / `.T` / `reshape` / `[:, None]`, lineax for solves, arrays in `eqx.Module`s with `__check_init__` and `eqx.error_if`, `key` keyword-only and last, no silent dtype casts, and the four tests per public forward function (closed-form oracle, hypothesis properties, gradient check, transform invariance).

**CLIs and scripts** use `cyclopts` for arguments and `loguru` for output; never argparse, click, typer, progress `print`s or stdlib `logging`. Hydra entry points (`scripts/train.py`, `train_zen.py`) keep Hydra's own command line. `scripts/capabilities.py` and `scripts/convert_notebooks.py` still use `argparse`; move them over when you next change them, adding `cyclopts` and `loguru` to `[tool.pixi.feature.dev.dependencies]` (or to `[tool.pixi.dependencies]` if a pipeline stage needs them).

### Maths notation

Maths follows `eman-style-math` in every format: the letter says what kind of object a symbol is, the subscript says which variable it belongs to, and every symbol is defined, with its shape, before it is used.

- **Code, comments and docstrings:** Unicode only (x̄, σ², Σ⁻¹, ∑, 𝔼, ⊙), never `$…$`; identifiers stay ASCII.
- **MyST pages and notebook markdown:** `$…$` and `$$…$$` with the kind-named macros (`\vect{x}`, `\gvect{\mu}`, `\mat{K}`, `\gmat{\Sigma}`), installed in the `math:` block of `myst.yml`; regenerate it with the skill's `scripts/emit_macros.py myst` when the macros change.
- **GitHub issues and PRs:** expand the macros first (`scripts/expand_macros.py`), display maths in a `math` fence.
- **Everywhere:** each `$…$` expression on one source line; no spacing or sizing macros (`\,`, `\;`, `\quad`, `\qquad`, `\big`, `\tfrac`, `\boxed`, `\cdots`, `\operatorname`). Check a page with `pixi exec --spec python --spec cyclopts --spec loguru --spec pyyaml python ~/.claude/skills/eman-style-math/scripts/check_math.py <file> --target myst` (the skill's scripts need those three packages, which the project environments do not install).

### Prose and diagrams

- Markdown prose is never hard-wrapped: one line per paragraph or list item in docs, skills and agent instructions; issue bodies follow `report` (one sentence per line); PR text, one line per paragraph. Don't rewrap untouched text in a file you edit.
- Write-ups (methods, results, notes, the README) are in the maintainer's voice: `eman-prose-tech`, the academic register for methods and results pages and the notes register for `docs/notes/`. Plain words, "we", parentheses rather than em dashes; never invent a result, a citation or a number.
- A derivation in the docs follows `derivation` with its `derivation-myst` target (TL;DR, numbered assumptions, prose before and after each step, units and numbers checks).
- Pseudocode in design notes, issues and the README follows `code-sketch`: a shapes header, the equation above each line, an aligned shape column and a status marker (`today (geobench)`, `proposed (X)`, `user`) on every call into the stack.
- Never draw ASCII box-and-arrow diagrams; use Mermaid (MyST renders it). Directory trees stay plain text.

## Personal skills

The maintainer's skills live in [jejagents](https://github.com/jejjohnson/jejagents) and install into `~/.claude/skills/` with its `install.sh`. Use them when they are installed; the sections above carry what an agent without them needs. Where a skill and this file disagree, this file wins.

| Job | Skill |
|---|---|
| Write, review or refactor Python (package, scripts, notebooks) | `python-style` |
| Maths in docstrings, MyST pages, notebooks, issues or PRs | `eman-style-math` |
| Pseudocode in a design note, issue or README | `code-sketch` |
| Methods, results and notes in the maintainer's voice | `eman-prose-tech` (with `write-up-results` here) |
| A derivation walkthrough in the docs | `derivation`, then `derivation-myst` |
| A learning explainer page | `explainer` |
| Write up a research, feature, bug, design, epic or chore report | `report`, then file it with `gh-issue` |
| File or link issues in another of the maintainer's repos | `gh-issue` (in this repo, `link-gh-issues` follows it) |
| General coding discipline | `karpathy-coding-principles` ("Coding principles" above) |

## Review guidelines

Every reviewer reads this section: the geostack plugin's `review` skill and its seven reviewers, this repository's own reviewers in `.claude/agents/`, Codex, and GitHub Copilot, which gets a copy in `.github/instructions/code-review.instructions.md` (`pixi run review-guidelines` writes it; a test fails when it is stale). When a review misses something that a later review or a person catches, add it here with the PR linked.

### Stack-wide checks

The same in every repository of the stack; the plugin's reviewers hold the full checklists.

- Reuse: nothing the diff adds re-implements a name in this repository, its dependencies or a lower layer of the stack.
- Behaviour: no caller gets a different result unless the PR says so; edge cases (empty, length one, `None`, batch shapes, dtypes, `jit` / `vmap` / `grad`) are handled.
- Numerics: the code matches its maths term by term, uses the stable forms (`logsumexp`, `log1p`, solves over inverses), and keeps gradients finite.
- Tests: each new name, branch and error has a test that would fail on a wrong answer, checked against a known value, and light enough for every push.
- Docs: docstrings, comments and pages say what the code does, in the `style-python` and `style-math` styles, and the PR body's claims are true of the diff.
- Style: names, typing, module layout, errors and JAX idioms match the neighbouring code; nothing a linter already reports.
- API and boundaries: a removed or renamed public name is marked breaking; imports point down the stack; every import is declared.

### Research checks

The same in every project made from the research template; `.claude/agents/reproducibility-reviewer.md` holds the full checklist.

- Settings: every value a script uses comes from `cfg`, with its default in `configs/`; no literal hyperparameter in Python.
- Seeds and splits: randomness comes from a seed the caller passes; splits are made once, before any fitting, and nothing fitted sees the test split.
- Pipeline: a changed stage lists in `dvc.yaml` every script, module, config key and input it reads and every path it writes.
- Results: a number or figure in the docs or the PR body comes from a pipeline output or a notebook that reads one, and the PR says which.

### Commands a reviewer may run

- `pixi run check` runs lint, format, types and the tests; a single file runs with `pixi run pytest tests/test_<module>.py -o addopts=`, and `pixi run dvc status` shows which stages a change leaves stale.

### Conventions no linter sees

- A runner reads every number it uses from the scenario or from the knowledge base's entries (the plan, the clause's unit factor, a strategy's declared error), never a literal, so a scenario file and the submodule commit say what was run.

### Known traps

- A DVC stage whose output directory holds a git-tracked file (a `.gitkeep`) cannot be reproduced; the stage's script creates the directory instead.
- Each cost stage depends on its environment's `configs/costs/packages_<environment>.json`, not on `pixi.lock` or the other environment's file: a cost batch reruns only when a package of its own environment moves, since every rerun adds the machine's noise to the files the knowledge base fits (geoknowledge pools the runs it has mirrored). Moving the geoknowledge pin reruns the scenarios, not the batches.
- `references/geoknowledge` and `references/geostack` are submodules: a change to the knowledge base reaches the bench only when geoknowledge's commit is moved, and a change to a GeoStack library only when geostack's is. Each move belongs in its own commit, with the same commit in `configs/knowledge_base.yaml` (and, for geoknowledge, in the `geoknowledge` line of `[project] dependencies`). DVC does not hash folders inside a submodule reliably, so the stages depend on that file and not on the submodules. When geostack's commit moves, the git sources of the GeoStack libraries in `dependency-overrides` move with it: each is the commit the new geostack holds for that submodule (`test_the_stack_sources_are_the_commits_the_pinned_geostack_holds` names each one that is not), then `pixi lock`. pixi installs `geoknowledge` from the submodule as a copy, not editable, so a local environment keeps the old knowledge base until `pixi reinstall geoknowledge` and `pixi reinstall -e geostack geoknowledge`; CI builds fresh environments and is not affected.

### Do not flag

- Lint in `notebooks/` and `marimo_notebooks/`: ruff skips them on purpose, and CI only checks that the jupytext notebooks parse.

## Git, commits and pull requests

- **Never** push to or merge into `main` / `master` unless explicitly told to ("push to main", "merge to main"). Work on a feature branch and commit locally; never run `git push` unless asked. "Merge the branch" means push the feature branch, not merge into `main`. Confirm before any action that affects a shared branch.
- Commit messages and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/) (`<type>[optional scope]: <description>`) with a lowercase subject; `conventional-commits.yml` validates PR titles. Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`. Breaking changes use `!` and a `BREAKING CHANGE:` footer.
- **No AI attribution.** No `Co-Authored-By:` trailer for an AI on any commit and no "Generated with …" line in a PR description, unless the maintainer asks for one; keep human co-authors' trailers.
- **PR descriptions are for a human who did not watch the work:** why first, a small before/after table (for an experiment, the metrics before and after), what stays the same, one or two bullets on how it was tested. Label behaviour as "Today (bug): …" and "After this PR: …". Link review comments rather than naming reviewers.
- Write one `Closes #N` line per issue.
- Releases are cut by release-please (`release-please-config.json`: one Python package at `.`, tags `<package-name>-vX.Y.Z`, the version bumped in `pyproject.toml`); don't bump versions by hand. A release is a natural point to archive results (Zenodo DOI, `CITATION.cff`).
- **Never replace or remove an existing PR title or description.** An agent called for a small follow-up tends to write a fresh description scoped to its own work and silently discard the rest: read the existing description first, treat it as the base, and only append checklist items or update their status.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md); issues follow the label taxonomy and epic model in [`CONTRIBUTING.md`](CONTRIBUTING.md) (`pixi run gh-labels`, `gh-sub`, `gh-block`, `gh-show`).

### Pull Request Review Comments

Fix a review comment in code, push the fix to the PR branch, then resolve its thread; don't post a reply comment. Don't resolve threads you didn't address.

```bash
# 1. List the review threads and their IDs
gh api graphql -f query='
  query($owner: String!, $repo: String!, $pr: Int!) {
    repository(owner: $owner, name: $repo) {
      pullRequest(number: $pr) {
        reviewThreads(first: 100) {
          nodes { id isResolved comments(first: 1) { nodes { body path line } } }
        }
      }
    }
  }' -f owner=OWNER -f repo=REPO -F pr=PR_NUMBER

# 2. Resolve an addressed thread
gh api graphql -f query='mutation($threadId: ID!) {
  resolveReviewThread(input: {threadId: $threadId}) { thread { isResolved } } }' \
  -f threadId=THREAD_ID
```

GraphQL is blocked in Claude sessions; there, and whenever the `gh` CLI is unavailable, use the GitHub MCP tools for the same operations (they can resolve review threads).

## Documentation

MyST Markdown built by the `mystmd` CLI from `myst.yml` at the repo root (book theme); `pages.yml` builds it (`pixi run -e docs docs-build`) and deploys `_build/html` to GitHub Pages on every push to `main`. No workflow builds the docs on a pull request, so run `pixi run -e docs docs-build` yourself.

- **Pages** live under `docs/` (`notes/` for background and methods, `tutorials/`, `api/`), each listed in the `toc` of `myst.yml`; a page that is not in the toc is not built into the site.
- **Citations**: add the BibTeX entry to `references.bib` and cite it with `[@key]` (or `{cite:t}` / `{cite:p}`).
- **Figures** from notebooks go to `docs/images/<notebook_name>/`, committed together with the notebook that makes them.
- **Notebooks** are not rendered into the site; the docs show their saved figures.
- **API pages**: `docs/api/capabilities.md` is generated (`pixi run capabilities`); `docs/api/reference.md` is hand-written.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never committed); track work in GitHub issues (`docs/templates/wave-backlog.md` drafts a whole wave of them).
