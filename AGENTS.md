# AGENTS.md

Standing instructions for every coding agent working in this repository (Claude Code, Copilot, Codex, …). `CLAUDE.md` and `.github/copilot-instructions.md` point here. Rules that matter only for some files are in `.claude/rules/`: see "Rules by path".

## What this repo is

A reproducible benchmark: scenarios with a known truth, runners that put a method to them and score it, and the results each run writes. An installable Python package holds the reusable code, thin scripts run it, a DVC pipeline ties the code, the scenarios and the results together, and MyST docs write it up. The package is the project's library of primitives: a referee, an observer or a backend step written once there is reused by every runner, and anything a script or a notebook needs twice moves into it.

Its first bench runs the plans that the GeoStack knowledge base ([geoknowledge](https://github.com/jejjohnson/geoknowledge), `kb/`) selects, so it reads that knowledge base from the `references/geoknowledge` submodule, and runs the GeoStack libraries at the commits the `references/geostack` submodule pins. What geobench is and how it is organised is [`docs/design/structure.md`](docs/design/structure.md) (a bench for methods, with the knowledge base as its first user); where results live is [`docs/design/bench_results.md`](docs/design/bench_results.md).

| Path | Owns |
|---|---|
| `src/geobench/core/` | What a run writes (`record`), what a call costs (`timing`) and whether a run fits a budget (`budget`), whatever the bench measures |
| `src/geobench/worlds/` | The truth of a scenario (`referees/`) and what an instrument sees of it (`observers/`) |
| `src/geobench/scores/` | What a saved forecast looked like (`fronts`) and which rule turns scores into a verdict (`rules`) |
| `src/geobench/figures/` | Light figures: HTML pages that hold their own data (`interactive`), PNGs in 256 colours (`compact`), and the standard plots (`standard/`) |
| `src/geobench/tutorials/` | What the tutorial reports share: their settings, the pages of their figures, and small numerics in NumPy |
| `src/geobench/kb/` | The knowledge base's code: `knowledge.py` reads it, `runners/` puts its plans to a scenario and scores them, `backends/` runs the steps |
| `configs/scenarios/`, `configs/costs/` | The scenarios and the cost batches, as plain YAML |
| `reports/`, `configs/reports/` | The tutorial reports, a folder and a DVC pipeline each, and the settings of their scripts, a file per report ([`reports/README.md`](reports/README.md)) |
| `references/geoknowledge/`, `references/geostack/` | The knowledge base and the GeoStack libraries' commits, as pinned shallow submodules |
| `scripts/`, `dvc.yaml` | The entry points, and the pipeline that runs them: a stage per scenario and per batch |
| `results/metrics/kb/` | The committed metrics, one JSON per scenario, which geoknowledge copies as its evidence |
| `configs/scores/`, `results/metrics/diagnostics/` | Which diagnostics a scenario's saved maps are scored with, and the scores; geoknowledge does not copy them |
| `results/metrics/mapping/` | The scores of the sea level maps made from real altimeters, with the task and the commits of each run |
| `results/metrics/run_costs/` | What each scenario took to run, and the speed of the machine that timed it, which `pixi run budget` predicts from |
| `configs/browser/`, `docs/apps/` | The apps in the docs: the browser of problems, datasets, models, benches and results, whose pages are records in `configs/browser/`. New data and plots go into them in the change that adds them |
| `docs/` | The site; `docs/kb/results.md` says what the bench measured |

### Boundaries

- **Dependencies point one way: scripts and notebooks → package.** The package never imports a script, DVC or a notebook, and takes plain arguments (numbers, paths, arrays, a scenario's dict).
- **Side effects live in scripts.** Choosing paths and writing metrics and figures happen in `scripts/`, through `geobench.core.record`; the package computes. A function that a script and a notebook both need belongs in the package.
- **`core` and `worlds` know nothing of the knowledge base.** Only `kb/` imports `geokb`, and only `kb/knowledge.py` reads the knowledge base's files.
- **Library code stays behind a backend.** The GeoStack libraries are imported only in `kb/backends/geostack/`, and scikit-learn, statsmodels, NumPyro, Optax and Dask only in `kb/backends/libraries/`, since only the `geostack` and `libraries` environments have them. One exception: `scores/` may import diagnostix, and no other GeoStack library, so that a diagnostic is not written twice. It never becomes a dependency of a runner.
- **Data and results never go into git**, except the `cache: false` metrics JSON under `results/metrics/kb/`, `results/metrics/browser/`, `results/metrics/diagnostics/`, `results/metrics/mapping/` and `results/metrics/run_costs/`: they are DVC outputs or `dvc add` pointers.

## Rules by path

Claude Code loads a rule file when it opens a matching file. With any other agent, read the file before you change anything on its paths.

| Before you change… | Read | It holds |
|---|---|---|
| `configs/**`, `dvc.yaml`, `dvc.lock`, `scripts/**`, `reports/**`, `data/**`, `results/**`, `references/**`, `docs/kb/**` | [`.claude/rules/bench.md`](.claude/rules/bench.md) | Where things are, Scenarios and batches, Stages, Results |
| `src/**`, `scripts/**` | [`.claude/rules/code.md`](.claude/rules/code.md) | Module map, The package, Reuse before you write, Python |
| `configs/browser/**`, `docs/apps/**`, and whatever adds a record, a scenario, a report or a plot | [`.claude/rules/browser.md`](.claude/rules/browser.md) | The rule on new data and plots, Where things are, Records |
| `tests/**` | [`.claude/rules/tests.md`](.claude/rules/tests.md) | Test tiers, Tests that assert on random draws, What enforces the rules |
| `docs/**`, `notebooks/**`, `marimo_notebooks/**`, `myst.yml`, `references.bib`, `CITATION.cff`, `README.md` | [`.claude/rules/docs.md`](.claude/rules/docs.md) | Building the site, Notebooks, Prose and diagrams, Maths notation |

## Reuse before you write

Before you write a referee, an observer, a step, a score or a helper, find out whether it exists:

1. **Search the capability index.** [`docs/api/capabilities.md`](docs/api/capabilities.md) lists every public name in the package, once, with a one-line summary. It is generated (`pixi run capabilities`) and checked by `tests/test_capabilities.py`, so it is current.
2. **Search the scripts and configs**: an entry point may already do it (`scripts/`), and a setting may already exist (`configs/`).
3. **If it is missing, add it to the package** in the subpackage that owns the concept (`core`, `worlds` or `kb`), with a test, not inline in the one script or notebook that needs it today.
4. **One object, one name.** Two modules never export the same name for different things (`tests/test_capabilities.py`); a deliberate exception goes into `ALLOWED_SHARED_NAMES` in `scripts/capabilities.py` with its reason.

The table of what to use instead of the usual hand-written code is in [`.claude/rules/code.md`](.claude/rules/code.md).

## Recipes

A method or a claim is tried on tiny real data before anything large is built on it: the protocol is [`docs/toy/protocol.md`](docs/toy/protocol.md), and its recipe is `add-toy-test`.

The step-by-step recipes for the common jobs are the skills in `.claude/skills/<name>/SKILL.md`, plain Markdown that any agent can follow; the read-only reviewers are in `.claude/agents/`. The maintainer's personal skills ([jejagents](https://github.com/jejjohnson/jejagents)) carry the house style in full; where one disagrees with a rule here, the rule wins.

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
pixi run bench <scenario>             # one scenario by hand
pixi run costs <batch>                # one cost batch by hand
pixi run budget --seconds 60          # which benches fit a budget here (runs none)
pixi run results-tables               # the tables of docs/kb/results.md
pixi run dvc repro                    # the whole pipeline (dvc repro <stage>: one stage + upstream)
pixi run dvc status                   # what changed since dvc.lock
pixi run dvc dag                      # the stage graph
pixi run dvc add data/raw/<file>      # track a raw file (commit the .dvc pointer)
pixi run data-push                    # upload data (data-pull downloads); needs the AZURE_STORAGE_* variables (.env.example)
pixi run dvc metrics diff             # compare metrics with the last commit
pixi run notebooks-to-ipynb           # notebooks/*.py → .ipynb (local only)
pixi run docs                         # myst build --html into _build/html (what pages.yml runs)
pixi run -e docs docs-serve           # myst start (live preview)
pixi run -e jupyterlab lab
pixi run -e marimo marimo-edit
```

Extra arguments after a task name go to its command (`pixi run test-fast tests/kb/test_record.py -k stage`); the GitHub tasks take positional arguments (`pixi run gh-sub 7 "42 43 44"`, `pixi run gh-block 44 43`).

The `geostack` environment holds the GeoStack libraries and `libraries` the packages the knowledge base states strategies with (`pixi run -e <env> …`). `pip install` nothing by hand: a dependency goes into `[tool.pixi.dependencies]` (and `[project] dependencies` when the package imports it) and the lock is regenerated.

Run one test with `pixi run pytest tests/kb/test_record.py::test_every_scenario_has_a_stage -v -o addopts=`. The knowledge-base tests skip until `git submodule update --init references/geoknowledge` has run.

### Before every commit

While you work, run the tests of what you changed, once. Before the pull request, run the checks below once, from the repo root, and fix every failure. While you fix one, re-run only what failed; do not repeat a check that passed on the same files. For a bug that is hard to reproduce or a risky change, check as much as you need to.

1. `pixi run check`: lint (the **entire** repo, including `tests/` and `scripts/`; notebooks are excluded by the ruff config), format check, types and the tests, with zero failures. `pixi run test-fast` leaves out the slow tests; run those of a runner, a backend, a world or a scenario you changed.
2. After changing a public name in the package: `pixi run capabilities`.
3. After changing `dvc.yaml`, a stage's script or its scenarios: `pixi run dvc status` and `pixi run dvc dag`, and `pixi run dvc repro` for the stages you touched (commit `dvc.lock`).
4. After changing a dependency: `pixi lock` and commit `pixi.lock`.
5. After changing `docs/`, `myst.yml` or `references.bib`: `pixi run docs`.

If a check cannot run where you are, say which one and leave it to CI.

## How to work

- State your assumptions. If a request has several readings, name them; if something is unclear, stop and ask; say so when a simpler approach exists.
- Do what was asked, with the least code that solves it, in the style of the file you are in. If you notice other work worth doing, list it at the end and leave it alone.
- A bug fix or a feature comes with the test that would have caught it.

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

`.claude/agents/reproducibility-reviewer.md` holds the full checklist.

- Settings: every value a run uses comes from its scenario or cost batch in `configs/`, or from the knowledge base's entries; no literal in Python.
- Seeds and the truth: randomness comes from a generator the caller passes, seeded from the scenario; a plan sees only what the scenario lists in `visible_to_solver`.
- Pipeline: a changed stage lists in `dvc.yaml` every script, module, config key and input it reads and every path it writes.
- Apps: a change that adds data (a record, a scenario, a report, a variant or a method) or a plot also puts it into the apps of the docs, with its record in `configs/browser/` and its interactive plot in `docs/apps/`. A miss is a High finding, and so is a new line in `configs/browser/not_shown.yaml`, which only shrinks. The table in `.claude/rules/browser.md` says what goes where. The page of a bench has the plots that `configs/browser/plots.yaml` lists for its problem; a `none` needs a reason that is true.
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
- After you fix a review comment, resolve its thread. Fix it in code and push the fix first; do not post a reply. Don't resolve threads you didn't address. Where GraphQL is refused (Claude's cloud sessions), use the GitHub tools the session offers for review threads.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never committed); track work in GitHub issues (`docs/templates/wave-backlog.md` drafts a whole wave of them).
