# Copilot Instructions

Read [`AGENTS.md`](../AGENTS.md) at the repository root first: it is the single source of truth for every coding agent working here (the layout, the boundaries, "reuse before you write", commands, the checks before a pull request, git and PR rules). Rules that matter only for some files are in `.claude/rules/`; `AGENTS.md` has the table of which file to read before you change what.

The essentials, in case you only read this file:

- geobench is a benchmark: scenarios with a known truth (`configs/scenarios/`), runners that put a method to them and score it (`src/geobench/`), and the metrics each run writes (`results/metrics/kb/`).
- Reusable code lives in the package; `scripts/` are thin entry points; notebooks import from the package. Search [`docs/api/capabilities.md`](../docs/api/capabilities.md) before writing a referee, an observer, a step or a helper.
- Every number a run uses lives in its scenario or cost batch under `configs/`, or in the knowledge base's entries, never as a literal in Python.
- Data and results are DVC-managed, never committed to git except the metrics JSON; every `dvc.yaml` stage declares its `deps`, `metrics` and `plots`; commit `dvc.lock`.
- Notebooks are jupytext percent-format `.py` files in `notebooks/` and marimo apps in `marimo_notebooks/`; no `.ipynb` is committed.
- One environment manager: pixi (the `[tool.pixi.*]` tables in `pyproject.toml`). Run everything through `pixi run <task>`, the same commands CI runs. Never `pip install` or `conda install` by hand.
- House style (`.claude/rules/code.md` and `docs.md`): the maintainer's `python-style` for Python (comments above the line, a Unicode equation above each mathematical line, descriptive names), `eman-style-math` for maths (Unicode in code and docstrings, macros in MyST pages), `eman-prose-tech` for write-ups, `cyclopts` and `loguru` for scripts, Markdown never hard-wrapped, Mermaid rather than ASCII diagrams.
- No AI attribution: no `Co-Authored-By:` trailer for an AI and no "Generated with …" line, unless asked. PR descriptions open with why, then a small before/after table; one `Closes #N` line per issue.
- Propose a test with every feature or fix (write it first, then make it pass), and a concrete change with every review suggestion.
- Before the pull request, from the repo root: `pixi run check` (lint, format check, types, tests); `pixi run capabilities` after a public API change.
- Step-by-step recipes (add a scenario or cost batch, add a notebook, reproduce results, write them up; pre-PR check; review) are plain Markdown in `.claude/skills/<name>/SKILL.md`, and the two review checklists (`reuse-reviewer`, `reproducibility-reviewer`) in `.claude/agents/`; follow them as written.
- Path-scoped standards live in `.github/instructions/`; code review follows [`CODE_REVIEW.md`](../CODE_REVIEW.md).
