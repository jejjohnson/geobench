---
applyTo: "**"
---

# Code Review Instructions

When performing code review, use `/CODE_REVIEW.md` as the source of truth for:

- The review checklist (reuse and where code lives, scenarios and cost batches, the DVC pipeline, reproducibility, notebooks / docs / citation, tests, Python / dependencies / security)
- The research-specific checks (settings and seed from the scenario)
- Output format and priority levels
- Suggestion type emojis and review tone

Key principles:
- Read "Boundaries" and "Reuse before you write" in `/AGENTS.md`, and the `/.claude/rules/` files for what the change touches, first; the review procedure is `.claude/skills/geobench-review/SKILL.md`, with the checklists in `.claude/agents/reuse-reviewer.md` and `.claude/agents/reproducibility-reviewer.md`.
- Sacrifice *cleverness* for *clarity*. Sacrifice *brevity* for *explicitness*.
- Don't worry about formatting — CI (ruff format, pre-commit) handles that automatically.
- Be **constructive** and **specific**. Acknowledge good patterns with 👍.
- Every suggestion must include a concrete alternative, not just criticism.

<!-- review-guidelines:start (copied from AGENTS.md by scripts/review_guidelines.py; edit it there) -->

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

<!-- review-guidelines:end -->
