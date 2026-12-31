---
name: geobench-review
description: Review a change or pull request in this research project against its own rules — CODE_REVIEW.md, the rules in AGENTS.md and .claude/rules/, reuse of the package instead of code in scripts and notebooks, and reproducibility. Use when asked to review a diff, branch or PR in this repo.
---

# Review a change

1. **Get the diff** as `CODE_REVIEW.md` describes, or from the PR. Note what it touches: the package, scenarios and cost batches, scripts, `dvc.yaml`, notebooks, docs, dependencies.
2. **Reuse** — run the `reuse-reviewer` subagent on the diff: a referee, an observer, a step or a score re-implemented in a runner, a script or a notebook.
3. **Reproducibility** — run the `reproducibility-reviewer` subagent in parallel with step 2: seeds, hard-coded settings, incomplete DVC stages, a plan that sees the truth, metrics written where nothing reads them, paths, results that cannot be regenerated, and new data or plots that the apps in the docs do not show.
4. **Contracts** — for each area touched, its file in `.claude/rules/`: the package takes plain arguments and has tests; every setting in `configs/`; stages declare what they read and write; numbers in the docs come from pipeline outputs; new data and plots are in the apps (`browser.md`); notebooks are `.py`, import from the package and save the figures the docs use.
5. **Checklist** — the rest of `CODE_REVIEW.md`, skipping what ruff, ty or the tests already enforce.
6. **House style** — the `python-style` review checklist if the skill is installed, otherwise "Python" in `.claude/rules/code.md`: docstring layout with a Unicode equation, comments above the line with the equation above each mathematical line, descriptive names, maths in the `eman-style-math` notation, `cyclopts` and `loguru` in new scripts, write-ups in the maintainer's voice with every number from the pipeline.
7. **Verify claims** — for anything you flag as a bug, run it: the test, `pixi run dvc status` / `dvc repro <stage>`, the notebook top to bottom.

Report in the format `CODE_REVIEW.md` gives (overview, suggestions with priority, file, lines and a concrete change, summary).
