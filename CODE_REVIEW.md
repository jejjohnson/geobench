# Code Review Agent Instructions

Standing instructions for **all** agents performing code reviews on this repository. This is a research project: most defects worth finding are about **reproducibility** (a hard-coded tolerance that bypasses the scenario, an unseeded draw, a DVC stage that does not declare what it reads, a plan that sees the truth it is scored on) or about **where code lives** (a referee or a step re-implemented in a runner or a notebook instead of reused from the package), not style. Read "Boundaries" and "Reuse before you write" in [`AGENTS.md`](AGENTS.md), and the [`.claude/rules/`](.claude/rules/) files for what the change touches, first; this file is the checklist and the report format.

---

## How to Obtain the Diff

Use the following command to get the diff for review:

```bash
BASE_BRANCH="$(git rev-parse --verify main >/dev/null 2>&1 && echo main || echo master)"
git --no-pager diff --no-prefix --minimal $(git merge-base --fork-point "$BASE_BRANCH")...HEAD
```

If that fails (e.g. detached HEAD, shallow clone), fall back to:

```bash
git --no-pager diff --no-prefix --minimal "$BASE_BRANCH"...HEAD
```

### Reading the diff

| Prefix | Meaning |
|--------|---------|
| `+` | Added line |
| `-` | Removed line |
| ` ` (space) | Unchanged context |
| `@@` | Hunk header |

---

## Review Checklist

Skip anything ruff, ty or the tests already enforce (formatting, import order, unused imports); review what they cannot see.

### 1. Reuse and where code lives

- Every function, class or module the diff **adds** has been checked against [`docs/api/capabilities.md`](docs/api/capabilities.md). A referee, observer, step or score re-implemented in a runner, a script or a notebook is a **High** finding, with the existing name to use.
- Reusable logic is in the package (`src/geobench/`), with a test; scripts only read the scenario, call the package and write outputs; notebooks import from the package.
- The package does not import DVC, a script or a notebook; `core` and `worlds` do not import `geokb`, and the GeoStack and extra libraries are imported only in their backend (`scores` may import diagnostix, and no other).
- A new public name is in the regenerated capability index (`pixi run capabilities`).

### 2. Scenarios and cost batches

- No tolerance, seed, grid size, noise level or number of draws written as a literal in a runner or a script: it is a key of the scenario or batch in `configs/`, or comes from the knowledge base's entries.
- A scenario names its card, its id is its file's name, and each variant states what it is expected to do and what it `tests`. An expectation changed together with the code it tests is a **High** finding unless the PR says why.
- A renamed key is renamed everywhere it is read (runners, `scripts/`, `results_tables.py`, docs).

### 3. The DVC pipeline

- Every scenario and batch is in a stage; every stage lists as `deps` its script, the package code it imports and its config, and as `metrics` / `plots` exactly what the script writes.
- No output path contains a file git tracks; no data or per-draw file is committed to git; `dvc.lock` and the metrics are committed with the change that produced them.
- A submodule moves in its own commit, with `configs/knowledge_base.yaml` ("Known traps" in `AGENTS.md`).

### 4. Reproducibility

- Draws come from an explicit `np.random.default_rng(seed)` passed down, with the seed from the scenario; no global-state RNG calls.
- A plan sees only what the scenario lists in `visible_to_solver`.
- Order-dependent operations are deterministic (sorted file listings, stable sorts, `set` iteration not relied on).
- Paths are `pathlib.Path`, built from the repository root or an argument, never from the current working directory.

### 5. Notebooks, docs and citation

- Notebooks are jupytext percent-format `.py` (in `notebooks/`) or marimo apps (in `marimo_notebooks/`); no `.ipynb` is added; a figure used by the docs is saved under `docs/images/<notebook_name>/` and committed with it.
- A number or figure quoted in the docs comes from a pipeline output or a notebook that reads one.
- A new page is in the `myst.yml` toc; references are BibTeX entries in `references.bib` cited with `[@key]`; `CITATION.cff` is updated when the authors, title or version change.

### 6. The apps in the docs

- Everything the diff adds that a reader could look at is in the apps, by the table in [`.claude/rules/browser.md`](.claude/rules/browser.md): a record, a scenario or a report has its page, a new variant or method is a result of its bench, and a new plot has its interactive version. List what the diff adds, and say for each where the app shows it. What is missing is a **High** finding.
- `configs/browser/not_shown.yaml` gained no line.
- No score is typed into a record or into `docs/apps/`; a name in braces reads it from the metrics.

### 7. Tests

- New package code has tests in `tests/` against a hand computation, a closed form or a small fixture (`tmp_path` for files); no network, no real data, well under a second each.
- Incidental randomness is seeded; a test on a random quantity bounds it by its sampling distribution, with the bound's source in a comment.

### 8. Python, dependencies and security

- Type hints on every public function; `X | None`; specific exceptions with `raise … from …`; guard clauses over deep nesting; Google-style docstrings in the `python-style` layout with the defining equation in Unicode (`σ² = ∑ᵢ (xᵢ − μ)² / N`, `eman-style-math`; `$…$` in a docstring is a finding)
- `python-style` comments and naming: comments above the line, never beside it; a Unicode equation above each mathematical line; descriptive names, with the symbol only in the comment; one operation per line. In JAX code, its JAX rules too.
- New CLIs and scripts use `cyclopts` and `loguru`, not argparse, click, typer, `print` progress or stdlib `logging`.
- Maths in MyST pages and notebook markdown uses the `eman-style-math` macros, defines every symbol with its shape, keeps each expression on one line and has no spacing macros (`\,`, `\quad`, …); write-ups follow `eman-prose-tech` and never state a number the pipeline did not produce.
- A new runtime dependency is in `[tool.pixi.dependencies]` with `pixi.lock` regenerated (and in `[project] dependencies` when the package imports it); nothing is installed by hand.
- No credentials, tokens or DVC remote secrets in the diff (they belong in `.env` or `.dvc/config.local`, both gitignored).

---

## Research-Specific Checks

### Settings come from the scenario

```python
# ❌ A literal: the scenario file no longer says what was run
passed = abs(flux / truth - 1.0) < 0.3

# ✅ The scenario states the tolerance
passed = abs(flux / truth - 1.0) < scenario["expected"]["relative_tolerance"]
```

### One generator, seeded from the scenario

```python
# ❌ A different scene on every run
noise = np.random.normal(size=column.shape)

# ✅ The same scene for the same scenario
rng = np.random.default_rng(scenario["seed"])
noise = rng.normal(size=column.shape)
```

---

## Output Format

Format each review using this structure:

````
# Code Review for ${feature_description}

Overview of the changes, including the purpose, context, and files involved.

## Suggestions

### ${emoji} ${Summary of suggestion with necessary context}

* **Priority**: ${priority_emoji} ${priority_label}
* **File**: `${relative/path/to/file.py}`
* **Line(s)**: ${line_numbers}
* **Details**: Explanation of the issue and why it matters
* **Current Code**:
  ```python
  # problematic code
  ```
* **Suggested Change**:
  ```python
  # improved code with explanation
  ```

### (additional suggestions…)

## Summary

Brief summary of overall code quality and key action items.
````

---

## Priority Levels

| Emoji | Level | Use when |
|-------|-------|----------|
| 🔥 | **Critical** | Bugs, security issues, or code that will fail |
| ⚠️ | **High** | Significant issues affecting maintainability or correctness |
| 🟡 | **Medium** | Improvements for code quality or consistency |
| 🟢 | **Low** | Minor polish or optional enhancements |

## Suggestion Type Emojis

Prefix each suggestion title with a type indicator:

| Emoji | Type |
|-------|------|
| 🐛 | Bug or potential bug |
| 🔒 | Security concern |
| 🔧 | Change request (must fix) |
| ♻️ | Refactor suggestion |
| 📝 | Documentation improvement |
| 🎨 | Style / formatting issue |
| ⚡ | Performance consideration |
| 🧪 | Testing suggestion |
| ❓ | Question or clarification needed |
| ⛏️ | Nitpick (very minor) |
| 💭 | Design consideration |
| 👍 | Positive feedback (highlight good patterns) |
| 🌱 | Future consideration (not blocking) |

---

## Review Tone

- Be **constructive** and **specific**
- **Acknowledge** good patterns and decisions (use 👍 liberally)
- Explain the *why* behind every suggestion
- Offer **concrete alternatives**, not just criticism
- Recognize that context matters — ask clarifying questions when needed
- Keep feedback **actionable**: every suggestion should have a clear next step
- Don't nitpick what linters and formatters catch, or code the change did not touch
