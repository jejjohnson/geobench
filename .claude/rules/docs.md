---
paths:
  - "docs/**"
  - "notebooks/**"
  - "marimo_notebooks/**"
  - "myst.yml"
  - "references.bib"
  - "CITATION.cff"
  - "README.md"
---

# Docs and notebooks

## Building the site

MyST Markdown built by the `mystmd` CLI from `myst.yml` at the repo root (book theme); `pages.yml` builds it (`pixi run docs`) and deploys `_build/html` to GitHub Pages on every push to `main`. No workflow builds the docs on a pull request, so run `pixi run docs` yourself.

- **Pages** live under `docs/` (`notes/` for background and methods, `tutorials/`, `api/`), each listed in the `toc` of `myst.yml`; a page that is not in the toc is not built into the site.
- **Apps** (`docs/apps/<name>/`) are plain files that `scripts/build_apps.py` copies beside the pages; each has a page in the toc that links to it. New data and plots go into them: [browser.md](browser.md).
- **Citations**: add the BibTeX entry to `references.bib` and cite it with `[@key]` (or `{cite:t}` / `{cite:p}`).
- **Figures** from notebooks go to `docs/images/<notebook_name>/`, committed together with the notebook that makes them.
- **Notebooks** are not rendered into the site; the docs show their saved figures.
- **API pages**: `docs/api/capabilities.md` is generated (`pixi run capabilities`); `docs/api/reference.md` is hand-written.
- `CITATION.cff` says how to cite the project, and CI validates it when it changes.

## Notebooks

- `notebooks/*.py` are jupytext percent-format scripts: a YAML header, then `# %%` / `# %% [markdown]` cells. `.ipynb` files are generated locally (`pixi run notebooks-to-ipynb`) and never committed.
- `marimo_notebooks/*.py` are marimo apps (`app = marimo.App(...)`, `@app.cell` functions) with a PEP 723 `# /// script` header listing their dependencies.
- Notebooks import from the package and read pipeline outputs; figures for the docs are saved under `docs/images/<notebook_name>/` and committed with the notebook.
- ruff skips both directories (`exclude` in `pyproject.toml`); CI only checks that `notebooks/*.py` parse.

## Prose and diagrams

- Markdown prose is never hard-wrapped: one line per paragraph or list item in docs, skills and agent instructions; issue bodies follow `report` (one sentence per line); PR text, one line per paragraph. Don't rewrap untouched text in a file you edit.
- Write-ups (methods, results, notes, the README) are in the maintainer's voice: `eman-prose-tech`, the academic register for methods and results pages and the notes register for `docs/notes/`. Plain words, "we", parentheses rather than em dashes; never invent a result, a citation or a number.
- A derivation in the docs follows `derivation` with its `derivation-myst` target (TL;DR, numbered assumptions, prose before and after each step, units and numbers checks).
- Pseudocode in design notes, issues and the README follows `code-sketch`: a shapes header, the equation above each line, an aligned shape column and a status marker (`today (geobench)`, `proposed (X)`, `user`) on every call into the stack.
- Never draw ASCII box-and-arrow diagrams; use Mermaid (MyST renders it). Directory trees stay plain text.

## Maths notation

Maths follows `eman-style-math` in every format: the letter says what kind of object a symbol is, the subscript says which variable it belongs to, and every symbol is defined, with its shape, before it is used.

- **Code, comments and docstrings:** Unicode only (x̄, σ², Σ⁻¹, ∑, 𝔼, ⊙), never `$…$`; identifiers stay ASCII.
- **MyST pages and notebook markdown:** `$…$` and `$$…$$` with the kind-named macros (`\vect{x}`, `\gvect{\mu}`, `\mat{K}`, `\gmat{\Sigma}`), installed in the `math:` block of `myst.yml`; regenerate it with the skill's `scripts/emit_macros.py myst` when the macros change.
- **GitHub issues and PRs:** expand the macros first (`scripts/expand_macros.py`), display maths in a `math` fence.
- **Everywhere:** each `$…$` expression on one source line; no spacing or sizing macros (`\,`, `\;`, `\quad`, `\qquad`, `\big`, `\tfrac`, `\boxed`, `\cdots`, `\operatorname`). Check a page with `pixi exec --spec python --spec cyclopts --spec loguru --spec pyyaml python ~/.claude/skills/eman-style-math/scripts/check_math.py <file> --target myst` (the skill's scripts need those three packages, which the project environments do not install).
