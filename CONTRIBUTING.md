# Contributing

This template uses a lightweight GitHub project scaffold so issues, PRs, and release waves stay consistent across research, implementation, and docs work.

## Development Setup

```bash
pixi install && pixi run install-hooks
```

Alternative full environment with pixi:

```bash
pixi install
```

## Quality Gates

Before opening a PR, run the full local checks from the repo root:

```bash
pixi run pytest -v
pixi run lint
pixi run format-check
pixi run ty check src/geobench
```

Equivalent Make targets:

```bash
pixi run test
pixi run lint
pixi run typecheck
```

## Label Taxonomy

This template uses a small label taxonomy for issue planning and PR routing.

- `type:*` identifies the work item kind: `epic`, `feature`, `bug`, `design`, `refactor`, `chore`, `docs`, `research`
- `docs:*` and `research:*` are the second label on a docs or research issue: `docs:fix`, `docs:tutorial`, `research:survey`, `research:experiment`
- `area:*` identifies the repo surface: `engineering`, `testing`, `docs`, `data`, `models`, `experiments`, `code`
- `wave:*` identifies the release wave: `wave:0`, `wave:1`, ...
- `priority:*` identifies urgency: `p0`, `p1`, `p2`

Bootstrap the standard label set with:

```bash
pixi run gh-labels
```

## Epics

An epic (`type:epic`) groups issues that ship together. Its children are native sub-issues, and an epic can sit under another epic, so a roadmap is an epic whose children are epics. The body says why the issues ship together, why they run in the order they do, and the gates between steps; it does not list the children, because the Sub-issues panel already does.

## Issue Templates

The templates in `.github/ISSUE_TEMPLATE/` are bug, feature, design, refactor, chore, docs (fix or tutorial), research (survey or experiment) and epic. Each section carries a one-line hint; delete a section the hint marks as optional when it does not apply. Every template ends with `## Related`, for issues that give context. The templates and the pull request template are copied from [pypackage_template](https://github.com/jejjohnson/pypackage_template) by its `scripts/sync_issue_templates.py`.

## Relationships

Parents, children and blockers are GitHub's native links (sub-issues and blocked-by dependencies), applied after the issue is opened; the body does not repeat them as lists. The body keeps one `## Related` block at the bottom, for issues that give context but are not part of the work.

Helper commands:

```bash
pixi run gh-sub <parent#> "<child1#> <child2#>"
pixi run gh-block <issue#> <other#>
pixi run gh-show <issue#>
```

The underlying helper is [.github/scripts/link-issues.sh](.github/scripts/link-issues.sh).

From Claude Code, the `link-gh-issues` skill (`.claude/skills/`) applies and reads back the same links.

## Projects

`.github/workflows/add-to-project.yml` adds every new issue to a GitHub Project and sets its `Initiative` and `Layer` fields. It stays off until the repository has:

- the variable `PROJECT_NUMBER` (and `PROJECT_OWNER` if the project belongs to someone else);
- the variable `PROJECT_LAYER`, and `PROJECT_INITIATIVE` when the Initiative is not the repository name;
- the secret `PROJECT_TOKEN`, a classic token with the `project` scope.

A field option the project lacks is skipped with a warning, not an error. To add an existing issue by hand, run `.github/scripts/add-to-project.sh` with `OWNER`, `NUMBER`, `ISSUE_ID` and `FIELDS` set, as its header shows.

## CI on stacked pull requests

Every pull request runs the fast gates (`lint.yml`, `typecheck.yml`), whatever its base. The test suite (`ci.yml`) runs only at the two ends of a stack, without the `slow` tests: the bottom, which targets `main`, and the top, which holds every change. A middle layer skips it; `.github/scripts/stack-position.sh` decides, and its notice says why.

Open a stack's PRs top-down once every layer is built, so each lower PR already has a child when its first run decides. To run the full suite on a middle layer, for example to debug it:

```bash
gh workflow run ci.yml --ref <branch>
```

## Docs And Examples

- Documentation source lives in [docs](docs/)
- Notebooks live in [notebooks](notebooks/) (Jupytext `.py`) and [marimo_notebooks](marimo_notebooks/)
- Docs build locally with `pixi run -e docs docs-serve` (or `pixi run -e docs docs-serve`)
- If a notebook produces figures for docs, save committed artifacts under `docs/images/<notebook_name>/`

## Commit And PR Conventions

- Use Conventional Commits for commit messages and PR titles
- Keep diffs surgical; avoid adjacent refactors
- Add or update tests for behavior changes
- Prefer explicit paths and checklists in issue bodies so work is easy to hand off
