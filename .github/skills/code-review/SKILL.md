---
name: code-review
description: Review a change or pull request in this repository against CODE_REVIEW.md, the contracts and the review guidelines in AGENTS.md, reuse of what the package already provides (docs/api/capabilities.md), and the reproducibility of its results.
---

# Code review

Read "Reuse before you write", "The contracts", "What enforces them" and "Review guidelines" in [`AGENTS.md`](../../../AGENTS.md); for every function, class or module the diff adds, search [`docs/api/capabilities.md`](../../../docs/api/capabilities.md) for an existing equivalent; then apply [`CODE_REVIEW.md`](../../../CODE_REVIEW.md) and report in its format.

The full procedure is the `myproject-review` recipe in [`.claude/skills/myproject-review/SKILL.md`](../../../.claude/skills/myproject-review/SKILL.md), with the checklists of the two reviewers in [`.claude/agents/`](../../../.claude/agents/): `reuse-reviewer.md` and `reproducibility-reviewer.md`.
