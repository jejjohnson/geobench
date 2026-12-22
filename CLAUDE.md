# CLAUDE.md

@AGENTS.md

## Claude Code specifics

- **Subagents** (`.claude/agents/`), both read-only: run `reuse-reviewer` and `reproducibility-reviewer` on a diff that adds code, scenarios or pipeline stages, once, before the pull request.
- **GitHub.** Issues, sub-issue and blocked-by links go through REST (`gh api repos/...`), as `link-gh-issues` and `.github/scripts/link-issues.sh` do.
