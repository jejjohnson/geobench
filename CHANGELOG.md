# Changelog

## [0.2.1](https://github.com/jejjohnson/geobench/compare/my-research-project-v0.2.0...my-research-project-v0.2.1) (2026-12-08)


### Documentation

* **github:** templates, review guidelines and stack-aware CI from research_template ([#7](https://github.com/jejjohnson/geobench/issues/7)) ([b801720](https://github.com/jejjohnson/geobench/commit/b801720413fcd8ec5e1a00d62037117068814744))

## [0.2.0](https://github.com/jejjohnson/research_template/compare/my-research-project-v0.1.2...my-research-project-v0.2.0) (2026-11-04)


### ⚠ BREAKING CHANGES

* pixi.toml and the poe tasks are gone; use `pixi run <task>` (the tasks live in [tool.pixi.tasks] in pyproject.toml).
* the Makefile is gone; use `uv run poe <task>`.

### Build System

* make pixi the only environment manager, configured in pyproject.toml ([#18](https://github.com/jejjohnson/research_template/issues/18)) ([d81d38b](https://github.com/jejjohnson/research_template/commit/d81d38b92f49f6a81560252324e8c72273379b75))
* replace the Makefile with poe tasks and adopt the jejagents house style ([4e4b0a6](https://github.com/jejjohnson/research_template/commit/4e4b0a6fdcca144f76ab05f7b2604963d356548c))

## [0.1.2](https://github.com/jejjohnson/research_template/compare/my-research-project-v0.1.1...my-research-project-v0.1.2) (2026-10-12)


### Bug Fixes

* make the example pipeline, entry points and docs run as documented ([#9](https://github.com/jejjohnson/research_template/issues/9)) ([eb4998f](https://github.com/jejjohnson/research_template/commit/eb4998fa01f9b728d832b083f6e6fb43cef342ba))


### Documentation

* **agents:** add skills and read-only reviewer subagents ([#8](https://github.com/jejjohnson/research_template/issues/8)) ([bae39e0](https://github.com/jejjohnson/research_template/commit/bae39e09964f6c898fbdbdfb895fa21c7dfbe7b4))
* **agents:** make AGENTS.md the single source of truth and add a capability index ([#7](https://github.com/jejjohnson/research_template/issues/7)) ([060d0e5](https://github.com/jejjohnson/research_template/commit/060d0e534bb34d4bce28fb23398c4912ea7d49c3))

## [0.1.1](https://github.com/jejjohnson/research_template/compare/my-research-project-v0.1.0...my-research-project-v0.1.1) (2026-04-21)


### Features

* bootstrap comprehensive scientific research project template ([5439a8e](https://github.com/jejjohnson/research_template/commit/5439a8ea1becbe4d9b9df4fa66a5891682eb43de))
* port improvements from pypackage_template ([e38cfc6](https://github.com/jejjohnson/research_template/commit/e38cfc658d50af471a51acfb2da5251e1a71fc4c))
* port tooling from somax and pypackage_template ([#3](https://github.com/jejjohnson/research_template/issues/3)) ([3160d1c](https://github.com/jejjohnson/research_template/commit/3160d1c15cb198592b3ba5798187534457a44d43))
* port tooling/agent improvements from pypackage_template ([3d7420d](https://github.com/jejjohnson/research_template/commit/3d7420d095cbce68befb5b53744f1a48ca202570))
* replace .ipynb notebooks with Jupytext percent-format .py scripts ([fdb95b7](https://github.com/jejjohnson/research_template/commit/fdb95b7d56a681050aea675e71d6cfbde17d93d7))
* scaffold full research project template ([1d7dfa5](https://github.com/jejjohnson/research_template/commit/1d7dfa5e2c89d75f8946a138606f5e443ee322c5))


### Bug Fixes

* add explicit permissions to GitHub Actions workflows ([3aff227](https://github.com/jejjohnson/research_template/commit/3aff227d7629dca5f9155f7cea1fe771d9fe744b))
* add type annotations to BaselineModel.forward ([17209b5](https://github.com/jejjohnson/research_template/commit/17209b517b5215ba7dc27f8688565bc0ae1986be))
* address PR review comments — lint issues, unused vars, dvc output alignment ([e6e8b20](https://github.com/jejjohnson/research_template/commit/e6e8b200116b8864f1b4769f63d01bd22d2b4ce9))
* address review comments on format checklist and cyclopts entry ([500c5ae](https://github.com/jejjohnson/research_template/commit/500c5aecb252def922476d81b8d2b1d454b53508))
