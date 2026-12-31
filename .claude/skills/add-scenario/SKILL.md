---
name: add-scenario
description: Add a scenario or a cost batch to the bench — the YAML under configs/, the runner, referee or step it needs, its DVC stage, its tests, and its table on the results page — so the run is reproducible with `dvc repro` and the knowledge base can cite it. Use when asked to bench a sentence, a method or a strategy, to add a variant, a referee, an observer or a runner, or to time what a strategy costs.
---

# Add a scenario or a cost batch

Read `.claude/rules/bench.md` first, and `docs/design/structure.md` for what a world, a scenario and a card are.

## A scenario

1. **What it tests.** A scenario runs the plan the knowledge base's selection chose for a sentence, so the sentence must be in the pinned `references/geoknowledge`. If it is not, it is added there first and the pin moves in its own commit.
2. **`configs/scenarios/<id>.yaml`.** Copy the closest one. Give it a `runner`, the `sentence` and its `parse`, a `card`, the `truth` with its referee, a `seed`, `visible_to_solver`, what is `expected`, and `variants`: a baseline that should pass, and at least one that should fail because an assumption is broken, each naming what it `tests`. Say in the header comment that the numbers are illustrative.
3. **The runner**, if none fits: a module in `src/geobench/kb/runners/` whose `run_scenario(knowledge_base, scenario)` returns one `Outcome` per variant (`variant`, `passed`, `as_expected`, `summary`, `scores()`). Register it in `RUNNERS` in `scripts/run_scenario.py`, in `MEASURES` if the scenario has a `measure` block, and in `GEOSTACK` if it has a GeoStack backend. A new truth goes in `worlds/referees/`, a new instrument in `worlds/observers/`, a step in `kb/backends/numpy/`.
4. **The stage.** Add the id to `kb_scenario` in `dvc.yaml`, or to `kb_scenario_libraries` when its plan is stated with a library, and also to `kb_geostack` when its runner has that backend. Add it to `run_costs` with its environment, so that `pixi run budget` can predict it. `tests/kb/test_record.py` fails otherwise.
5. **Tests** in `tests/kb/`: each new step or referee against a closed form, unmarked; the whole scenario (every variant `as_expected`), marked `slow`.
6. **Run it:** `pixi run dvc repro kb_scenario@<id>`, then `pixi run dvc repro -s run_costs@<id>` with nothing else running. If a variant does not behave as expected, find out why before touching the expectation: the scenario states what theory says, not what the code printed.
7. **The results page.** Add `<!-- table: <id> <kind> -->` and `<!-- end table -->` to `docs/kb/results.md`, with a `kind` that `scripts/results_tables.py` knows (or a new one there), run `pixi run results-tables`, and write the prose around it.
8. **The browser.** Add the bench in `configs/browser/benches/`, with a score for each part and its interactive plots, and its dataset if it is new ([`.claude/rules/browser.md`](../../rules/browser.md)). `tests/test_browser.py` fails until it is there.

Commit the scenario, `dvc.yaml`, `dvc.lock` and the metrics JSON together. geoknowledge copies the metrics afterwards with `python -m geokb evidence --geobench <checkout>`.

## A cost batch

1. A strategy to time is a `CostCase` (how to run it, its inputs at a size, a check against a reference) in `CASES` in `src/geobench/kb/backends/numpy/costs.py`, or in `LIBRARY_CASES` in `kb/backends/libraries/costs.py`, with the module it imports in `REQUIRES`.
2. In `configs/costs/<batch>.yaml` give each strategy a small `check` size and `sizes` that bracket the sizes its clause in the knowledge base asks for.
3. Add the batch to `kb_costs` in `dvc.yaml`, or to `kb_costs_libraries`. A file the case newly imports joins the stage's `deps`.
4. `pixi run dvc repro kb_costs@<batch>`, on a machine that is doing nothing else. Do not add a strategy to a batch that is already measured: rerunning it replaces every time in it.

## Verify

```bash
pixi run dvc status
pixi run pytest tests/kb/test_record.py tests/kb/test_results_page.py -o addopts=
pixi run pytest tests/kb/test_costs.py -o addopts=      # a cost batch
```
