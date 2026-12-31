---
paths:
  - "configs/**"
  - "dvc.yaml"
  - "dvc.lock"
  - "scripts/**"
  - "reports/**"
  - "data/**"
  - "results/**"
  - "references/**"
  - "docs/kb/**"
---

# Scenarios, cost batches, the pipeline and results

## Where things are

| Path | Owns |
|---|---|
| `configs/scenarios/` | The scenarios: a sentence, a truth, what the solver may see, the variants (each with the `label` the results page shows) and what each is expected to do, and a `measure` block for what the knowledge base records; knowledge base entries of the part `scenario` |
| `configs/records/` | The real records a scenario can read: each file's address at its archive and its sha256. The two mapping challenges are described and not downloaded |
| `configs/scores/` | What a scenario's saved maps are scored with (`<scenario>.yaml`: the variants, the diagnostics, the predictions), the comparison of deciding rules (`deciding_rules_v1.yaml`), and what two mapping challenges published for their maps, with the tolerances ours have to meet (`mapping_challenges.yaml`) |
| `configs/mapping/` | Maps from the passes of real altimeters: the satellites, the box, what scores them, and every number of each run; `task` says which passes a map may use (`geobench.core.task`), `starts` holds what a fit begins from, and `sweeps` the grids of settings to try, on an experiment with tuning `windows` only. `patches`, `classes`, `fade` and `fallback` are for a wide ocean ([Patched maps](../../docs/design/patched_maps.md)). `deep_current: [east, north]` [m/s] in the `flow`, `physics` or `nudging` of a run lets QG ride on a deep current; it is off without the key, and does not work with `land`. `squares` in a run maps it in overlapping squares, `kept_days` keeps the broad part and the maps that a run is `around`, in stretches of so many days, for the runs that share them, `group` is how many days share one solve (10 is 4 times faster than 1 with the same error; the scored runs up to December 2026 have 1), `coarse` in the `descent` of a 4DVarQG run fits a window on a coarser grid first (`qg_coarse` of `gulf_stream_2016.yaml` is `qg_longer` with it), `cell_km` is the cells that an amplitude or a blend is read from in a `curved` run, `gain` in `score` says how `compare` redraws blocks of days for the range of a gain, and a file with `seas` names the experiments that `join_seas.py` joins |
| `configs/browser/` | The records of the browser in the docs: [browser.md](browser.md) |
| `configs/costs/` | The cost batches: strategies of the knowledge base to time, the sizes for each (bracketing the sizes its clauses ask for), a small size to check the output at, the seed and the repeats; `packages_default.json` and `packages_libraries.json` are the locked packages each environment's batches run on, written by the `cost_packages` stage from `pixi.lock` |
| `reports/`, `configs/reports/` | The tutorial reports, a folder and a `dvc.yaml` each, and the settings of their scripts: "Reports" below |
| `references/geoknowledge/` | geoknowledge as a shallow git submodule, pinned; the bench reads `kb/` from it and installs its tool, `geokb` (the `geoknowledge` distribution), from it |
| `references/geostack/` | geostack as a shallow git submodule, pinned; its own submodules give the commits of the GeoStack libraries the `geostack` environment installs |
| `results/metrics/diagnostics/` | The diagnostics of saved maps, and what each deciding rule did: committed, beside `results/metrics/kb/` and not in it, since geoknowledge copies all of that folder |
| `results/metrics/browser/` | The scores of each bench of the browser, part by part: committed |
| `results/metrics/mapping/` | The scores of the sea level maps made from real altimeters, one file per experiment: committed |
| `scripts/` | Entry points: `run_scenario.py <scenario>` (one scenario's metrics and per-draw values; `pixi run bench`), `fetch_record.py <record>` (a real record, downloaded and checked), `score_published.py` (our scores of the maps two mapping challenges published, beside the published ones; no stage yet), `join_seas.py <experiment> <run>` (the maps of several boxes in one, for `map_altimeters.py score` and `table`), `map_altimeters.py` (`maps`, `fit`, `shrink`, `score`, `compare`, `table`, `sweep` and `topography`: daily maps from real altimeters in the `mapping` environment, resumed by month, copied to Azure with `--store` and taken from there with `maps --fetch`; `sweep` tries a grid of settings on the 2016 windows and has no stage; with several runs at once, give each one core and set `OPENBLAS_NUM_THREADS=1`, or their threads fight and a solve takes 9 times as long), `draw_maps.py` (their figures and video), `fetch_altimeters.py` (their passes: `challenge` from the 2023a challenge's own server, the rest from Copernicus Marine), `results_tables.py` (the results page's tables; `pixi run results-tables`), `cost_packages.py` (the packages of the cost environments, from `pixi.lock`), `time_costs.py <batch>` (what each strategy of a cost batch costs at each size, timed in rounds minutes apart with the machine's rate measured beside each size, so the knowledge base can keep a time only if its form holds in every round; `pixi run costs`), `time_scenario.py <scenario>` (what one scenario costs to run, start-up included), `estimate_benches.py` (which scenarios fit a budget on this machine, running none; `pixi run budget`), `data_remote.py` (points DVC at the Azure folder the environment names; `pixi run data-push` and `data-pull` run it first), `convert_notebooks.py` (jupytext → `.ipynb`), `capabilities.py` (the capability index), `review_guidelines.py` (Copilot's copy of the review guidelines) |
| `dvc.yaml` | The pipeline: `kb_scenario@<scenario>`, one stage per scenario, writes `results/metrics/kb/<scenario>.json` (committed) and `results/figures/kb/<scenario>.csv`; `kb_scenario_libraries@<scenario>` runs those whose plan is stated with a library in the `libraries` environment and writes the same; `kb_geostack@<scenario>` runs the scenarios that have a GeoStack backend in the `geostack` environment and writes the same under `geostack/`; `record@<record>` downloads a real record into `data/raw/`, and `kb_scenario_records@<scenario>` runs the scenarios whose truth is one (`kb_scenario_records_libraries@<scenario>` in the `libraries` environment, `kb_scenario_fields_libraries@<scenario>` there when it also saves its maps, `kb_scenario_two_records@<scenario>` when it reads a second record beside); `kb_costs@<batch>` writes `results/metrics/kb/costs/<batch>.json` (committed) and `results/figures/kb/costs/<batch>.csv`, which the knowledge base fits the constants of its cited forms to; `kb_costs_libraries@<batch>` times the library cases the same way in the `libraries` environment; the scenario stages' deps include `configs/knowledge_base.yaml` (the commits of the two submodules) and `pixi.lock`, and the cost stages' deps are the files the batches import (not the whole package) and their environment's `configs/costs/packages_<environment>.json` (written from `pixi.lock` by `cost_packages`) in place of the lock, so one commit pins every number and a lock change that moves no package of theirs reruns no batch; `run_costs@<scenario>` times a scenario after it has run and writes `results/metrics/run_costs/<scenario>.json` (committed), outside `kb/` because geoknowledge copies all of `kb/`; `mapping_maps@<run>` maps and scores a run of the 2017 benchmark, keeping the months that are there (`persist`), and `mapping_table` gathers the scores, the tasks and the commits into `results/metrics/mapping/gulf_stream_2017.json` (committed) |
| `data/{raw,processed,external}/`, `results/{metrics,figures,tables}/` | DVC-managed data and outputs: gitignored except the `.gitkeep` files, `.dvc` pointers and the `cache: false` metrics JSON |
| `docs/kb/results.md` | What the bench measured: tables written from `results/metrics/kb/` between `<!-- table: <scenario> <kind> -->` markers (`pixi run results-tables`), prose by hand |

## Scenarios and batches

The `add-scenario` skill is the step-by-step; `add-toy-test` is the one for a claim tried on a small real record (the protocol is `docs/toy/protocol.md`).

- Every number a run uses is a key of its scenario or batch (seed, grid size, noise, tolerance, draws), or comes from the knowledge base's entries, never a literal in Python: a scenario file and the submodule commit say what was run.
- They are plain YAML read whole by a runner, not Hydra configs: nothing in them is swept.
- A scenario's id is its file's name and is unique in the repository, because the knowledge base names it by its id alone. It names its card (`atm.ch4.emission`) in `card:`.
- Each variant says what it is expected to do (`expect: pass` or `fail`) and what it `tests`.
- A win needs a margin: a scenario scored on held-out parts states `margin_spreads` beside `skill_above`, and the gain averaged over the parts has to exceed that many of its standard deviations between them. It is 1.0; `null` asks for none, with the reason in a comment (`docs/toy/protocol.md`).

## Stages

- Each stage lists as `deps` its script, the package code it imports, its scenario or batch, and, for a scenario, `configs/knowledge_base.yaml` and `pixi.lock`; as `metrics` and `plots` exactly what it writes.
- `kb_scenario_fields@<scenario>` is `kb_scenario_records` for a scenario whose variants are marked `save_fields: true`: it also keeps their maps under `results/predictions/kb/` (a DVC output). `kb_scores@<scenario>` scores those maps and `score_rules@<comparison>` compares deciding rules, both in the `geostack` environment. `browser_bench@<bench>` scores saved maps for the browser, part by part, and packs what its page draws. A new diagnostic goes into `configs/scores/` and reruns only these two.
- Metrics are flat JSON dicts of numbers, declared with `cache: false` and committed, or `dvc metrics diff` has no `HEAD` to compare with. Per-draw values are plots (CSV) under `results/figures/`.
- An output path contains no file that git tracks (no `.gitkeep`), or DVC refuses the stage. The script creates the directory.
- `dvc.lock` is committed after `dvc repro`, with the metrics it wrote. `git check-ignore -v <path>` shows a rule that hides a file DVC expects in git.
- A stage that needs the `geostack` or `libraries` environment runs in it (`cmd: pixi run -e libraries python …`).
- A `run_costs` stage is reproduced alone, on a machine that does nothing else: `pixi run dvc repro run_costs`, never beside other stages.

After a change: `pixi run dvc status`, `pixi run dvc dag`, and `pixi run dvc repro <stage>` for the stages you touched.

## Reports

[`reports/README.md`](../../reports/README.md) says how a report is laid out. In short:

- Each script reads its section of `configs/reports/<report>.yaml` with `read_settings(__file__)`; a number that a run depends on is a key there, not a literal in Python.
- A function that a second report needs goes into `src/geobench/tutorials/`, with a test. It imports NumPy, SciPy and PyYAML only.
- A stage lists as `deps` the scripts and the `geobench` modules it imports, and as `params` the section of every script it runs or imports. `tutorials/settings.py` and `core/download.py` are left out: DVC follows the settings themselves, and a changed download shows in the data.
- A stage in an environment of its own (`uvx`, `uv run`) starts with `env PYTHONPATH=../../src`, and its environment has `pyyaml`.

`tests/tutorials/test_settings.py` checks the first and the third.

## Results

- A number or figure in the docs comes from a pipeline output, never from a one-off session. The tables of `docs/kb/results.md` are written by `pixi run results-tables`; the prose around them is by hand.
- Moving a submodule, or a package of a cost environment, has consequences for the pipeline: read "Known traps" in `AGENTS.md` first.
