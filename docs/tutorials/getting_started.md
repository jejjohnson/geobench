# Getting started

This page takes us from a fresh clone to one scored scenario, and then to the whole pipeline.

## Install

[Pixi](https://pixi.sh) manages the environments and runs every task. Once it is installed:

```bash
git clone --recurse-submodules https://github.com/jejjohnson/geobench
cd geobench
pixi install
```

The bench reads the knowledge base from the `references/geoknowledge` submodule, so a scenario cannot run without it. In a clone made without submodules, fetch it with `git submodule update --init references/geoknowledge`.

## Run one scenario

```bash
pixi run bench permian_point_source_v1
```

The scenario is a methane point source of 500 kg/h in a 3 m/s wind, seen by a simulated spectrometer. The command asks the knowledge base for its plan, runs the plan on every variant of the scenario, and compares each flux with the true rate. A variant that is meant to fail (a wind estimate 30 % low, say) counts as a success when it does.

It writes two files:

| File | Holds |
| --- | --- |
| `results/metrics/kb/permian_point_source_v1.json` | the scores, as flat scalars; committed to git |
| `results/figures/kb/permian_point_source_v1.csv` | the values behind them, one row at a time; kept by DVC |

The other scenarios are the files in `configs/scenarios/`, and the name of a file is the name to pass.

## Change something

Everything a scenario uses is in its YAML file, so an experiment starts there and not in Python. Open `configs/scenarios/permian_point_source_v1.yaml`, raise `retrieval_noise_ppm_m` (the noise of the retrieved methane column), and run the scenario again:

```bash
pixi run bench permian_point_source_v1
pixi run dvc metrics diff        # against the last commit
```

Undo the change with `git restore configs/ results/`. A scenario or a variant worth keeping gets a DVC stage and a test; the `add-scenario` recipe (`.claude/skills/add-scenario/SKILL.md`) lists the steps.

## Run the whole pipeline

```bash
pixi run dvc status              # which stages are out of date
pixi run dvc repro               # run those, and only those
pixi run dvc metrics show        # what each one measured
pixi run results-tables          # rewrite the tables of the results page
```

The cost batches measure run times, so they depend on the machine, and they take longer than the scenarios (each is timed in rounds minutes apart). One batch by hand is `pixi run costs first_batch`.

## The other environments

The default environment runs most scenarios. The rest of the tools live in environments of their own, chosen with `-e`:

| Environment | Needed for | Example |
| --- | --- | --- |
| `geostack` | the three scenarios that also run on the GeoStack libraries | `pixi run -e geostack python scripts/run_scenario.py permian_point_source_v1 --backend geostack` |
| `libraries` | the plans stated with NumPyro, and the cost batches that time other libraries | `pixi run -e libraries python scripts/run_scenario.py heatwave_attribution_v1` |
| `jupyterlab` | the notebooks in `notebooks/` | `pixi run -e jupyterlab lab` |
| `marimo` | the marimo notebooks | `pixi run -e marimo marimo-edit` |

The notebooks are stored as plain Python files. `pixi run notebooks-to-ipynb` makes the `.ipynb` copies, which stay on your machine.

## Before a pull request

```bash
pixi run check                   # lint, format, types and the tests
```
