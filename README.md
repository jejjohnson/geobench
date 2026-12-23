<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img alt="GeoBench" src="docs/assets/logo-light.svg" width="340">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/jejjohnson/geobench/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/jejjohnson/geobench/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://jejjohnson.github.io/geobench"><img alt="Docs" src="https://github.com/jejjohnson/geobench/actions/workflows/pages.yml/badge.svg"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-blue">
  <a href="https://pixi.sh"><img alt="Pixi" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/prefix-dev/pixi/main/assets/badge/v0.json"></a>
  <a href="https://dvc.org"><img alt="DVC" src="https://img.shields.io/badge/data%20versioned%20with-DVC-945DD6"></a>
  <a href="https://opensource.org/licenses/MIT"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-yellow.svg"></a>
</p>

<p align="center">
  <a href="https://jejjohnson.github.io/geobench/"><b>Docs</b></a> ·
  <a href="https://jejjohnson.github.io/geostack/system-map"><b>System map</b></a> ·
  <a href="docs/kb/results.md"><b>Results</b></a> ·
  <a href="docs/design/structure.md"><b>Design</b></a> ·
  <a href="https://github.com/jejjohnson/geostack"><b>GeoStack</b></a> ·
  <a href="https://github.com/jejjohnson/geoknowledge"><b>GeoKnowledge</b></a>
</p>

**Methods put to worlds whose truth we know.**

[GeoStack](https://github.com/jejjohnson/geostack) is a set of JAX libraries for geophysical modelling, inference and data assimilation, and [GeoKnowledge](https://github.com/jejjohnson/geoknowledge) holds a knowledge base that, given a problem, chooses which of those methods to run.
GeoBench is where the choice is tested.
It builds a world with a known truth, simulates what an instrument sees of it, runs the plan the knowledge base selected on those observations and scores the answer against the truth, so a method's claimed error becomes a measured one.
The results go back to GeoKnowledge, which shows them beside the plans it selects.
How the bench, the knowledge base, the libraries and [geoapps](https://github.com/jejjohnson/geoapps) fit together is on the [system map](https://jejjohnson.github.io/geostack/system-map), the entry page the four repositories share.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/geobench_overview/geobench_overview-dark.png">
    <img alt="One scenario of the bench: a point source of 500 kg/h made by a Gaussian plume referee, observed by a simulated 50-channel spectrometer, run through the plan the knowledge base selected and scored against the true rate; a chart of the error in the source rate for its seven variants on the NumPy and GeoStack backends, against a 25 % tolerance band, every variant as expected; and where the numbers go: a committed metrics file, read back by GeoKnowledge as -18 % to -6 % over 8 seeds, pinned to the commits of geoknowledge and geostack" src="docs/images/readme/geobench_overview/geobench_overview-light.png" width="100%">
  </picture>
</p>

## How a scenario works

Take the methane flux of a point source.
The scenario [`permian_point_source_v1.yaml`](configs/scenarios/permian_point_source_v1.yaml) sets the truth (a steady 500 kg/h plume in a 3 m/s wind, on 200 × 200 cells of 30 m), what the solver may see (a 50-channel scene with 40 ppm m of retrieval noise, the unit absorption spectrum and a wind estimate) and the tolerance it is held to (25 % on the rate).
The plume is our own NumPy referee, written apart from plumax on purpose, since a truth made by the code under test would score nothing but the code agreeing with itself.

Every scenario comes with variants, each of which names what it tests and whether the plan should pass.
Here a wind estimate 30 % low and a cloud over one side of the plume should fail, and both do; a wind estimate 10 % high, air 15 K colder than the conversion assumes and a cloud over the downwind half should pass, and they do.
The wind estimate 30 % high passes too, but only because two errors cancel (the mask biases the flux low and the high wind pushes it back up), and the scenario says so rather than counting it as accuracy.

The same seven variants run on two backends: the steps as the knowledge base writes them, in NumPy, and the same steps by the GeoStack libraries (radtrax's matched filter, plumax's units, mask and flux).
The two agree on every verdict, and the baseline errors are −17.7 % and −11.7 %.
Across eight noise seeds the cross-sectional flux lands between −18 % and −6 %, and that range is what GeoKnowledge shows beside the plan.

## The scenarios

| The world and the question | Application | Variants | Backends |
| --- | --- | --- | --- |
| [A steady point source of known rate, seen by a simulated imaging spectrometer](configs/scenarios/permian_point_source_v1.yaml) | methane | 7 | NumPy, GeoStack |
| [Scenes with no source, and scenes with a steady point source of known rate](configs/scenarios/empty_and_leaking_scenes_v1.yaml) | methane | 5 | NumPy |
| [Overpasses of sources of known rate in a known wind, and the detection curve fitted to them](configs/scenarios/detection_curve_from_overpasses_v1.yaml) | methane | 2 | NumPy |
| [A facility on during some overpasses, seen only when detected, and the interval for its mean rate](configs/scenarios/annual_emissions_from_overpasses_v1.yaml) | methane | 2 | NumPyro |
| [A Gaussian random field of methane column, sampled by the scattered soundings of three overpasses](configs/scenarios/basin_xch4_field_v1.yaml) | methane | 5 | NumPy, GeoStack |
| [Two plume tests on the same labelled scenes, half with a faint source, compared study by study](configs/scenarios/paired_detector_comparison_v1.yaml) | geo apps | 3 | NumPy |
| [A Gaussian random field sampled along the tracks of four simulated altimeters, at one instant](configs/scenarios/gulf_stream_like_field_v1.yaml) | ocean | 5 | NumPy, GeoStack |
| [Sea level maps of a Matérn field, and the geostrophic currents and errors derived from them](configs/scenarios/geostrophic_currents_from_a_map_v1.yaml) | ocean | 3 | NumPy |
| [A month of temperature maps of a few modes under clouds, and the error of their fill](configs/scenarios/sst_cloud_gaps_v1.yaml) | ocean | 2 | NumPy |
| [Maps of propagating, decaying modes, a year of ten-day hindcasts, and their verdict against persistence](configs/scenarios/sla_forecast_v1.yaml) | ocean | 3 | NumPy |
| [Records of the hottest day a year from a known GEV that warms, and the interval for the probability ratio](configs/scenarios/heatwave_attribution_v1.yaml) | extremes | 2 | NumPyro |
| [Days withheld from the Florida Current's cable record, and their fill](configs/scenarios/florida_current_gaps_v1.yaml) | ocean | 2 | NumPy |
| [A covariance along a track, written with few features by three rules](configs/scenarios/track_covariance_features_v1.yaml) | ocean | 5 | NumPy |
| [A chaotic convection model, stepped and solved for every step at once](configs/scenarios/chaotic_trajectory_v1.yaml) | ocean | 9 | NumPy |
| [Daily cell counts from a hidden log concentration, drawn by two samplers](configs/scenarios/cell_count_path_v1.yaml) | ocean | 3 | NumPyro |
| [A noisy thermistor read a hundred times a second, smoothed two ways](configs/scenarios/fast_thermistor_v1.yaml) | ocean | 5 | NumPy |

All but the Florida Current record, which is a real one, sit at the first rungs of realism: a referee makes the truth, or (for the two mapping scenarios) a random field whose covariance the method is given exactly.
Every one of the 63 variants behaves as its scenario expects, and `tests/kb/` fails if one stops doing so.
The results, variant by variant, are on [the results page](docs/kb/results.md).

Besides the scenarios, four cost batches time 43 strategies of the knowledge base at the sizes its clauses ask for ([`configs/costs/`](configs/costs/)), each in rounds minutes apart with the machine's arithmetic rate measured beside it, and GeoKnowledge fits the constants of its cost formulas to them.

## Every number is pinned

The bench reads the knowledge base from the `references/geoknowledge` submodule and runs the GeoStack libraries at the commits the `references/geostack` submodule pins, both recorded in [`configs/knowledge_base.yaml`](configs/knowledge_base.yaml).
Each scenario is a DVC stage that writes `results/metrics/kb/<scenario>.json`, committed with `dvc.lock`, so one commit says which scenario, which knowledge base and which libraries made every number.
GeoKnowledge copies those files into its `evidence/geobench/` with the commit they came from.

## Running it

```bash
git clone --recurse-submodules https://github.com/jejjohnson/geobench
cd geobench
pixi install
pixi run bench permian_point_source_v1       # one scenario, by hand
pixi run dvc repro                           # every scenario and cost batch, as DVC stages
pixi run dvc metrics show                    # what each one measured
pixi run results-tables                      # rewrite the results page's tables from the metrics
pixi run check                               # lint, format, types and the tests
```

The GeoStack backend needs the libraries, which only the `geostack` environment installs (`pixi run -e geostack …`); the NumPyro plans run in the `libraries` environment.

## Layout

```text
src/geobench/
  core/              what a run writes (record.py) and what a call costs (timing.py)
  worlds/
    referees/        the truth: a Gaussian plume, random fields, linear systems
    observers/       what an instrument sees: a spectrometer, altimeter tracks, soundings
  scores/            what a saved forecast looks like, and rules for a verdict
  figures/           light figures: HTML pages that hold their data, and small PNGs
  kb/                the knowledge base as the bench's first user
    knowledge.py     the only module that reads the knowledge base
    runners/         one per kind of sentence: run every variant, score it
    backends/        the steps of each plan: numpy/, geostack/, libraries/
configs/scenarios/   the scenarios: a truth, what the solver sees, the variants
configs/costs/       the cost batches
configs/scores/      the diagnostics of saved maps, and the rules compared
references/          geoknowledge and geostack, as pinned submodules
results/metrics/kb/  the committed metrics, one file per scenario and batch
docs/                the site: design, results, notes
```

## Limits

- No scenario yet has a truth from another model or from the real world; the rungs above the referee (a fraternal twin, a controlled release) are designed and not built.
- Only three scenarios have a GeoStack backend; the rest run the knowledge base's notation in NumPy or NumPyro.
- The cards and suites of the [design](docs/design/structure.md) wait for their first file.

## Working on it

The rules for every agent and contributor are in [AGENTS.md](AGENTS.md); the design is [docs/design/structure.md](docs/design/structure.md), and where results live is [docs/design/bench_results.md](docs/design/bench_results.md).

## Citation

```bibtex
@software{johnson2026geobench,
  author = {Johnson, J. Emmanuel},
  title  = {GeoBench},
  year   = {2026},
  url    = {https://github.com/jejjohnson/geobench},
}
```
