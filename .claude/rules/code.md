---
paths:
  - "src/**"
  - "scripts/**"
---

# Code

## Module map

| Path | Owns |
|---|---|
| `src/geobench/core/record.py` | What a run writes, whatever the bench measures: `outcome_metrics` (`<variant>.<quantity>` keys, `variants`, `as_expected`), `summary_metrics` (min, max, mean, count of repeated measurements), `write_metrics`, `write_rows` |
| `src/geobench/core/fields.py` | The maps a scenario saves to be scored again: `ForecastMaps`, `write_fields`, `read_fields`, and `FilledMaps`, `write_filled`, `read_filled` for maps with holes, and `MappedSections`, `write_sections`, `read_sections` for the sections a filter maps (netCDF). Not in `record`, on which the cost batches depend |
| `src/geobench/core/store.py` | `store_folder`: copies the new and changed files of a run to `geobench/browse` on Azure, in the folder the environment names; deletes nothing |
| `src/geobench/core/download.py` | `download`: what an address answers, asked again when its server is busy, and not when the address is wrong |
| `src/geobench/core/timing.py` | What a call costs on this machine: `best_seconds`, `peak_bytes`, `arithmetic_rate` (operations per second of `w ← x ⊙ y + z`), `constant_of` (the constant and spread of a cost c·f(n)), `held_bytes` (the arrays and byte buffers a call is given), `combine_rounds` (the rounds of a strategy as medians per size), `Timed` (one strategy's measurements, as `outcome_metrics` writes them) |
| `src/geobench/core/budget.py` | Whether a run fits a budget: `machine_speed` (three small jobs), `run_cost` (seconds and peak memory of a command and its processes), `scaled_seconds` (what a run timed on one machine takes on another, as a `Range`), `verdict` (`run`, `unsure` or `skip`) |
| `src/geobench/worlds/referees/` | The truth of a scenario: `gaussian_plume` (a steady plume and its column, the ppm m to kg m⁻² factor), `random_field` (Matérn-3/2 covariance), `fourier_field` (Matérn draws by random Fourier features, with their exact gradient and Hessian), `linear_system` (modes that propagate and decay), `generalised_extreme_value` (yearly maxima whose location moves with a covariate, and their exact tail chances), `stationary_covariance` (covariances of one variable with their exact spectra), `dynamical_systems` (Lorenz's convection and the van der Pol oscillator, with their Jacobians and their trajectories to round-off) |
| `src/geobench/worlds/observers/` | What an instrument sees of the truth: `spectrometer` (a linear methane absorption with noise), `tracks` (altimeter ground tracks), `soundings` (scattered soundings), `influenza` (weekly cases, a real record), `theophylline` (blood samples, a real record), `cable` (NOAA's daily Florida Current files, a real record), `station` (a GHCN-Daily station, the ten-year means of a network of them, and the yearly global mean temperature, real records), `gridded` (daily maps from an ERDDAP server, a real record), `argo` (the profiles of an Argo float, a real record), `indices` (NOAA's monthly climate indices and global temperature, real records), `plumes` (the methane plumes seen from aircraft, a real record), `altimeters` (the files of real altimeters, and the averages along a pass), `looks` (the looks an aircraft took at methane sources, with or without a plume, a real record), `rivers` (the level at a river gauge, a real record, and its rises told from their crests) |
| `src/geobench/scores/fronts.py` | What a forecast of a front looks like, through diagnostix: `front_displacement` (km), `sharpness_ratio`, `mean_spectrum`, `error_by_scale` (bands whose squares add up to the mean squared error), `diagnose` (all of them, for one set of maps) |
| `src/geobench/scores/calibration.py` | How large the errors are and whether the stated ones are right: `share_inside`, `rmse_by_cell`, `scores_by_layer` |
| `src/geobench/scores/alarms.py` | What alarms are worth: `match_alarms` (which events they caught, and how late), `hours_lost` |
| `src/geobench/scores/rules.py` | Which rule turns scores into a verdict: `Scores`, `parse_rule`, `beyond_spread` (the margin), `conditions_met`, `passes`, `choose_rule`. Only `beyond_spread` decides a scenario's verdict, through `held_out_years.wins` |
| `src/geobench/scores/published.py` | `compare_published`: our scores of published maps beside the published ones, each with a tolerance |
| `src/geobench/figures/interactive.py` | Figures as one HTML file each that holds its own data: `write_figure`, `read_figure`, `colour_scale`; `interactive.html` is the page |
| `src/geobench/figures/standard/` | The standard plots, as functions of arrays and an axis: `DEFAULTS` (which plots a report on each kind of data starts from), `EXTRAS` (the ridge plots and those of extremes), `style` (`VARIABLES`: a variable's colours, the same in every plot; `use_style`, `new_figure`, `add_grid`), `maps`, `series`, `profiles`, `spectra`, `scores`, `ridges`, `extremes` |
| `src/geobench/figures/packed.py` | `pack_field`: an array as the apps of the docs read it |
| `src/geobench/browser/` | The browser of the docs: `records` (`read_records`, `filled`, `missing`) and `fills` (`score_bench`, `bench_maps`: a bench with holes in maps) with `whole_maps` (what the RMSE of such maps cannot see), `gaps` (a record with gaps), `estimates` (one quantity of a profile from the others), `sections` (sections mapped from a few visits) and `alarms` (alarms on a record) |
| `src/geobench/figures/compact.py` | `save_compact_png`: a matplotlib figure as a PNG in 256 colours |
| `src/geobench/figures/altimeters.py` | What figures of maps scored along an altimeter share: `draw_level`, `draw_resolution`, `write_video` |
| `src/geobench/figures/mapping.py` | `mapping_figures`: the four figures of a mapping method (its map beside the truth, that day's error, the error over the period, the spectral score), each as a PNG and as an HTML |
| `src/geobench/tutorials/settings.py` | `read_settings`: the settings of a report's script, from `configs/reports/` |
| `src/geobench/tutorials/balances.py` | Small models of stocks and flows: `Flow`, the rates `first_order` and `mass_action`, `net_change`, `run` (Runge–Kutta), `Belief`, `belief_from` (from other cases) and `fit` |
| `src/geobench/tutorials/benches.py` | How a report puts methods to a bench of the browser: `as_belief`, `period_of`, `score` (errors by part and by split), `judge` (which gains count as a win), `write_bench` |
| `src/geobench/tutorials/sea.py` | Carbon and plankton in sea water: `carbon_constants` and `carbonate_system`, `growth_per_chlorophyll`, `column_production`, `lit_depth`, `daylight` |
| `src/geobench/tutorials/figures.py` | The figure files of a tutorial page: `pack` and `rounded` (numbers), `figure_module` (the drawing code with the shared tools), `with_data`, `write_figures` (the module and a page per figure) |
| `src/geobench/tutorials/inversions.py` | `closed_answer`: mean and covariance of a linear Gaussian inversion |
| `src/geobench/tutorials/ensembles.py` | `member_weights`: the update of an ensemble Kalman filter in the space of its members |
| `src/geobench/tutorials/kernels.py` | Kernels and regression as the tutorials write them, dense and in NumPy: `rbf`, `matern`, `KERNELS`, `kernel_ridge`, `KernelRidge`, `GaussianProcess`, `KernelComponents` (kernel PCA), `typical_distance`, `yearly_waves` |
| `src/geobench/tutorials/grids.py` | `GridPosterior` (the posterior of a law with two or three unknowns, in every cell of a grid), `weighted_quantiles` |
| `src/geobench/tutorials/climate.py` | `SimulatedClimate`: made-up years like those of a daily record, with its season and its memory, whose extremes are known |
| `src/geobench/tutorials/years.py` | A daily record as a table of years by dates (`by_date`), and without its weather (`shuffle_years`) |
| `src/geobench/tutorials/peaks.py` | `peak_grid` and `peak_level`: the posterior of the peaks over a line on a grid, and how far over it a rare one goes |
| `src/geobench/tutorials/storage.py` | `read_stored`: a file of the project's storage, for a record that is not public |
| `src/geobench/tutorials/graphs.py` | Graphs of neighbours: `distances`, `graph`, `pieces` |
| `src/geobench/tutorials/groups.py` | `touching_groups`: the groups of touching pixels in a mask, without the small ones |
| `src/geobench/tutorials/globe.py` | Places as points in space (`on_globe`) and on flat maps in km (`equal_area_map`, `local_map`) |
| `src/geobench/tutorials/pages.py` | `write_page`: a page's module and an HTML file for each figure, in the report and in the browser of the docs |
| `src/geobench/tutorials/runs.py` | `run_jobs` (fits side by side, one thread each), `median_seconds`, `effective_draws`, `rms` |
| `src/geobench/kb/knowledge.py` | `load(root, scenarios)`: the knowledge base's entries and the scenarios, as one dict; the only module that reads the knowledge base's files |
| `src/geobench/kb/runners/` | One runner per kind of sentence (`methane_flux`, `plume_detection`, `mapping`, `detection_curve`, `detector_comparison`, `annual_emissions`, `currents`, `gap_filling`, `forecast`, `attribution`, `series_gaps`, `next_day`, `hot_extremes`, `covariance_features`, `model_run`, `fast_series`, `hidden_path`, `station_maps`, `sea_temperature`, `float_profiles`, `climate_indices`, `plume_tables`, `plume_sightings`, `cable_forecast`, `sea_height`, `sea_sections`, `river_rise`; `held_out_years` is what `next_day`, `hot_extremes`, `station_maps`, `sea_temperature`, `float_profiles`, `climate_indices`, `cable_forecast`, `sea_height` and `sea_sections` share, with its outcome in `plume_tables`, `plume_sightings` and `river_rise`: splits by year and the outcome over the splits): run every variant of a scenario with the plan selection chose, and score it against the truth; `rivals` holds the outcome of a runner whose variants may name another strategy than the plan's |
| `src/geobench/kb/backends/` | The steps of each plan, as a backend runs them: `numpy/` as the knowledge base's notation states them (`statistics.py`: the curves and tests on yes-or-no outcomes, the binned detection fraction the cost batch times among them; `ocean.py`, `gaps.py`, `forecast.py`: currents, gap filling and forecasts; `fields.py`: the season, the departure from the mean of the calendar month, a line in time and the slope of a record of maps; `series.py`: the Kalman smoother of one series, the dense Gaussian process that checks it, and an average that forgets; `features.py`: a covariance as a product of features, by three rules; `stepping.py`: a model stepped, or solved for every step at once; `signals.py`: a series smoothed as one signal; `mapping.py`: optimal interpolation; `scattered.py`: distance weights, and the covariance read from a semivariance; `kernels.py`: regression by a Gaussian process; `profiles.py`: curves through the levels of a profile, and the terms of a polynomial; `search.py`: the bounded search their settings are fitted with; `prediction.py`: a line, a conformal interval, the scores of intervals and distributions, and blocked cross-validation; `extremes.py`: likelihood and L-moment fits, declustering, a lognormal cut off at a threshold, the return period and the probability ratio of a GEV; `switching.py`: the on-off source whose plumes are missed; `clustering.py`: groups by density or by square cell, and how far two groupings agree; `cycling.py`: a Kalman filter cycled over a line of boxes, and the rules that choose which it reads; `alarms.py`: a sum of departures against a limit, and a level that is crossed), `geostack/` by radtrax, plumax, kernellib and gaussx (needs those libraries; `published_maps.py` scores published sea level maps with xrops, which that environment does not have yet; `patch_maps.py` maps a wide ocean in patches and `fallback_maps.py` says where a map has no anomaly, both in the `mapping` environment); `steps.py` is the interface of the methane steps; `numpy/costs.py` holds the strategies the cost batches time (`CASES`: the notation, the inputs a size calls for, a check against a reference); `libraries/costs.py` holds those the knowledge base states with scikit-learn, statsmodels, NumPyro, Optax or Dask (`LIBRARY_CASES`, run in the `libraries` environment, `REQUIRES` naming the module each imports), `libraries/emissions.py` the thinned point process in NumPyro, `libraries/paths.py` two samplers of a hidden path given counts, in NumPyro and JAX, and `libraries/extremes.py` the GEV with a moving location, sampled by HMC in NumPyro, `libraries/regression.py` the small network in scikit-learn, and `libraries/cycling.py` the noise of a cycled filter, learned from its misfits in JAX |

## The package

- Reusable code lives in `src/geobench/`, one concept per subpackage; the public functions and classes have type hints and Google-style docstrings in the `python-style` layout (a one-line summary, the defining equation in Unicode, `Algorithm:` for a method, `Args:` with each name's meaning and symbol, `Returns:`, `Raises:`, `Examples:`) and appear in the capability index.
- Functions take plain arguments (paths as `str | Path`, numbers, arrays) and return values; they do not read configs, environment variables or global state, and do not write files unless that is their job and the path is an argument.
- Randomness comes from a seed or generator the caller passes, seeded from the scenario.
- Every public function or class has a test in `tests/`.

## Reuse before you write

| You are about to write… | Use instead |
|---|---|
| A map, a series, a spectrum, a profile or a score plot in a script, a notebook or a report | `geobench.figures.standard` ([the list by kind of data](../../docs/design/standard_plots.md)) |
| A plume, a random field or another truth in a test, a notebook or a runner | `geobench.worlds.referees` (extend it) |
| The page of a figure, a kernel, a projection or a pool of processes in a report | `geobench.tutorials` |
| Simulated radiance, tracks or soundings | `geobench.worlds.observers` |
| A matched filter, a mask, a flux, a plume test or an interpolation in a runner | `geobench.kb.backends.numpy`, or the `geostack` backend for the linked library code |
| Reading the knowledge base's `kb/` or the scenarios | `geobench.kb.knowledge.load` |
| `random.seed(…)`, `np.random.seed(…)` | an explicit `np.random.default_rng(seed)`, with the seed from the scenario |
| A literal tolerance, seed, grid size or noise level in a runner | a key of the scenario in `configs/scenarios/` |
| A shell script that runs the steps in order | a stage in `dvc.yaml`, run with `dvc repro` |
| A loop calling `jupytext` / `nbconvert` to make `.ipynb` files | `scripts/convert_notebooks.py` (`pixi run notebooks-to-ipynb`) |
| `os.path.join`, string paths | `pathlib.Path` |
| A reference typed into a page | an entry in `references.bib`, cited with `[@key]` |

## Python

`python-style` is the house style. Its general rules hold for the package, the scripts and the notebooks:

- Python 3.12+, `from __future__ import annotations` in every module, type hints on every public function, `X | None` over `Optional`, `pathlib.Path` for filesystem work, specific exceptions with `raise … from …`, ruff with line length 88.
- Every module opens with a docstring saying what it holds, in one or two sentences.
- Docstrings follow the layout in "The package" above; `Examples:` gives two or three cases (typical, edge, composition), and `References:` names the paper (a `references.bib` key) when one defines the method.
- Comments go above the line, never beside it. A mathematical line has its Unicode equation above it (`# ŷ = W x + b`), a long function is split into stages with step headers (`# --- whiten ---`), and every other comment says why, not what.
- Names are descriptive (`posterior_precision`, not `Lam`); the symbol lives only in the equation comment.
- One operation per line, no nested calls that hide an intermediate result.
- One package base error; subclasses are named by what failed.
- Extract only real duplicates (code that must change together); code that merely looks alike stays separate.

Its JAX/Equinox rules apply to code that uses JAX (`kb/backends/geostack/`): jaxtyping with the shared dim vocabulary, einx instead of `axis=` / `.T` / `reshape` / `[:, None]`, lineax for solves, arrays in `eqx.Module`s with `__check_init__` and `eqx.error_if`, `key` keyword-only and last, no silent dtype casts, and the four tests per public forward function (closed-form oracle, hypothesis properties, gradient check, transform invariance).

**CLIs and scripts** use `cyclopts` for arguments and `loguru` for output; never argparse, click, typer, progress `print`s or stdlib `logging`. `scripts/capabilities.py` and `scripts/convert_notebooks.py` still use `argparse`; move them over when you next change them.
