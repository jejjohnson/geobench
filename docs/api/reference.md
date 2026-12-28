# API Reference

The public API of the `geobench` package, by module. The [capability index](capabilities.md) lists the same names with the first sentence of each docstring and is regenerated from the code (`pixi run capabilities`); this page adds the signatures, without the jaxtyping shapes. The docstrings in `src/geobench/` are the full reference.

## The truth: `geobench.worlds.referees`

```python
gaussian_plume.ppm_m_to_kg_per_m2(temperature, pressure) -> float
gaussian_plume.gaussian_plume_column(source_rate, wind_speed, downwind_distance, crosswind_offset, cell_size) -> ndarray
random_field.matern32_covariance(first, second, length_scale, variance) -> ndarray
```

## What an instrument sees: `geobench.worlds.observers`

```python
spectrometer.simulate_scene(column_ppm_m, channels, retrieval_noise, brightness_variation, rng) -> tuple[ndarray, ndarray]
tracks.make_tracks(satellites, tracks_per_satellite, points_per_track, domain_size, rng) -> tuple[ndarray, ndarray]
soundings.make_soundings(overpasses, points_per_overpass, domain_size, rng) -> tuple[ndarray, ndarray]
```

## The knowledge base: `geobench.kb.knowledge`

```python
load(root, scenarios) -> dict
```

`root` is the `kb` folder of geoknowledge (the submodule at `references/geoknowledge/kb`), `scenarios` the folder `configs/scenarios`.

## Runners: `geobench.kb.runners`

Each runner runs every variant of one kind of scenario with the plan the knowledge base's selection chose, and returns one `Outcome` per variant with `passed`, `as_expected` and its own scores.

```python
methane_flux.run_scenario(knowledge_base, scenario, steps=NUMPY_STEPS) -> list[Outcome]
methane_flux.measure_baseline(knowledge_base, scenario, strategy, seeds=8, steps=NUMPY_STEPS) -> list[float]
plume_detection.run_scenario(knowledge_base, scenario) -> list[Outcome]
plume_detection.detection_curve(knowledge_base, scenario, strategy, source_rates, scenes=100) -> list[float]
mapping.run_scenario(knowledge_base, scenario, interpolate=local_optimal_interpolation) -> list[Outcome]
```

## Steps: `geobench.kb.backends`

`numpy/` writes each step as the knowledge base's notation states it; `geostack/` runs the same step with the library it is linked to (radtrax, plumax, kernellib, gaussx), and needs those libraries installed. `steps.Steps` bundles the four steps of the methane flux plan (retrieve, convert, mask, quantify) so a backend can be swapped whole.

```python
numpy.methane.matched_filter(samples, target, valid, passes=3) -> tuple[ndarray, float]
numpy.methane.threshold_mask(field, valid, k=2.0, dilate=3) -> ndarray
numpy.methane.ime_flux(column_mass, mask, wind_speed, cell_size) -> tuple[float, float]
numpy.methane.cross_sectional_flux(column_mass, mask, wind_speed, cell_size, transects=10) -> tuple[float, ndarray]
numpy.detection.peak_exceedance_test(field, false_alarm_rate) -> bool
numpy.detection.connected_excess_test(field, false_alarm_rate, k=2.0, draws=200) -> bool
numpy.mapping.optimal_interpolation(obs_values, obs_locations, grid_locations, length_scale, prior_variance, noise_variance) -> tuple[ndarray, ndarray]
numpy.mapping.local_optimal_interpolation(obs_values, obs_locations, grid_locations, length_scale, prior_variance, noise_variance, neighbours) -> tuple[ndarray, ndarray]
geostack.methane.GEOSTACK_STEPS
geostack.mapping.local_optimal_interpolation(...)  # the same arguments as the NumPy step
```

## The browser of the docs: `geobench.browser`

What the browser shows is read from `configs/browser/` and `results/metrics/browser/`; `.claude/rules/browser.md` says what goes where.

```python
records.read_records(configs, metrics) -> dict
records.filled(entry, metrics) -> Any
records.missing(records, present, waiting) -> list[str]
fills.score_bench(bench, scenario, read) -> dict[str, float]
fills.bench_maps(bench, read) -> dict[str, dict]
```
