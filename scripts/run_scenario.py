"""Run one scenario of the bench and write its metrics and its per-draw values.

The DVC stage ``kb_scenario@<scenario>`` runs this with the NumPy backend, and
``kb_geostack@<scenario>`` with the GeoStack one; ``pixi run bench <scenario>``
runs it by hand.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Literal

import cyclopts
import numpy as np
from loguru import logger

from geobench.core import record
from geobench.core.fields import (
    AlarmedSeries,
    EstimatedReadings,
    FilledMaps,
    FilledSeries,
    ForecastMaps,
    MappedSections,
    write_columns,
    write_fields,
    write_filled,
    write_sections,
)
from geobench.kb import knowledge
from geobench.kb.backends.geostack import mapping as geostack_mapping
from geobench.kb.backends.geostack.methane import GEOSTACK_STEPS
from geobench.kb.runners import (
    annual_emissions,
    attribution,
    cable_forecast,
    climate_indices,
    covariance_features,
    currents,
    detection_curve,
    detector_comparison,
    fast_series,
    float_profiles,
    forecast,
    gap_filling,
    hidden_path,
    hot_extremes,
    mapping,
    methane_flux,
    model_run,
    next_day,
    plume_detection,
    plume_sightings,
    plume_tables,
    river_rise,
    sea_height,
    sea_sections,
    sea_temperature,
    series_gaps,
    station_maps,
)
from geobench.worlds.observers.argo import Profile, read_float
from geobench.worlds.observers.cable import read_dated_transport
from geobench.worlds.observers.drifters import read_drift
from geobench.worlds.observers.gridded import DailyMaps, read_daily_maps
from geobench.worlds.observers.indices import read_indices
from geobench.worlds.observers.looks import read_next_looks
from geobench.worlds.observers.plumes import PlumeTable, read_plumes
from geobench.worlds.observers.rivers import read_gauge
from geobench.worlds.observers.station import (
    StationNetwork,
    StationRecord,
    read_global_temperature,
    read_network,
    read_station,
)


REPOSITORY = Path(__file__).resolve().parent.parent
KNOWLEDGE_BASE = REPOSITORY / "references" / "geoknowledge" / "kb"
SCENARIOS = REPOSITORY / "configs" / "scenarios"
METRICS = REPOSITORY / "results" / "metrics" / "kb"
PLOTS = REPOSITORY / "results" / "figures" / "kb"
RECORDS = REPOSITORY / "data" / "raw"
PREDICTIONS = REPOSITORY / "results" / "predictions" / "kb"

app = cyclopts.App(help="Run one scenario of the bench and write its results.")


def _measure_methane(
    knowledge_base: dict, scenario: dict, **backend: Any
) -> tuple[dict, list]:
    measure = scenario["measure"]
    metrics: dict[str, float] = {}
    rows: list[dict] = []
    for strategy in measure["strategies"]:
        errors = methane_flux.measure_baseline(
            knowledge_base, scenario, strategy, seeds=measure["seeds"], **backend
        )
        prefix = f"measure.{strategy}.relative_error"
        metrics |= record.summary_metrics(prefix, errors)
        rows += [
            {"strategy": strategy, "seed": seed, "relative_error": error}
            for seed, error in enumerate(errors)
        ]
    return metrics, rows


def _measure_detection(knowledge_base: dict, scenario: dict) -> tuple[dict, list]:
    measure = scenario["measure"]
    rates = [float(rate) for rate in measure["source_rates_kg_per_h"]]
    metrics: dict[str, float] = {}
    rows: list[dict] = []
    for strategy in measure["strategies"]:
        found = plume_detection.detection_curve(
            knowledge_base, scenario, strategy, rates, scenes=measure["scenes"]
        )
        for rate, share in zip(rates, found, strict=True):
            metrics[f"measure.{strategy}.detection_rate.{rate:g}"] = share
            rows.append(
                {"strategy": strategy, "source_rate_kg_per_h": rate, "rate": share}
            )
        metrics[f"measure.{strategy}.scenes"] = float(measure["scenes"])
        # False alarms: the same test on scenes with no source at all.
        empty = measure["false_alarm_scenes"]
        (false_alarm_rate,) = plume_detection.detection_curve(
            knowledge_base, scenario, strategy, [0.0], scenes=empty
        )
        metrics[f"measure.{strategy}.false_alarm_rate"] = false_alarm_rate
        metrics[f"measure.{strategy}.false_alarm_scenes"] = float(empty)
    return metrics, rows


def _measure_curves(knowledge_base: dict, scenario: dict) -> tuple[dict, list]:
    found = detection_curve.measure_curves(knowledge_base, scenario)
    metrics: dict[str, float] = {}
    rows: list[dict] = []
    for strategy, errors in found.items():
        metrics |= record.summary_metrics(f"measure.{strategy}.curve_error", errors)
        rows += [
            {"strategy": strategy, "year": year, "curve_error": error}
            for year, error in enumerate(errors)
        ]
    return metrics, rows


def _measure_comparison(knowledge_base: dict, scenario: dict) -> tuple[dict, list]:
    found = detector_comparison.measure_tests(knowledge_base, scenario)
    metrics: dict[str, float] = {}
    rows: list[dict] = []
    studies = float(scenario["studies"]["count"])
    for strategy, rates in found.items():
        metrics[f"measure.{strategy}.power"] = rates["power"]
        metrics[f"measure.{strategy}.false_rate"] = rates["false_rate"]
        metrics[f"measure.{strategy}.studies"] = studies
        rows.append({"strategy": strategy, **rates})
    return metrics, rows


def _measure_currents(knowledge_base: dict, scenario: dict) -> tuple[dict, list]:
    found = currents.measure_skill(knowledge_base, scenario)
    metrics = {
        f"measure.{strategy}.skill.{variant}": skill
        for strategy, by_variant in found.items()
        for variant, skill in by_variant.items()
    }
    rows = [
        {"strategy": strategy, "variant": variant, "skill": skill}
        for strategy, by_variant in found.items()
        for variant, skill in by_variant.items()
    ]
    return metrics, rows


def _measure_gaps(knowledge_base: dict, scenario: dict) -> tuple[dict, list]:
    found = gap_filling.measure_estimates(knowledge_base, scenario)
    metrics = {
        f"measure.{strategy}.ratio.{variant}": ratio
        for strategy, by_variant in found.items()
        for variant, ratio in by_variant.items()
    }
    rows = [
        {"strategy": strategy, "variant": variant, "ratio": ratio}
        for strategy, by_variant in found.items()
        for variant, ratio in by_variant.items()
    ]
    return metrics, rows


def _measure_features(knowledge_base: dict, scenario: dict) -> tuple[dict, list]:
    found = covariance_features.measure_errors(scenario)
    metrics = {
        f"measure.{strategy}.largest_error.{variant}": error
        for strategy, by_variant in found.items()
        for variant, error in by_variant.items()
    }
    rows = [
        {"strategy": strategy, "variant": variant, "largest_error": error}
        for strategy, by_variant in found.items()
        for variant, error in by_variant.items()
    ]
    stated = covariance_features.stated_variance(scenario)
    prefix = "measure.bayesian_fourier_features.at_the_stated_setting"
    metrics |= {f"{prefix}.{name}": value for name, value in stated.items()}
    return metrics, rows


def _measure_draws(knowledge_base: dict, scenario: dict) -> tuple[dict, list]:
    found = hidden_path.measure_draws(scenario)
    metrics = {
        f"measure.{strategy}.{name}.{days}_days": value
        for strategy, by_days in found.items()
        for days, numbers in by_days.items()
        for name, value in numbers.items()
    }
    rows = [
        {"strategy": strategy, "days": days, **numbers}
        for strategy, by_days in found.items()
        for days, numbers in by_days.items()
    ]
    return metrics, rows


def _run_series_gaps(knowledge_base: dict, scenario: dict) -> list:
    # a real record, which the stage record@<record> downloads
    folder = RECORDS / scenario["record"]
    dates, values = read_dated_transport(sorted(folder.iterdir()))
    days = (dates - dates[0]).astype(float)
    calendar = np.array([date.toordinal() for date in dates.tolist()])

    def keep(variant: str, series: FilledSeries) -> None:
        dated = dataclasses.replace(series, days=calendar)
        write_columns(PREDICTIONS / scenario["id"] / f"{variant}.nc", dated)

    return series_gaps.run_scenario(knowledge_base, scenario, days, values, keep)


def _run_cable_forecast(knowledge_base: dict, scenario: dict) -> list:
    folder = RECORDS / scenario["record"]
    dates, values = read_dated_transport(sorted(folder.iterdir()))
    return cable_forecast.run_scenario(knowledge_base, scenario, dates, values)


def _station(scenario: dict) -> StationRecord:
    (path,) = (RECORDS / scenario["record"]).glob("*.csv")
    return read_station(path)


def _run_station_interval(knowledge_base: dict, scenario: dict) -> list:
    return next_day.run_interval(knowledge_base, scenario, _station(scenario))


def _run_station_rain(knowledge_base: dict, scenario: dict) -> list:
    return next_day.run_rain(knowledge_base, scenario, _station(scenario))


def _run_station_network(knowledge_base: dict, scenario: dict) -> list:
    return next_day.run_network(knowledge_base, scenario, _station(scenario))


def _run_station_hottest_day(knowledge_base: dict, scenario: dict) -> list:
    (path,) = (RECORDS / scenario["record"]).glob("*.zip")
    return hot_extremes.run_hottest_day(
        knowledge_base, scenario, _station(scenario), *read_global_temperature(path)
    )


def _run_station_hot_years(knowledge_base: dict, scenario: dict) -> list:
    return hot_extremes.run_hot_years(knowledge_base, scenario, _station(scenario))


def _network(scenario: dict) -> StationNetwork:
    folder = RECORDS / scenario["record"]
    return read_network(
        folder / "stations.csv", folder / "ghcnd-stations.txt", **scenario["network"]
    )


def _run_network_map(knowledge_base: dict, scenario: dict) -> list:
    return station_maps.run_map(knowledge_base, scenario, _network(scenario))


def _run_network_split(knowledge_base: dict, scenario: dict) -> list:
    return station_maps.run_split(knowledge_base, scenario, _network(scenario))


def _run_network_rain(knowledge_base: dict, scenario: dict) -> list:
    return station_maps.run_yearly_rain(knowledge_base, scenario, _network(scenario))


def _sea_maps(
    scenario: dict, product: str, variable: str, days_apart: int | None = 1
) -> DailyMaps:
    paths = (RECORDS / scenario["record"]).glob(f"{product}_*.dods")
    return read_daily_maps(paths, variable, scenario["lowest"], days_apart)


def _run_sea_clouds(knowledge_base: dict, scenario: dict) -> list:
    maps = _sea_maps(scenario, "oisst", "sst")
    clear = _sea_maps(scenario, "modis", "sstMasked")

    def keep(variant: str, fields: FilledMaps) -> None:
        write_filled(PREDICTIONS / scenario["id"] / f"{variant}.nc", fields)

    return sea_temperature.run_clouds(knowledge_base, scenario, maps, clear, keep)


def _run_sea_forecast(knowledge_base: dict, scenario: dict) -> list:
    maps = _sea_maps(scenario, "oisst", "sst")

    def keep(variant: str, fields: ForecastMaps) -> None:
        write_fields(PREDICTIONS / scenario["id"] / f"{variant}.nc", fields)

    return sea_temperature.run_forecast(knowledge_base, scenario, maps, keep)


def _height_box(scenario: dict) -> sea_height.HeightBox:
    apart = scenario["full_current_every_days"]
    return sea_height.HeightBox(
        _sea_maps(scenario, "sla", "sla"),
        _sea_maps(scenario, "ugos", "ugos", apart),
        _sea_maps(scenario, "vgos", "vgos", apart),
    )


def _temperature_beside(scenario: dict, product: str, variable: str) -> DailyMaps:
    beside = {"record": scenario["beside"], "lowest": scenario["lowest_temperature"]}
    return _sea_maps(beside, product, variable)


def _run_sea_buoys(knowledge_base: dict, scenario: dict) -> list:
    path = RECORDS / scenario["record"] / "drifters.csv"
    lengths = {
        variant.get("hours", scenario["hours"]) for variant in scenario["variants"]
    }
    drifts = {hours: read_drift(path, hours) for hours in lengths}
    return sea_height.run_buoys(knowledge_base, scenario, _height_box(scenario), drifts)


def _run_sea_carried(knowledge_base: dict, scenario: dict) -> list:
    return sea_height.run_carried(
        knowledge_base,
        scenario,
        _height_box(scenario),
        _temperature_beside(scenario, "oisst", "sst"),
        _temperature_beside(scenario, "modis", "sstMasked"),
    )


def _run_sea_shared_patterns(knowledge_base: dict, scenario: dict) -> list:
    return sea_height.run_shared_patterns(
        knowledge_base,
        scenario,
        _height_box(scenario),
        _temperature_beside(scenario, "oisst", "sst"),
    )


def _keep_sections(scenario: dict) -> sea_sections.Keep:
    def keep(variant: str, mapped: MappedSections) -> None:
        write_sections(PREDICTIONS / scenario["id"] / f"{variant}.nc", mapped)

    return keep


def _run_sea_noise(knowledge_base: dict, scenario: dict) -> list:
    maps = _sea_maps(scenario, "sla", "sla", None)
    keep = _keep_sections(scenario)
    return sea_sections.run_noise(knowledge_base, scenario, maps, keep)


def _run_sea_visits(knowledge_base: dict, scenario: dict) -> list:
    maps = _sea_maps(scenario, "sla", "sla", None)
    keep = _keep_sections(scenario)
    return sea_sections.run_visits(knowledge_base, scenario, maps, keep)


def _profiles(scenario: dict) -> list[Profile]:
    (path,) = (RECORDS / scenario["record"]).glob("*_prof.nc")
    return read_float(path, scenario["flags"])


def _run_float_depths(knowledge_base: dict, scenario: dict) -> list:
    return float_profiles.run_depths(knowledge_base, scenario, _profiles(scenario))


def _run_float_salinity(knowledge_base: dict, scenario: dict) -> list:
    def keep(variant: str, estimates: EstimatedReadings) -> None:
        write_columns(PREDICTIONS / scenario["id"] / f"{variant}.nc", estimates)

    profiles = _profiles(scenario)
    return float_profiles.run_salinity(knowledge_base, scenario, profiles, keep)


def _run_climate_forecast(knowledge_base: dict, scenario: dict) -> list:
    record = read_indices(RECORDS / scenario["record"])
    return climate_indices.run_index_forecast(knowledge_base, scenario, record)


def _run_climate_response(knowledge_base: dict, scenario: dict) -> list:
    record = read_indices(RECORDS / scenario["record"])
    return climate_indices.run_index_response(knowledge_base, scenario, record)


def _plumes(scenario: dict) -> tuple[PlumeTable, PlumeTable]:
    folder = RECORDS / scenario["record"]
    names = ("flights_2019.csv", "flights_2020_2021.csv")
    first, later = (read_plumes(folder / name) for name in names)
    return first, later


def _run_plume_grouping(knowledge_base: dict, scenario: dict) -> list:
    return plume_tables.run_grouping(knowledge_base, scenario, *_plumes(scenario))


def _run_plume_sizes(knowledge_base: dict, scenario: dict) -> list:
    return plume_tables.run_sizes(knowledge_base, scenario, *_plumes(scenario))


def _run_plume_seen_again(knowledge_base: dict, scenario: dict) -> list:
    folder = RECORDS / scenario["record"]
    distances = {
        variant.get("grouped_within_m", scenario["grouped_within_m"])
        for variant in scenario["variants"]
    }
    looks = {
        distance: read_next_looks(folder, distance, scenario["kept_plumes"])
        for distance in distances
    }
    return plume_sightings.run_seen_again(knowledge_base, scenario, looks)


def _run_river_rise(knowledge_base: dict, scenario: dict) -> list:
    (path,) = (RECORDS / scenario["record"]).glob("*.zip")
    gauges = {
        name: read_gauge(path, **gauge) for name, gauge in scenario["gauges"].items()
    }

    def keep(variant: str, series: AlarmedSeries) -> None:
        write_columns(PREDICTIONS / scenario["id"] / f"{variant}.nc", series)

    return river_rise.run_rise(knowledge_base, scenario, gauges, keep)


RUNNERS = {
    "methane": methane_flux.run_scenario,
    "detection": plume_detection.run_scenario,
    "mapping": mapping.run_scenario,
    "detection_curve": detection_curve.run_scenario,
    "detector_comparison": detector_comparison.run_scenario,
    "annual_emissions": annual_emissions.run_scenario,
    "currents": currents.run_scenario,
    "gap_filling": gap_filling.run_scenario,
    "forecast": forecast.run_scenario,
    "attribution": attribution.run_scenario,
    "series_gaps": _run_series_gaps,
    "cable_forecast": _run_cable_forecast,
    "covariance_features": covariance_features.run_scenario,
    "model_run": model_run.run_scenario,
    "fast_series": fast_series.run_scenario,
    "hidden_path": hidden_path.run_scenario,
    "station_interval": _run_station_interval,
    "station_rain": _run_station_rain,
    "station_network": _run_station_network,
    "station_hottest_day": _run_station_hottest_day,
    "station_hot_years": _run_station_hot_years,
    "network_map": _run_network_map,
    "network_split": _run_network_split,
    "network_rain": _run_network_rain,
    "sea_clouds": _run_sea_clouds,
    "sea_forecast": _run_sea_forecast,
    "sea_buoys": _run_sea_buoys,
    "sea_carried": _run_sea_carried,
    "sea_shared_patterns": _run_sea_shared_patterns,
    "sea_noise": _run_sea_noise,
    "sea_visits": _run_sea_visits,
    "float_depths": _run_float_depths,
    "float_salinity": _run_float_salinity,
    "climate_forecast": _run_climate_forecast,
    "climate_response": _run_climate_response,
    "plume_grouping": _run_plume_grouping,
    "plume_sizes": _run_plume_sizes,
    "plume_seen_again": _run_plume_seen_again,
    "river_rise": _run_river_rise,
}
# The runners on a real record that share one outcome, by the start of their names.
STATION_RUNNERS = (
    "station_",
    "network_",
    "sea_",
    "float_",
    "climate_",
    "plume_",
    "cable_",
    "river_",
)
# The strategy each scenario on a real record measures, unless a variant names its own.
STATION_STRATEGIES = {
    "station_interval": "split_conformal_interval",
    "station_network": "multilayer_perceptron_regression",
    "station_hottest_day": "maximum_likelihood",
    "station_hot_years": "runs_declustering",
    "network_map": "optimal_interpolation",
    "network_split": "blocked_cross_validation",
    "network_rain": "gaussian_process_regression",
    "sea_clouds": "eof_reconstruction",
    "sea_forecast": "linear_inverse_model",
    "sea_buoys": "f_plane_geostrophy",
    "sea_carried": "semi_lagrangian_advection",
    "sea_shared_patterns": "eof_reconstruction",
    "sea_noise": "noise_from_misfits",
    "sea_visits": "visits_that_shrink_the_error",
    "float_depths": "cubic_spline_interpolation",
    "float_salinity": "gaussian_process_regression",
    "climate_forecast": "linear_inverse_model",
    "climate_response": "ordinary_least_squares",
    "plume_grouping": "density_clustering",
    "plume_sizes": "maximum_likelihood",
    "cable_forecast": "exponential_smoothing",
    "river_rise": "cusum_change_point",
}
MEASURES = {
    "methane": _measure_methane,
    "detection": _measure_detection,
    "detection_curve": _measure_curves,
    "detector_comparison": _measure_comparison,
    "currents": _measure_currents,
    "gap_filling": _measure_gaps,
    "covariance_features": _measure_features,
    "hidden_path": _measure_draws,
}


def _station_skills(entry: dict, outcomes: list) -> dict[str, float]:
    metrics = {}
    for variant, outcome in zip(entry["variants"], outcomes, strict=True):
        if variant.get("rival") in ("process", "the_plan", "the_one_radius"):
            # the plan against itself, which says nothing of the strategy's skill
            continue
        strategy = variant.get("strategy") or STATION_STRATEGIES[entry["runner"]]
        metrics[f"measure.{strategy}.skill.{outcome.variant}"] = outcome.skill
    if "interval" in entry["expected"]:
        prefix = f"measure.{STATION_STRATEGIES[entry['runner']]}"
        metrics[f"{prefix}.coverage"] = outcomes[0].extra["coverage"]
        metrics[f"{prefix}.interval"] = float(entry["expected"]["interval"])
    return metrics


def _measured_by_the_variants(entry: dict, outcomes: list) -> dict[str, float]:
    # A runner whose variants already repeat the plan over many draws: its baseline
    # (the first variant) is what the knowledge base reads, under the strategy's name.
    baseline = outcomes[0]
    # Where the variants name rival strategies, each is read under its own name.
    rivals = {
        "model_run": ("relative_error", "end_error"),
        "fast_series": ("variance_gap", "variance_gap"),
    }
    if entry["runner"] in rivals:
        score, name = rivals[entry["runner"]]
        return {
            f"measure.{o.strategy}.{name}.{o.variant}": o.numbers[score]
            for o in outcomes
        }
    if entry["runner"].startswith(STATION_RUNNERS):
        return _station_skills(entry, outcomes)
    if entry["runner"] == "annual_emissions":
        prefix = "measure.thinned_marked_point_process"
        metrics = record.summary_metrics(f"{prefix}.relative_error", baseline.errors)
    elif entry["runner"] == "attribution":
        prefix = "measure.gev_probability_ratio"
        metrics = record.summary_metrics(f"{prefix}.log_error", baseline.errors)
    elif entry["runner"] == "series_gaps":
        prefix = "measure.kalman_smoother"
        metrics = {f"{prefix}.skill.{o.variant}": o.skill for o in outcomes}
    else:
        return {}
    metrics[f"{prefix}.coverage"] = baseline.coverage
    metrics[f"{prefix}.interval"] = float(entry["expected"]["interval"])
    return metrics


# What each runner takes in place of its NumPy steps; the detection runner has no
# GeoStack backend yet. The libraries come from the pixi environment `geostack`.
GEOSTACK = {
    "methane": {"steps": GEOSTACK_STEPS},
    "mapping": {"interpolate": geostack_mapping.local_optimal_interpolation},
}


@app.default
def run(scenario: str, backend: Literal["numpy", "geostack"] = "numpy") -> None:
    """Run every variant of a scenario, and its measurements if it asks for any.

    Writes ``results/metrics/kb/<scenario>.json`` and
    ``results/figures/kb/<scenario>.csv``, under a ``geostack/`` folder of each for
    the GeoStack backend.

    Args:
        scenario: The scenario's id, the name of its file in ``configs/scenarios``.
        backend: Who runs the steps: the NumPy notation, or the GeoStack libraries.

    Raises:
        ValueError: If the scenario's runner has no GeoStack backend.
    """
    knowledge_base = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)
    entry = knowledge_base[scenario]
    steps: dict[str, Any] = {}
    metrics_folder, plots_folder = METRICS, PLOTS
    if backend == "geostack":
        if entry["runner"] not in GEOSTACK:
            raise ValueError(f"the {entry['runner']} runner has no GeoStack backend")
        steps = GEOSTACK[entry["runner"]]
        metrics_folder, plots_folder = METRICS / "geostack", PLOTS / "geostack"
    outcomes = RUNNERS[entry["runner"]](knowledge_base, entry, **steps)
    for outcome in outcomes:
        note = "" if outcome.as_expected else "  (not as expected)"
        logger.info(f"{outcome.variant}: {outcome.summary}{note}")
    metrics = record.outcome_metrics(outcomes)
    metrics |= _measured_by_the_variants(entry, outcomes)
    rows = [{"variant": outcome.variant, **outcome.scores()} for outcome in outcomes]
    if "measure" in entry:
        measured, rows = MEASURES[entry["runner"]](knowledge_base, entry, **steps)
        metrics |= measured
    record.write_metrics(metrics_folder / f"{scenario}.json", metrics)
    record.write_rows(plots_folder / f"{scenario}.csv", rows)
    expected = int(metrics["as_expected"])
    logger.info(f"{scenario}: {expected} of {len(outcomes)} variants as expected")


if __name__ == "__main__":
    app()
