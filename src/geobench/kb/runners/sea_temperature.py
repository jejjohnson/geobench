"""The scenarios on a box of daily sea surface temperature maps: what a few patterns see
under a cloud, and the map they forecast."""

from __future__ import annotations

import functools

import numpy as np
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Bool, Float

from geobench.kb.backends.numpy import fields, forecast, gaps
from geobench.kb.runners.held_out_years import (
    Outcome,
    Split,
    require_plan,
    score_splits,
    splits,
)
from geobench.worlds.observers.gridded import DailyMaps


Maps = Float[np.ndarray, "time cell"]
Seen = Bool[np.ndarray, "time cell"]


def _years(maps: DailyMaps) -> np.ndarray:
    days = maps.dates.astype("datetime64[D]") - np.timedelta64(719163, "D")
    return days.astype("datetime64[Y]").astype(int) + 1970


# --- what is under the clouds ---


def fill_by_patterns(
    values: Maps,
    observed: Seen,
    modes: list[int],
    holdout: Entry,
    iterations: int,
    tolerance: float,
    rng: np.random.Generator,
) -> tuple[Maps, int]:
    """Fill the gaps of a season with its leading patterns, as many as best predict
    values hidden under the clouds of other days.

    Args:
        values: The maps; a value that was not observed is never read.
        observed: Where the sky was clear.
        modes: The numbers of patterns to choose from; one number is not chosen.
        holdout: The ``share`` of the clear values hidden to choose, and how many
            ``repeats``.
        iterations: The most passes of the reconstruction.
        tolerance: The relative change of the gaps at which to stop.
        rng: The generator of the order of the days in the holdout.

    Returns:
        The filled maps, and how many patterns filled them.
    """
    known = np.where(observed, values, 0.0)
    # each cell's departure from the mean of its own clear days, zero if it had none
    mean = known.sum(axis=0) / np.maximum(observed.sum(axis=0), 1)
    departures = np.where(observed, values - mean, 0.0)

    def refill(count: int) -> gaps.Refill:
        return functools.partial(
            gaps.eof_reconstruction,
            modes=count,
            iterations=iterations,
            tolerance=tolerance,
        )

    chosen = modes[0]
    if len(modes) > 1:
        # the same hidden cells for every number of patterns
        seed = int(rng.integers(2**32))
        errors = [
            gaps.cloud_shaped_holdout(
                departures,
                observed,
                refill(count),
                holdout["share"],
                holdout["repeats"],
                np.random.default_rng(seed),
            )
            for count in modes
        ]
        chosen = modes[int(np.argmin(errors))]
    return refill(chosen)(departures, observed) + mean, chosen


def _inside(hidden: Bool[np.ndarray, "time y x"]) -> Bool[np.ndarray, "time y x"]:
    # hidden cells whose four neighbours are hidden too, so that a slope there is the
    # fill's own and not the edge of a cloud
    inside = np.zeros_like(hidden)
    inside[:, 1:-1, 1:-1] = (
        hidden[:, 1:-1, 1:-1]
        & hidden[:, :-2, 1:-1]
        & hidden[:, 2:, 1:-1]
        & hidden[:, 1:-1, :-2]
        & hidden[:, 1:-1, 2:]
    )
    return inside


def run_clouds(
    knowledge_base: KnowledgeBase, scenario: Entry, maps: DailyMaps, clear: DailyMaps
) -> list[Outcome]:
    """Hide the maps under the clouds a satellite met on the same days, fill them, and
    compare with what was hidden.

    Args:
        knowledge_base: The entries.
        scenario: The scenario.
        maps: The temperature, with no gaps   [°C].
        clear: The satellite's own maps, read only for where they have a value.
    """
    require_plan(knowledge_base, scenario, ("eof_reconstruction",))
    settings = knowledge_base["eof_reconstruction"]["settings"]
    passes = scenario["iterations"]
    first = int(clear.dates[0] - maps.dates[0])
    window = slice(first, first + clear.dates.size)
    truth = maps.values[window]
    seen = np.isfinite(clear.values)
    slopes = fields.steepness(truth, maps.latitudes, maps.longitudes)
    seasons = np.array_split(np.arange(clear.dates.size), scenario["seasons"])
    fills: dict[tuple[int, ...], list[tuple[np.ndarray, int]]] = {}
    lines, lengths = [], []
    for season in seasons:
        observed = seen[season].reshape(season.size, -1)
        lines.append(
            fields.line_in_time(truth[season].reshape(observed.shape), observed)
        )
        lengths.append(fields.gap_lengths(observed))

    def filled(modes: list[int]) -> list[tuple[np.ndarray, int]]:
        # variants that share their patterns share their fill
        key = tuple(modes)
        if key not in fills:
            rng = np.random.default_rng(scenario["seed"])
            fills[key] = [
                fill_by_patterns(
                    truth[season].reshape(season.size, -1),
                    seen[season].reshape(season.size, -1),
                    modes,
                    scenario["holdout"],
                    passes,
                    settings["tolerance"],
                    rng,
                )
                for season in seasons
            ]
        return fills[key]

    outcomes = []
    for variant in scenario["variants"]:
        errors, line_errors, chosen, steep, line_steep = [], [], [], [], []
        shortest, longest = variant.get("gap_days", [1, np.inf])
        results = filled(variant.get("modes", scenario["modes"]))
        for index, season in enumerate(seasons):
            fill, count = results[index]
            shape = truth[season].shape
            x, line = truth[season].reshape(fill.shape), lines[index]
            # a cell with no clear day all season has nothing to fill it from
            judged = np.isfinite(line) & ~seen[season].reshape(fill.shape)
            slope = slopes[season].reshape(fill.shape)
            front = slope >= np.quantile(slope, 1.0 - scenario["front_share"])
            judged &= (lengths[index] >= shortest) & (lengths[index] <= longest)
            if variant.get("only_front"):
                judged &= front
            errors.append((fill[judged] - x[judged]) ** 2)
            line_errors.append((line[judged] - x[judged]) ** 2)
            chosen.append(count)
            within = _inside(~seen[season]).reshape(fill.shape) & front
            for estimate, kept in ((fill, steep), (line, line_steep)):
                found = fields.steepness(
                    estimate.reshape(shape), maps.latitudes, maps.longitudes
                ).reshape(fill.shape)
                usable = within & np.isfinite(found)
                kept.append((found[usable].sum(), slope[usable].sum()))
        steep_share, line_share = (
            float(np.sum([a for a, _ in kept]) / np.sum([b for _, b in kept]))
            for kept in (steep, line_steep)
        )
        extra = {
            "rmse": float(np.sqrt(np.mean(np.concatenate(errors)))),
            "baseline_rmse": float(np.sqrt(np.mean(np.concatenate(line_errors)))),
            "front_kept": steep_share,
            "baseline_front_kept": line_share,
            "patterns": float(np.median(chosen)),
            "hidden_share": float(1.0 - seen.mean()),
        }
        limits = scenario["expected"]
        if variant.get("judge_front"):
            passed = steep_share >= limits["front_kept_above"]
            outcome = score_splits(variant, errors, line_errors, passed, extra=extra)
        else:
            outcome = score_splits(
                variant,
                errors,
                line_errors,
                skill_above=limits["skill_above"],
                extra=extra,
            )
        outcomes.append(outcome)
    return outcomes


# --- the map ten days ahead ---


def fading_departure(record: Maps, starts: Maps, lead: int) -> Maps:
    """x̂_{t+τ} = ρ x_t in each cell, ρ = Σ_t x_{t+τ} x_t / Σ_t x_t² over the record.

    Examples:
        >>> record = np.array([[4.0], [2.0], [1.0]])
        >>> fading_departure(record, np.array([[6.0]]), 1).tolist()
        [[3.0]]
    """
    before, after = record[:-lead], record[lead:]
    return starts * np.sum(before * after, axis=0) / np.sum(before**2, axis=0)


def _hindcast(
    maps: DailyMaps, scenario: Entry, variant: Entry, split: Split, model: Entry
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # squared errors of the plan and of its rival, start by cell, and the true slopes
    years = _years(maps)
    values = maps.values.reshape(maps.dates.size, -1)
    lead = variant.get("lead_days", model["lead_days"])
    learned = np.flatnonzero(split.before(years))
    learned = learned[-variant.get("training_days", scenario["training_days"]) :]
    # every start and the map it is checked against lie in the held-out years
    held = np.flatnonzero(split.held_out(years))
    begin, verify = held[:-lead], held[lead:]
    season = fields.seasonal_cycle(
        maps.dates[learned], values[learned], maps.dates, scenario["harmonics"]
    )
    departures = values - season
    record = departures[learned]
    fitted = forecast.linear_inverse_model(
        record, model["modes"], model["fit_lag_days"]
    )
    predicted = forecast.forecast(fitted, departures[begin], lead)
    if variant.get("rival") == "fading_departure":
        rival = fading_departure(record, departures[begin], lead)
    else:
        rival = departures[begin]
    slopes = fields.steepness(maps.values[verify], maps.latitudes, maps.longitudes)
    truth = departures[verify]
    return (
        (predicted - truth) ** 2,
        (rival - truth) ** 2,
        slopes.reshape(truth.shape),
    )


def run_forecast(
    knowledge_base: KnowledgeBase, scenario: Entry, maps: DailyMaps
) -> list[Outcome]:
    """Forecast every map of the held-out years from the years before them, and compare
    with keeping today's departure from the season."""
    require_plan(knowledge_base, scenario, ("linear_inverse_model",))
    model = knowledge_base["linear_inverse_model"]["settings"]
    outcomes = []
    for variant in scenario["variants"]:
        errors, rival_errors = [], []
        for split in splits(scenario):
            plan, rival, slopes = _hindcast(maps, scenario, variant, split, model)
            if variant.get("only_front"):
                front = slopes >= np.quantile(slopes, 1.0 - scenario["front_share"])
                plan, rival = plan[front], rival[front]
            errors.append(plan.ravel())
            rival_errors.append(rival.ravel())
        extra = {
            "rmse": float(np.sqrt(np.mean(np.concatenate(errors)))),
            "baseline_rmse": float(np.sqrt(np.mean(np.concatenate(rival_errors)))),
        }
        outcomes.append(
            score_splits(
                variant,
                errors,
                rival_errors,
                skill_above=scenario["expected"]["skill_above"],
                extra=extra,
            )
        )
    return outcomes
