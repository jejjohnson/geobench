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
Filled = tuple[Maps, Maps, list[int]]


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


def _other_clouds(observed: Seen, relaid: Entry, rng: np.random.Generator) -> Seen:
    # clear cells to hide: on a share of the days, those under the clouds of a later day
    later = ~np.roll(observed, -relaid["days_later"], axis=0)
    days = rng.random(observed.shape[0]) < relaid["share_of_days"]
    return observed & later & days[:, None]


def run_clouds(
    knowledge_base: KnowledgeBase, scenario: Entry, maps: DailyMaps, clear: DailyMaps
) -> list[Outcome]:
    """Hide the maps under the clouds a satellite met on the same days, fill them, and
    compare with what was hidden.

    Args:
        knowledge_base: The entries.
        scenario: The scenario.
        maps: The temperature, with no gaps   [°C].
        clear: The satellite's own maps: where they have a value the sky was clear, and
            one variant is checked against the values themselves   [°C].
    """
    require_plan(knowledge_base, scenario, ("eof_reconstruction",))
    settings = knowledge_base["eof_reconstruction"]["settings"]
    first = int(clear.dates[0] - maps.dates[0])
    window = slice(first, first + clear.dates.size)
    truth = maps.values[window]
    seen = np.isfinite(clear.values)
    slopes = fields.steepness(truth, maps.latitudes, maps.longitudes)
    seasons = np.array_split(np.arange(clear.dates.size), scenario["seasons"])
    cells = (clear.dates.size, -1)
    observed = seen.reshape(cells)
    # the season of the years before, which a variant takes out of the maps first
    past = maps.dates < clear.dates[0]
    known_season = fields.seasonal_cycle(
        maps.dates[past],
        maps.values[past].reshape(past.sum(), -1),
        clear.dates,
        scenario["harmonics"],
    )
    lengths = np.concatenate([fields.gap_lengths(observed[days]) for days in seasons])

    rng = np.random.default_rng(scenario["seed"])
    relaid = np.concatenate(
        [_other_clouds(observed[days], scenario["relaid"], rng) for days in seasons]
    )

    @functools.cache
    def filled(modes: tuple[int, ...], season_out: bool, readings: bool) -> Filled:
        # the patterns' maps and the line's; variants that share them share the work
        rng = np.random.default_rng(scenario["seed"])
        base = known_season if season_out else np.zeros_like(known_season)
        # the maps under the day's clouds, or the satellite's readings under others
        source, shown = (
            (clear.values, observed & ~relaid) if readings else (truth, observed)
        )
        values = source.reshape(cells) - base
        fills, lines, counts = [], [], []
        for days in seasons:
            fill, count = fill_by_patterns(
                values[days],
                shown[days],
                list(modes),
                scenario["holdout"],
                scenario["iterations"],
                settings["tolerance"],
                rng,
            )
            fills.append(fill)
            lines.append(fields.line_in_time(values[days], shown[days]))
            counts.append(count)
        return np.concatenate(fills) + base, np.concatenate(lines) + base, counts

    slope = slopes.reshape(cells)
    front = np.concatenate(
        [
            slope[days] >= np.quantile(slope[days], 1.0 - scenario["front_share"])
            for days in seasons
        ]
    )
    inside = _inside(~seen).reshape(cells) & front

    def front_kept(estimate: Maps) -> float:
        # the estimate's mean slope along the hidden front, over the true one
        found = fields.steepness(
            estimate.reshape(truth.shape), maps.latitudes, maps.longitudes
        ).reshape(cells)
        usable = inside & np.isfinite(found)
        return float(found[usable].sum() / slope[usable].sum())

    limits = scenario["expected"]
    outcomes = []
    for variant in scenario["variants"]:
        readings = variant.get("satellite_readings", False)
        fill, line, counts = filled(
            tuple(variant.get("modes", scenario["modes"])),
            variant.get("season_out", False),
            readings,
        )
        # a cell with no clear day all season has nothing to fill it from
        judged = np.isfinite(line) & (relaid if readings else ~observed)
        checked = (clear.values if readings else truth).reshape(cells)
        if "gap_days" in variant:
            shortest, longest = variant["gap_days"]
            judged &= (lengths >= shortest) & (lengths <= longest)
        share = observed.mean(axis=1, keepdims=True)
        judged &= share >= variant.get("clear_share_above", 0.0)
        if variant.get("only_front"):
            judged &= front
        errors, line_errors = (
            [((found - checked) ** 2)[days][judged[days]] for days in seasons]
            for found in (fill, line)
        )
        extra = {
            "rmse": float(np.sqrt(np.mean(np.concatenate(errors)))),
            "baseline_rmse": float(np.sqrt(np.mean(np.concatenate(line_errors)))),
            "patterns": float(np.median(counts)),
            "hidden_share": float(1.0 - seen.mean()),
        }
        if not readings:
            # the satellite's own maps have gaps, and so no slope to compare with
            extra["front_kept"] = front_kept(fill)
            extra["baseline_front_kept"] = front_kept(line)
        if variant.get("judge_front"):
            passed = extra["front_kept"] >= limits["front_kept_above"]
            outcome = score_splits(variant, errors, line_errors, passed, extra=extra)
        else:
            above = limits["skill_above"]
            outcome = score_splits(
                variant, errors, line_errors, skill_above=above, extra=extra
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
    learned = learned[-scenario["training_days"] :]
    # every start and the map it is checked against lie in the held-out years
    held = np.flatnonzero(split.held_out(years))
    begin, verify = held[:-lead], held[lead:]
    season = fields.seasonal_cycle(
        maps.dates[learned], values[learned], maps.dates, scenario["harmonics"]
    )
    departures = values - season
    record = departures[learned]
    fitted = forecast.linear_inverse_model(
        record[-variant.get("rhythm_days", len(record)) :],
        variant.get("modes", model["modes"]),
        model["fit_lag_days"],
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
