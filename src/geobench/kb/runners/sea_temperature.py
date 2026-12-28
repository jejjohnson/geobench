"""The scenarios on a box of daily sea surface temperature maps: what a few patterns see
under a cloud, and the map they forecast."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable

import numpy as np
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Bool, Float

from geobench.core.fields import FilledMaps, ForecastMaps
from geobench.kb.backends.numpy import fields, forecast, gaps
from geobench.kb.runners.held_out_years import (
    Outcome,
    Split,
    require_plan,
    root_mean_squares,
    score_splits,
    splits,
)
from geobench.worlds.observers.gridded import DailyMaps


Maps = Float[np.ndarray, "time cell"]
Seen = Bool[np.ndarray, "time cell"]
Filled = tuple[Maps, Maps, list[int]]


# --- what is under the clouds ---


def _relaid(observed: Seen, relaid: Entry, rng: np.random.Generator) -> Seen:
    # clear cells to hide: on a share of the days, those under the clouds of a later day
    days = rng.random(observed.shape[0]) < relaid["share_of_days"]
    return gaps.clouds_of_later_days(observed, relaid["days_later"]) & days[:, None]


def run_clouds(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    maps: DailyMaps,
    clear: DailyMaps,
    keep: Callable[[str, FilledMaps], None] | None = None,
) -> list[Outcome]:
    """Hide the maps under the clouds a satellite met on the same days, fill them, and
    compare with what was hidden.

    Args:
        knowledge_base: The entries.
        scenario: The scenario.
        maps: The temperature, with no gaps   [°C].
        clear: The satellite's own maps: where they have a value the sky was clear, and
            one variant is checked against the values themselves   [°C].
        keep: Called with the name and the maps of every variant marked
            ``save_fields``, to save them.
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
        [_relaid(observed[days], scenario["relaid"], rng) for days in seasons]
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
            fill, count = gaps.fill_by_patterns(
                values[days],
                shown[days],
                list(modes),
                scenario["iterations"],
                settings["tolerance"],
                **scenario["holdout"],
                rng=rng,
            )
            fills.append(fill)
            lines.append(fields.line_in_time(values[days], shown[days]))
            counts.append(count)
        return np.concatenate(fills) + base, np.concatenate(lines) + base, counts

    slope = slopes.reshape(cells)
    front = np.concatenate(
        [fields.steepest(slope[days], scenario["front_share"]) for days in seasons]
    )
    inside = fields.surrounded(~seen) & front.reshape(truth.shape)

    def front_kept(estimate: Maps) -> float:
        return fields.slope_kept(
            estimate.reshape(truth.shape),
            slopes,
            inside,
            maps.latitudes,
            maps.longitudes,
        )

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
        if keep is not None and variant.get("save_fields"):
            given = observed & ~relaid if readings else observed
            keep(
                variant["id"],
                FilledMaps(
                    days=clear.dates,
                    splits=np.repeat(
                        np.arange(1, len(seasons) + 1), [days.size for days in seasons]
                    ),
                    latitudes=maps.latitudes,
                    longitudes=maps.longitudes,
                    prediction=fill.reshape(truth.shape),
                    rival=line.reshape(truth.shape),
                    reference=checked.reshape(truth.shape),
                    seen=given.reshape(truth.shape),
                    judged=judged.reshape(truth.shape),
                ),
            )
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
            **root_mean_squares(errors, line_errors),
            "patterns": float(np.median(counts)),
            "hidden_share": float(1.0 - seen.mean()),
        }
        if not readings and not {"gap_days", "clear_share_above"} & variant.keys():
            # the slope is of the whole hidden front, and not of a choice of its cells;
            # the satellite's own maps have gaps, and so no slope to compare with
            extra["front_kept"] = front_kept(fill)
            extra["baseline_front_kept"] = front_kept(line)
        if variant.get("judge_front"):
            passed = extra["front_kept"] >= limits["front_kept_above"]
            outcome = score_splits(variant, errors, line_errors, passed, extra=extra)
        else:
            above = limits["skill_above"]
            outcome = score_splits(
                variant,
                errors,
                line_errors,
                skill_above=above,
                margin_spreads=limits["margin_spreads"],
                extra=extra,
            )
        outcomes.append(outcome)
    return outcomes


# --- the map ten days ahead ---


@dataclasses.dataclass(frozen=True)
class _Hindcast:
    # the forecasts of one split, start by cell: departures from the season of the day
    # each is for, that season, and which days they start from and are for
    predicted: Maps
    rival: Maps
    truth: Maps
    season: Maps
    begin: np.ndarray
    verify: np.ndarray


def _hindcast(
    maps: DailyMaps, scenario: Entry, variant: Entry, split: Split, model: Entry
) -> _Hindcast:
    years = maps.years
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
        rival = forecast.fading_departure(record, departures[begin], lead)
    else:
        rival = departures[begin]
    truth = departures[verify]
    return _Hindcast(predicted, rival, truth, season[verify], begin, verify)


def _full_maps(maps: DailyMaps, hindcasts: list[_Hindcast]) -> ForecastMaps:
    # the season of the target day goes back in: a front is a feature of the temperature
    def joined(name: str) -> np.ndarray:
        parts = [getattr(cast, name) + cast.season for cast in hindcasts]
        return np.concatenate(parts).reshape(-1, *maps.values.shape[1:])

    counts = [cast.begin.size for cast in hindcasts]
    return ForecastMaps(
        starts=maps.dates[np.concatenate([cast.begin for cast in hindcasts])],
        targets=maps.dates[np.concatenate([cast.verify for cast in hindcasts])],
        splits=np.repeat(np.arange(1, len(counts) + 1), counts),
        latitudes=maps.latitudes,
        longitudes=maps.longitudes,
        prediction=joined("predicted"),
        rival=joined("rival"),
        reference=joined("truth"),
    )


def run_forecast(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    maps: DailyMaps,
    keep: Callable[[str, ForecastMaps], None] | None = None,
) -> list[Outcome]:
    """Forecast every map of the held-out years from the years before them, and compare
    with keeping today's departure from the season.

    Args:
        knowledge_base: The entries.
        scenario: The scenario.
        maps: The temperature, with no gaps   [°C].
        keep: Called with the name and the maps of every variant marked
            ``save_fields``, to save them.
    """
    require_plan(knowledge_base, scenario, ("linear_inverse_model",))
    model = knowledge_base["linear_inverse_model"]["settings"]
    outcomes = []
    for variant in scenario["variants"]:
        errors, rival_errors = [], []
        hindcasts = [
            _hindcast(maps, scenario, variant, split, model)
            for split in splits(scenario)
        ]
        if keep is not None and variant.get("save_fields"):
            keep(variant["id"], _full_maps(maps, hindcasts))
        for cast in hindcasts:
            plan = (cast.predicted - cast.truth) ** 2
            rival = (cast.rival - cast.truth) ** 2
            if variant.get("only_front"):
                true_maps = maps.values[cast.verify]
                slopes = fields.steepness(true_maps, maps.latitudes, maps.longitudes)
                slopes = slopes.reshape(plan.shape)
                front = slopes >= np.quantile(slopes, 1.0 - scenario["front_share"])
                plan, rival = plan[front], rival[front]
            errors.append(plan.ravel())
            rival_errors.append(rival.ravel())
        extra = root_mean_squares(errors, rival_errors)
        outcomes.append(
            score_splits(
                variant,
                errors,
                rival_errors,
                skill_above=scenario["expected"]["skill_above"],
                margin_spreads=scenario["expected"]["margin_spreads"],
                extra=extra,
            )
        )
    return outcomes
