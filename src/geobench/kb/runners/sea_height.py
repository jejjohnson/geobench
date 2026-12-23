"""The scenarios on a box of daily sea surface height and temperature: the currents the
height gives, against buoys that drifted through; the temperature those currents carry;
and the holes in the height that the temperature helps to fill."""

from __future__ import annotations

import dataclasses
import functools

import numpy as np
import scipy.ndimage
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Bool, Float

from geobench.kb.backends.numpy import fields, forecast, gaps, ocean
from geobench.kb.runners.held_out_years import (
    Outcome,
    require_plan,
    root_mean_squares,
    score_splits,
)
from geobench.worlds.observers.drifters import Drift
from geobench.worlds.observers.gridded import DailyMaps


# eastward and northward components of daily maps
Current = Float[np.ndarray, "component time y x"]
Maps = Float[np.ndarray, "time cell"]
Seen = Bool[np.ndarray, "time cell"]


@dataclasses.dataclass(frozen=True)
class HeightBox:
    """What the height record holds, all on one grid.

    Args:
        height: The departure of the sea's height from its mean   [m].
        full_east: The full eastward current of some of the days   [m/s].
        full_north: The full northward current of the same days   [m/s].
    """

    height: DailyMaps
    full_east: DailyMaps
    full_north: DailyMaps


def _whole(maps: DailyMaps) -> Float[np.ndarray, "time y x"]:
    # the few missing values, by a line in time
    flat = maps.values.reshape(maps.dates.size, -1)
    return fields.line_in_time(flat, np.isfinite(flat)).reshape(maps.values.shape)


def mean_current(
    box: HeightBox, departures: Current
) -> Float[np.ndarray, "component 1 y x"]:
    """The mean over the days that have a full current of what it adds to the current of
    the height's departure   [m/s]."""
    days = box.full_east.dates - box.height.dates[0]
    full = np.stack([box.full_east.values, box.full_north.values])
    return np.nanmean(full - departures[:, days], axis=1, keepdims=True)


def _with_season(
    maps: DailyMaps, first: int, harmonics: int, every: int = 1
) -> tuple[Maps, Maps]:
    # every map as a row, and its season, fitted to the days before the first
    flat = maps.values[:, ::every, ::every].reshape(maps.dates.size, -1)
    season = fields.seasonal_cycle(
        maps.dates[:first], flat[:first], maps.dates, harmonics
    )
    return flat, season


def _gravity(knowledge_base: KnowledgeBase) -> float:
    return knowledge_base["f_plane_geostrophy"]["settings"]["gravity"]


# --- the currents, against the buoys ---


def _at_buoys(currents: Current, maps: DailyMaps, drift: Drift, days: np.ndarray):
    # the currents of the given days at the buoys, by bilinear interpolation
    step = maps.latitudes[1] - maps.latitudes[0]
    rows = (drift.latitudes - maps.latitudes[0]) / step
    columns = (drift.longitudes - maps.longitudes[0]) / step
    # a whole number of days, so that no two days are mixed
    where = np.stack([days, rows, columns])
    return np.column_stack(
        [
            scipy.ndimage.map_coordinates(part, where, order=1, mode="nearest")
            for part in currents
        ]
    )


def run_buoys(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    box: HeightBox,
    drifts: dict[int, Drift],
) -> list[Outcome]:
    """Turn each day's height into a current, and compare it with the buoys of the day.

    Args:
        knowledge_base: The entries.
        scenario: The scenario.
        box: The height and the full currents.
        drifts: The buoys' mean current over each length of time a variant asks for, by
            its hours.
    """
    require_plan(knowledge_base, scenario, ("f_plane_geostrophy",))
    maps = box.height
    departures = ocean.slope_currents(
        _whole(maps), maps.latitudes, _gravity(knowledge_base)
    )
    mean = mean_current(box, departures)
    outcomes = []
    for variant in scenario["variants"]:
        drift = drifts[variant.get("hours", scenario["hours"])]
        days_old = variant.get("days_old", 0)
        kept = drift.dates - maps.dates[0] >= days_old
        if "buoys" in variant:
            kept &= drift.drogued == (variant["buoys"] == "drogued")
        if "fastest_by" in variant:
            speed = np.hypot(*drift.currents.T)
            if variant["fastest_by"] == "height":
                # what the method itself says, before a buoy is seen
                today = drift.dates - maps.dates[0]
                speed = np.hypot(*_at_buoys(mean + departures, maps, drift, today).T)
            kept &= speed >= np.quantile(speed, 1.0 - scenario["fast_share"])
        drift = drift.where(kept)
        days = drift.dates - maps.dates[0]
        rival = _at_buoys(mean, maps, drift, np.zeros_like(days))
        departure = _at_buoys(departures, maps, drift, days - days_old)
        found = departure + (rival if variant.get("mean_current", True) else 0.0)
        # the season each case falls in
        season = days * scenario["seasons"] // maps.dates.size
        errors, rival_errors = (
            np.sum((guess - drift.currents) ** 2, axis=1) for guess in (found, rival)
        )
        seasons = np.unique(season)
        squares = [errors[season == one] for one in seasons]
        rival_squares = [rival_errors[season == one] for one in seasons]
        # the slope of the buoys' departure from the mean on the height's
        truth = drift.currents - rival
        extra = {
            **root_mean_squares(squares, rival_squares),
            "cases": float(days.size),
            "buoys": float(np.unique(drift.buoys).size),
            "correlation": float(np.corrcoef(departure.ravel(), truth.ravel())[0, 1]),
            "buoy_over_height": float(np.sum(departure * truth) / np.sum(departure**2)),
        }
        above = scenario["expected"]["skill_above"]
        outcomes.append(
            score_splits(
                variant,
                squares,
                rival_squares,
                skill_above=above,
                margin_spreads=scenario["expected"]["margin_spreads"],
                extra=extra,
            )
        )
    return outcomes


# --- the temperature the currents carry ---


def _part_way(
    plan: Float[np.ndarray, "time y x"],
    start: Float[np.ndarray, "time y x"],
    came: Float[np.ndarray, "time y x"],
    scored: Bool[np.ndarray, "y x"],
    parts: list[np.ndarray],
) -> tuple[Float[np.ndarray, "time y x"], float]:
    # the share of the move that best gave the change, Σ m c / Σ m², learned in each
    # season from the starts of all the others; and its mean over the seasons
    move, change = plan - start, came - start
    both = np.array([np.sum((move * change)[days][:, scored]) for days in parts])
    own = np.array([np.sum((move**2)[days][:, scored]) for days in parts])
    shares = (both.sum() - both) / (own.sum() - own)
    found = start.copy()
    for days, share in zip(parts, shares, strict=True):
        found[days] += share * move[days]
    return found, float(shares.mean())


def run_carried(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    box: HeightBox,
    temperature: DailyMaps,
    clear: DailyMaps,
) -> list[Outcome]:
    """Move every map of temperature with the currents of its day, and compare the
    result with the map that came.

    Args:
        knowledge_base: The entries.
        scenario: The scenario.
        box: The height and the full currents.
        temperature: The daily product, from years before the height on   [°C].
        clear: A satellite's own readings of the same days as the height, with gaps,
            which one variant is checked against   [°C].
    """
    require_plan(knowledge_base, scenario, ("semi_lagrangian_advection",))
    maps, latitudes = box.height, box.height.latitudes
    departures = ocean.slope_currents(_whole(maps), latitudes, _gravity(knowledge_base))
    mean = mean_current(box, departures)
    first = int(maps.dates[0] - temperature.dates[0])
    shape = maps.values.shape
    past = slice(0, first)
    flat, season = _with_season(temperature, first, scenario["harmonics"])
    truth = temperature.values[first : first + shape[0]]
    known = season[first : first + shape[0]].reshape(shape)
    slopes = fields.steepness(truth, latitudes, maps.longitudes)
    margin = scenario["margin_cells"]
    scored = np.zeros(shape[1:], bool)
    scored[margin:-margin, margin:-margin] = True
    limits = scenario["expected"]

    outcomes = []
    for variant in scenario["variants"]:
        lead = variant.get("lead_days", scenario["lead_days"])
        hours = variant.get("hours_per_step", scenario["hours_per_step"])
        starts = np.arange(shape[0] - lead)
        moving = known if variant.get("carried") == "departure" else np.zeros(shape)
        currents = mean + departures * float(variant.get("anomaly", True))
        parts = np.array_split(starts, scenario["seasons"])
        ahead = lead if variant.get("follow_the_height") else 1
        currents = currents * variant.get("direction", 1.0)
        plan = np.stack(
            [
                ocean.carried(
                    truth[day] - moving[day],
                    currents[:, day : day + ahead],
                    latitudes,
                    lead,
                    hours,
                )
                + moving[day + lead]
                for day in starts
            ]
        )
        rival = truth[starts]
        kind = variant.get("rival", "map")
        if kind != "map":
            left = truth - known
            rival = left[starts] + known[starts + lead]
        if kind == "fading_departure":
            record = flat[past] - season[past]
            faded = forecast.fading_departure(
                record, left[starts].reshape(starts.size, -1), lead
            )
            rival = faded.reshape(rival.shape) + known[starts + lead]

        share = 1.0
        if variant.get("share_of_the_move"):
            plan, share = _part_way(
                plan, truth[starts], truth[starts + lead], scored, parts
            )
        came, slope = truth[starts + lead], slopes[starts + lead]
        checked = came
        if variant.get("satellite_readings"):
            checked = clear.values[starts + lead]
        plan_slope, rival_slope = (
            fields.steepness(guess, latitudes, maps.longitudes)
            for guess in (plan, rival)
        )
        errors, rival_errors, fronts, front_cells = [], [], [], 0
        for days in parts:
            judged = np.broadcast_to(scored, (days.size, *shape[1:]))
            steep = np.quantile(slope[days][judged], 1.0 - scenario["front_share"])
            front = judged & (slope[days] >= steep)
            if variant.get("only_front"):
                judged = front
            judged = judged & np.isfinite(checked[days])
            errors.append(((plan - checked)[days] ** 2)[judged])
            rival_errors.append(((rival - checked)[days] ** 2)[judged])
            front_cells += int(front.sum())
            fronts.append(
                [of[days][front].sum() for of in (plan_slope, rival_slope, slope)]
            )
        kept, rival_kept, true = np.sum(fronts, axis=0)
        extra = {
            **root_mean_squares(errors, rival_errors),
            "front_kept": float(kept / true),
            "baseline_front_kept": float(rival_kept / true),
            # how steep the true front is   [°C / 100 km]
            "front_slope": float(true / front_cells),
            "share_of_the_move": share,
        }
        judge_front = variant.get("judge_front", False)
        steep_enough = extra["front_kept"] >= limits["front_kept_above"]
        outcomes.append(
            score_splits(
                variant,
                errors,
                rival_errors,
                passed=steep_enough or not judge_front,
                skill_above=None if judge_front else limits["skill_above"],
                margin_spreads=limits["margin_spreads"],
                extra=extra,
            )
        )
    return outcomes


# --- the holes in the height ---


def run_shared_patterns(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    box: HeightBox,
    temperature: DailyMaps,
) -> list[Outcome]:
    """Cut holes in the height, fill them with and without the temperature, and compare
    with what was there."""
    require_plan(knowledge_base, scenario, ("eof_reconstruction",))
    tolerance = knowledge_base["eof_reconstruction"]["settings"]["tolerance"]
    maps, every = box.height, scenario["every"]
    days = maps.dates.size
    coarse = _whole(maps)[:, ::every, ::every]
    height = coarse.reshape(days, -1)
    first = int(maps.dates[0] - temperature.dates[0])
    flat, season = _with_season(temperature, first, scenario["harmonics"], every)
    warmth = (flat - season)[first : first + days]
    seasons = np.array_split(np.arange(days), scenario["seasons"])
    cut = scenario["holes"]
    # the correlation of the two in a season, each cell's mean taken out
    heights, warmths = (
        np.concatenate([(of[s] - of[s].mean(axis=0)).ravel() for s in seasons])
        for of in (height, warmth)
    )
    together = float(np.corrcoef(heights, warmths)[0, 1])

    @functools.cache
    def hidden(index: int, repeat: int, hole_days: int, again: int = 0) -> np.ndarray:
        # the holes to fill, and those cut `again` to choose the number of patterns
        rng = np.random.default_rng([scenario["seed"], index, repeat, again])
        box_of_days = (seasons[index].size, *coarse.shape[1:])
        holes = gaps.cut_holes(box_of_days, cut["count"], cut["side"], hole_days, rng)
        return holes.reshape(seasons[index].size, -1)

    @functools.cache
    def filled(
        index: int,
        repeat: int,
        hole_days: int,
        weight: float,
        days_off: int,
        next_door: bool,
    ) -> tuple[Maps, int]:
        # the height of one season; variants that share a fill share the work
        of_season = seasons[index]
        seen = ~hidden(index, repeat, hole_days)
        values = height[of_season]
        spread = np.std(values[seen])
        beside = np.empty((of_season.size, 0))
        if weight:
            beside = warmth[(of_season + days_off) % days]
            beside = weight * beside / np.std(beside)
        maps_beside = np.concatenate([values / spread, beside], axis=1)

        def fill(shown: Seen, modes: list[int]) -> tuple[Maps, int]:
            found, count = gaps.fill_by_patterns(
                maps_beside,
                np.concatenate([shown, np.ones(beside.shape, bool)], axis=1),
                modes,
                scenario["iterations"],
                tolerance,
                **scenario["holdout"],
                rng=np.random.default_rng([scenario["seed"], index, repeat]),
            )
            return found[:, : values.shape[1]] * spread, count

        if next_door:
            return fill(seen, scenario["modes"])
        # as many patterns as best fill a second set of holes of the same shape
        shown = seen & ~hidden(index, repeat, hole_days, again=1)
        held = seen & ~shown & shown.any(axis=0)
        errors = [
            np.mean((fill(shown, [count])[0] - values)[held] ** 2)
            for count in scenario["modes"]
        ]
        return fill(seen, [scenario["modes"][int(np.argmin(errors))]])

    outcomes = []
    for variant in scenario["variants"]:
        hole_days = variant.get("hole_days", cut["days"])
        weight = variant.get("temperature_weight", 1.0)
        days_off = scenario["another_day"] if variant.get("another_day") else 0
        next_door = variant.get("chosen_next_door", False)
        errors, rival_errors, counts, spreads = [], [], [], []
        # squared errors of the plan and of the rival, by draw of the holes
        by_draw = np.zeros((cut["repeats"], 2))
        # seasons are counted from one in the scenario
        chosen = variant.get("only_seasons", range(1, len(seasons) + 1))
        for index in (number - 1 for number in chosen):
            truth = height[seasons[index]]
            squares, rival_squares = [], []
            for repeat in range(cut["repeats"]):
                holes = hidden(index, repeat, hole_days)
                plan, count = filled(
                    index, repeat, hole_days, weight, days_off, next_door
                )
                kind = variant.get("rival", "height_alone")
                if kind == "line_in_time":
                    rival = fields.line_in_time(truth, ~holes)
                elif kind == "temperature_of_another_day":
                    off = scenario["another_day"]
                    rival, _ = filled(index, repeat, hole_days, weight, off, False)
                else:
                    rival, _ = filled(index, repeat, hole_days, 0.0, 0, False)
                judged = holes & np.isfinite(rival)
                squares.append(((plan - truth) ** 2)[judged])
                rival_squares.append(((rival - truth) ** 2)[judged])
                by_draw[repeat] += [squares[-1].sum(), rival_squares[-1].sum()]
                counts.append(count)
                spreads.append(np.std(truth[judged]))
            errors.append(np.concatenate(squares))
            rival_errors.append(np.concatenate(rival_squares))
        extra = {
            **root_mean_squares(errors, rival_errors),
            "skill_of_the_worst_draw": float(np.min(1.0 - np.divide(*by_draw.T))),
            "skill_of_the_best_draw": float(np.max(1.0 - np.divide(*by_draw.T))),
            "patterns": float(np.median(counts)),
            "spread_in_the_holes": float(np.mean(spreads)),
            "height_with_temperature": together,
        }
        above = scenario["expected"]["skill_above"]
        outcomes.append(
            score_splits(
                variant,
                errors,
                rival_errors,
                skill_above=above,
                margin_spreads=scenario["expected"]["margin_spreads"],
                extra=extra,
            )
        )
    return outcomes
