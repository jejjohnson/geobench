"""What the page of a bench with gaps in a record shows: a score for each part, by the
days to the nearest reading and for each period, and the filled gaps themselves."""

from __future__ import annotations

import datetime
from collections.abc import Callable
from typing import Any

import numpy as np
from jaxtyping import Bool, Float, Int
from scipy import ndimage, stats

from geobench.browser.fills import EPOCH, Entry, add_rmse, half_width, lasting
from geobench.core.fields import FilledSeries
from geobench.figures.packed import pack_field
from geobench.kb.backends.numpy.fields import gap_lengths
from geobench.kb.backends.numpy.prediction import midpoint_levels, quantile_crps
from geobench.scores.calibration import share_inside


Days = Bool[np.ndarray, " time"]
Values = Float[np.ndarray, " time"]
ReadSeries = Callable[[str], FilledSeries]


def days_away(seen: Days) -> Int[np.ndarray, " time"]:
    """How many days each day lies from the nearest one that was seen, 0 if it was.

    Examples:
        >>> days_away(np.array([True, False, False, False, True, False])).tolist()
        [0, 1, 2, 1, 0, 1]
    """
    return np.rint(ndimage.distance_transform_edt(~seen)).astype(int)


def gap_numbers(seen: Days) -> Int[np.ndarray, " time"]:
    """Which gap each day without a reading belongs to, from 1, and 0 where it was seen.

    Examples:
        >>> gap_numbers(np.array([False, True, False, False, True, False])).tolist()
        [1, 0, 2, 2, 0, 3]
    """
    return ndimage.label(~seen)[0]


def part_days(series: FilledSeries, part: Entry) -> Days:
    """The hidden days that one part of a bench is scored on.

    Args:
        series: The filled record.
        part: The part's record: ``gap_days`` keeps the gaps that last so many days,
            from the first number to the second, and ``days_away`` the days that lie so
            far from the nearest reading.
    """
    days = series.judged
    if "gap_days" in part:
        lengths = gap_lengths(series.seen[:, None])[:, 0]
        days = days & lasting(lengths, part["gap_days"])
    if "days_away" in part:
        days = days & lasting(days_away(series.seen), part["days_away"])
    return days


def movement_kept(
    estimate: Values, readings: Values, gaps: Int[np.ndarray, " day"]
) -> float:
    """√(Σ (ŷ − ŷ̄_g)² / Σ (y − ȳ_g)²), with ȳ_g the mean over gap g.

    How much the guess moves inside a gap over how much the readings moved: 1 is as
    lively as the truth, and a flat guess gives 0.

    Examples:
        >>> readings, gaps = np.array([1.0, 3.0, 9.0, 5.0]), np.array([1, 1, 2, 2])
        >>> movement_kept(readings / 2, readings, gaps)
        0.5
    """
    _, gap = np.unique(gaps, return_inverse=True)

    def squares(values: Values) -> float:
        means = np.bincount(gap, values) / np.bincount(gap)
        return float(np.sum((values - means[gap]) ** 2))

    return float(np.sqrt(squares(estimate) / squares(readings)))


def _answer(result: Entry, read: ReadSeries) -> tuple[FilledSeries, Values]:
    # the saved record that holds a result, and the column of it that is the answer
    series = read(result["maps"]["maps"])
    return series, getattr(series, result["from"])


def _gives_range(result: Entry) -> bool:
    # the rival's column comes with no spread
    return result["from"] == "prediction"


def _periods(series: FilledSeries, first_years: list[int]) -> Int[np.ndarray, " time"]:
    # the period each day falls in, from 1
    years = [datetime.date.fromordinal(int(day)).year for day in series.days]
    return np.searchsorted(first_years, years, side="right")


def score_gaps(bench: Entry, scenario: Entry, read: ReadSeries) -> dict[str, float]:
    """Every score of a bench with gaps in a record, as flat metrics.

    Args:
        bench: The bench's record, with its ``parts``, its ``results``, the first year
            of each of its ``splits``, the groups of days to the nearest reading to
            score apart, ``ages``, and ``crps_levels``, how many quantiles of a normal
            distribution its CRPS is taken over.
        scenario: The scenario that ran, for the share its interval should hold.
        read: Gives the record a variant of the scenario saved.

    Returns:
        ``<result>.<part>.rmse``, with ``_split_<k>`` for each period; ``<part>.cells``,
        the days scored; ``<result>.away_<a>_to_<b>_days.rmse``; and, over all hidden
        days, ``<result>.crps``, ``<result>.mean_error``, ``<result>.movement_kept``
        (also by period) and, for a method that states a range, ``<result>.inside``, how
        many of 100 hidden readings its interval holds (also by period), and
        ``<result>.draws_movement_kept``, the mean of that score over its draws.
        A score with no days is left out. ``gaps``, ``days``, ``read`` and ``given``
        count the gaps, the days, those with a reading and those the method was given.
    """
    series = read(bench["results"][0]["maps"]["maps"])
    hidden = series.judged
    gaps = gap_numbers(series.seen)
    truth = series.reference
    metrics = {
        "gaps": float(np.unique(gaps[hidden]).size),
        "days": float(truth.size),
        "read": float(np.isfinite(truth).sum()),
        "given": float(series.seen.sum()),
    }
    groups = {part["id"]: part_days(series, part) for part in bench["parts"]}
    for first, last in bench["ages"]:
        group = {"days_away": (first, last)}
        groups[f"away_{first}_to_{last}_days"] = part_days(series, group)
    metrics |= {f"{name}.cells": float(days.sum()) for name, days in groups.items()}
    periods = _periods(series, bench["splits"])
    quantiles = stats.norm.ppf(midpoint_levels(bench["crps_levels"]))
    for result in bench["results"]:
        name = result["id"]
        series, estimate = _answer(result, read)
        errors = estimate - truth
        for group, days in groups.items():
            add_rmse(metrics, f"{name}.{group}.rmse", errors, days)
        for period in np.unique(periods[hidden]):
            inside = periods == period
            for part in bench["parts"]:
                days = groups[part["id"]] & inside
                key = f"{name}.{part['id']}.rmse_split_{period}"
                add_rmse(metrics, key, errors, days)
            days = hidden & inside
            metrics[f"{name}.movement_kept_split_{period}"] = movement_kept(
                estimate[days], truth[days], gaps[days]
            )
        metrics[f"{name}.movement_kept"] = movement_kept(
            estimate[hidden], truth[hidden], gaps[hidden]
        )
        metrics[f"{name}.mean_error"] = float(errors[hidden].mean())
        # without a range the distribution is one point, and its CRPS the mean |error|
        spread = series.spread[hidden] if _gives_range(result) else np.zeros(1)
        guesses = estimate[hidden][:, None] + spread[:, None] * quantiles
        crps = quantile_crps(guesses, truth[hidden])
        metrics[f"{name}.crps"] = float(crps.mean())
        if _gives_range(result):
            stated = np.array([scenario["expected"]["interval"]])
            standardised = errors[hidden] / spread
            inside = share_inside(standardised, stated)
            metrics[f"{name}.inside"] = 100 * float(inside[0])
            for period in np.unique(periods[hidden]):
                own = standardised[periods[hidden] == period]
                key = f"{name}.inside_split_{period}"
                metrics[key] = 100 * float(share_inside(own, stated)[0])
            metrics[f"{name}.draws_movement_kept"] = float(
                np.mean(
                    [
                        movement_kept(draw[hidden], truth[hidden], gaps[hidden])
                        for draw in series.draws
                    ]
                )
            )
    return metrics


def gap_files(
    bench: Entry, scenario: Entry, read: ReadSeries
) -> dict[str, dict[str, Any]]:
    """The data files behind the plots of a bench's page, by name.

    ``record`` holds the readings, which of them were given, and the first and the last
    day of each run of hidden days; ``fill-<result>`` holds what a method put on the
    days without a reading, with its standard deviation if it states one, and
    ``paths-<result>`` the draws of such a method there; ``calibration`` holds the share
    of the readings inside the interval of each stated share.

    Args:
        bench: The bench's record. ``shown`` says the step that values are rounded to.
        scenario: The scenario that ran, for the interval to draw.
        read: Gives the record a variant of the scenario saved.
    """
    step = bench["shown"]["step"]
    series = read(bench["results"][0]["maps"]["maps"])
    hidden, truth = series.judged, series.reference
    gaps = gap_numbers(series.seen)
    runs = [np.flatnonzero(hidden & (gaps == gap)) for gap in np.unique(gaps[hidden])]
    share = scenario["expected"]["interval"]
    stated = np.arange(1, 100) / 100
    files: dict[str, dict[str, Any]] = {
        "record": {
            "start": int(series.days[0]) - EPOCH,
            "readings": pack_field(truth, step, (1,)),
            "seen": pack_field(np.where(series.seen, 1.0, np.nan), 1.0, (0,)),
            "gaps": [[int(run[0]), int(run[-1])] for run in runs],
            "share": share,
            # Φ⁻¹(½ + p/2)
            "half": half_width(share),
        },
        "calibration": {"stated": stated.tolist(), "inside": {}},
    }
    for result in bench["results"]:
        series, estimate = _answer(result, read)
        fill = {"fill": pack_field(np.where(series.seen, np.nan, estimate), step, (1,))}
        if _gives_range(result):
            spread = np.where(series.seen, np.nan, series.spread)
            fill["spread"] = pack_field(spread, step, (1,))
            draws = np.where(series.seen, np.nan, series.draws)
            files[f"paths-{result['id']}"] = {"paths": pack_field(draws, step, (0, 1))}
            standardised = (estimate - truth)[hidden] / series.spread[hidden]
            inside = share_inside(standardised, stated)
            files["calibration"]["inside"][result["id"]] = inside.round(4).tolist()
        files[f"fill-{result['id']}"] = fill
    return files
