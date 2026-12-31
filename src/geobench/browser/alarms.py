"""What the page of a bench of alarms shows: the hours that each method lost, what it
caught and what it flagged wrongly, and the record with every alarm on it."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np
from jaxtyping import Bool, Float, Int

from geobench.browser.fills import Entry
from geobench.core.fields import AlarmedSeries
from geobench.figures.packed import pack_field


Marks = Bool[np.ndarray, " time"]
ReadAlarms = Callable[[str], AlarmedSeries]


def runs(marks: Marks) -> Int[np.ndarray, "run 2"]:
    """The first and the last index of each run of marks.

    Examples:
        >>> runs(np.array([True, True, False, True])).tolist()
        [[0, 1], [3, 3]]
    """
    steps = np.diff(marks.astype(int), prepend=0, append=0)
    return np.stack([np.flatnonzero(steps > 0), np.flatnonzero(steps < 0) - 1], axis=1)


@dataclasses.dataclass(frozen=True)
class Verdicts:
    """How the alarms of one method did.

    Args:
        rises: The first and the last reading of each rise.
        caught: The reading of the alarm that caught each rise, -1 if none did.
        delays: How long after the start it came, NaN if none did   [h].
        false: Where an alarm was a false one.
    """

    rises: Int[np.ndarray, "rise 2"]
    caught: Int[np.ndarray, " rise"]
    delays: Float[np.ndarray, " rise"]
    false: Marks


def match_alarms(series: AlarmedSeries, alarms: Marks, early_h: float) -> Verdicts:
    """Which rises the alarms caught, how late, and which alarms were false.

    Args:
        series: The record with its rises.
        alarms: Where the method raised one.
        early_h: How long before the start an alarm still counts for the rise   [h].
    """
    hours = series.seconds / 3600.0
    rises = runs(series.rising)
    raised = np.flatnonzero(alarms)
    caught = np.full(len(rises), -1)
    delays = np.full(len(rises), np.nan)
    for i, (first, last) in enumerate(rises):
        since = hours[raised] - hours[first]
        within = raised[(since >= -early_h) & (raised <= last)]
        if within.size:
            caught[i] = within[0]
            # an alarm a little early is no delay
            delays[i] = max(0.0, hours[within[0]] - hours[first])
    return Verdicts(rises, caught, delays, alarms & series.judged)


def _answers(
    bench: Entry, scenario: Entry, read: ReadAlarms
) -> dict[tuple[str, str], tuple[AlarmedSeries, Verdicts, Entry]]:
    # by result and part: the record, how its alarms did, and what an hour or a false
    # alarm costs there
    variants = {variant["id"]: variant for variant in scenario["variants"]}
    found = {}
    for result in bench["results"]:
        for part, variant in result["maps"].items():
            price = scenario["score"] | variants[variant].get("score", {})
            series = read(variant)
            verdicts = match_alarms(
                series, getattr(series, result["from"]), price["early_h"]
            )
            found[result["id"], part] = series, verdicts, price
    return found


def score_alarms(bench: Entry, scenario: Entry, read: ReadAlarms) -> dict[str, float]:
    """Every score of a bench of alarms, as flat metrics.

    Args:
        bench: The bench's record. Each of its ``results`` names under ``maps`` the
            variant that holds its alarms for each part, and under ``from`` whether
            they are those of the method or of its rival.
        scenario: The scenario that ran, for what a missed rise and a false alarm cost.
        read: Gives the record a variant of the scenario saved.

    Returns:
        ``<result>.<part>.loss``, the hours lost for each rise, with ``_split_<k>`` for
        each stretch; ``<part>.cells``, the rises; and ``<result>.<part>.caught``,
        ``.false_alarms``, ``.precision``, how many of 100 alarms were right, and
        ``.delay_h``, how late they came on average. The last two are left out for a
        method that caught nothing. ``readings`` counts the readings.
    """
    metrics: dict[str, float] = {}
    for (name, part), (series, found, price) in _answers(bench, scenario, read).items():
        # lost_i = min(delay_i, missed)
        delays = np.nan_to_num(found.delays, nan=price["missed_h"])
        lost = np.minimum(delays, price["missed_h"])
        stretch = series.splits[found.rises[:, 0]]
        key = f"{name}.{part}"
        for groups, ending in [
            (series.splits > 0, ""),
            *((series.splits == k, f"_split_{k}") for k in np.unique(series.splits)),
        ]:
            here = np.isin(stretch, series.splits[groups])
            # the false alarms are shared out over the rises
            false = price["false_alarm_h"] * np.sum(found.false & groups)
            loss = (np.sum(lost[here]) + false) / np.sum(here)
            metrics[f"{key}.loss{ending}"] = float(loss)
        caught, false = np.sum(found.caught >= 0), np.sum(found.false)
        metrics[f"{part}.cells"] = float(len(found.rises))
        metrics[f"{key}.caught"] = float(caught)
        metrics[f"{key}.false_alarms"] = float(false)
        if caught:
            metrics[f"{key}.precision"] = float(100 * caught / (caught + false))
            metrics[f"{key}.delay_h"] = float(np.nanmean(found.delays))
        metrics["readings"] = float(series.levels.size)
    return metrics


def _moments(
    seconds: Int[np.ndarray, " time"],
    rises: Int[np.ndarray, "rise 2"],
    false: Marks,
    apart_h: float,
) -> list[dict[str, Any]]:
    # what there is to look at, in order: each rise, and each bout of false alarms
    # further than `apart_h` from the last one and from every rise
    hours = seconds / 3600.0
    found = [{"from": int(a), "to": int(b), "rise": True} for a, b in rises]
    for i in np.flatnonzero(false):
        close = [
            m
            for m in found
            if hours[m["from"]] - apart_h <= hours[i] <= hours[m["to"]] + apart_h
        ]
        if not close:
            found.append({"from": int(i), "to": int(i), "rise": False})
    return sorted(found, key=lambda m: m["from"])


def alarm_files(
    bench: Entry, scenario: Entry, read: ReadAlarms
) -> dict[str, dict[str, Any]]:
    """The data file behind the plot of a bench of alarms.

    ``record`` holds the readings, the minutes between them, the usual level, the
    moments to look at (each rise, and false alarms far from one), and for each part and
    result the alarms: ``[reading, 1]`` caught a rise, ``[reading, -1]`` was false and
    ``[reading, 0]`` was neither. ``delays`` holds how late each rise was caught, or
    null.

    Args:
        bench: The bench's record. ``shown`` says the step that levels are rounded to
            and how many hours to show around a moment.
        scenario: The scenario that ran.
        read: Gives the record a variant of the scenario saved.
    """
    shown = bench["shown"]
    answers = _answers(bench, scenario, read)
    first = bench["results"][0]["maps"][bench["parts"][0]["id"]]
    series = read(first)
    alarms: dict[str, dict[str, list[list[int]]]] = {}
    delays: dict[str, dict[str, list[float | None]]] = {}
    false = np.zeros(series.seconds.size, dtype=bool)
    for result in bench["results"]:
        for part, variant in result["maps"].items():
            _, found, _ = answers[result["id"], part]
            raised = np.flatnonzero(getattr(read(variant), result["from"]))
            state = np.isin(raised, found.caught).astype(int) - found.false[raised]
            pairs = np.stack([raised, state], axis=1).tolist()
            alarms.setdefault(part, {})[result["id"]] = pairs
            late = [None if np.isnan(d) else round(float(d), 1) for d in found.delays]
            delays.setdefault(part, {})[result["id"]] = late
            false |= found.false
    minutes = np.round(series.seconds / 60.0)
    return {
        "record": {
            # minutes since 1970; the first difference is nought
            "start": int(minutes[0]),
            "minutes": pack_field(np.diff(minutes, prepend=minutes[0]), 1.0, (0,)),
            "levels": pack_field(series.levels, shown["step"], (1,)),
            "usual": pack_field(series.usual, shown["step"], (1,)),
            "moments": _moments(
                series.seconds, runs(series.rising), false, shown["around_h"]
            ),
            "alarms": alarms,
            "delays": delays,
        }
    }
