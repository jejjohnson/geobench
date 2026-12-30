"""Warnings of wet days in València, matched with the wet spells that came.

A forecaster gives a chance of a wet day for each day, from what was known the evening before. A warning is a day with a chance above a threshold. A spell is a run of wet days.
"""

import json
from pathlib import Path

import numpy as np
from diagnostix.skill import contingency_table
from rain import (
    CONFIG as RAIN,
    HERE as LOWS,
    closeness,
    daily_rain,
    design,
    fit,
    lows,
    score,
    split,
)

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
# the background of tutorial 16.4, with children or without, and which day's lows it sees: 0 is the day itself
FORECASTERS = {
    "season": ("season", False, None),
    "rain": ("season", True, None),
    "lows": ("low", True, 1),
    "seen": ("low", True, 0),
}


def record():
    """The rain of each day in mm, NaN where it's missing, and the days."""
    rain = daily_rain()
    return rain.to_numpy(), rain.index


def near_low(days):
    """How close the nearest low is to the place of tutorial 16.4, on each day."""
    place = json.loads((LOWS / "fits/fit.json").read_text())["place"]
    return closeness(lows(), days, place["lat"], place["lon"], place["width"])


def chances(rain, days, learn):
    """The chance of a wet day from each forecaster, fitted to the days of `learn`, and the log-score over the season's on the other days."""
    there = np.isfinite(rain)
    wet = np.nan_to_num(rain) >= RAIN["wet"]
    near = near_low(days)
    out, scores = {}, {}
    for name, (background, children, late) in FORECASTERS.items():
        # the first days have no yesterday
        seen = (
            None
            if late is None
            else np.concatenate([np.zeros(late), near])[: len(near)]
        )
        x = design(background, days, seen)
        found = fit(background, x, wet, there & learn, children)
        out[name] = -np.expm1(-sum(split(found, x, wet)))
        scores[name] = score(found, x, wet, there & ~learn)
    return out, {k: v - scores["season"] for k, v in scores.items()}


def spells(days):
    """The first and the last day of each run of True."""
    turn = np.diff(np.concatenate([[0], np.asarray(days, int), [0]]))
    return np.flatnonzero(turn == 1), np.flatnonzero(turn == -1) - 1


def matched(warned, wet, late):
    """Warnings and spells, matched one to one, where a warning may miss a spell by up to `late` days to either side. The number of warnings, spells and pairs.

    Both lists are in order of time and don't overlap, so it's enough to give each warning the first spell that is free and near enough.
    """
    begin, end = spells(warned)
    first, last = spells(wet)
    pairs = j = 0
    for a, b in zip(begin, end, strict=True):
        while j < len(first) and last[j] < a - late:
            j += 1
        if j < len(first) and first[j] <= b + late:
            pairs += 1
            j += 1
    return len(begin), len(first), pairs


def starts(wet):
    """The days on which a spell starts."""
    return wet & ~np.concatenate([[False], wet[:-1]])


def by_start(warned, wet, there):
    """The strict way: a spell is hit if its first day was warned, and a warned day outside every spell is a false alarm. The days after the first one of a spell don't count, since anybody can see that it rains, and neither do the days without a measurement."""
    first = starts(wet)
    return contingency_table(warned, first, valid=(~wet | first) & there)


def threshold(chance, days):
    """The chance that is exceeded on this many days."""
    return np.sort(chance)[-days - 1]


def measured(warned, there):
    """The warnings without those that nobody can judge, since all of their days are without a measurement."""
    out = np.array(warned)
    for a, b in zip(*spells(warned), strict=True):
        out[a : b + 1] &= there[a : b + 1].any()
    return out


def shifted(warned, years):
    """The warnings of other years: the same ones, one for each day of the calendar, moved by whole years. What they hit is chance and season."""
    for k in years:
        yield np.roll(warned, round(k * 365.25))


def value(hit_rate, false_rate, base, ratio):
    """The share of the saving of a perfect forecast that a user gets, whose protection costs `ratio` times the loss it saves. 0 is the better of always and never protecting."""
    never_or_always = np.minimum(ratio, base)
    spent = ratio * (hit_rate * base + false_rate * (1 - base)) + base * (1 - hit_rate)
    return (never_or_always - spent) / (never_or_always - ratio * base)
