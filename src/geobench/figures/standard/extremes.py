"""Extremes: which readings count, whether the law fits, how rare an event is, whether
that changes, and where.

The functions draw. The laws are fitted and their levels computed before, for example
by `geobench.kb.backends.numpy.extremes`. ξ is the shape of the tail: below zero there
is an upper limit, above zero the tail is heavy (SciPy's c is −ξ).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
from jaxtyping import Float, Int
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from scipy import stats

from geobench.figures.standard.maps import add_land, frame_map
from geobench.figures.standard.style import (
    BLUE,
    CHANCE,
    GREEN,
    INK,
    MISSING,
    MUTED,
    ORANGE,
    RED,
    add_grid,
    colour_bar,
    date_axis,
    legend_above,
)


Years = Float[np.ndarray, " year"]
Curve = Float[np.ndarray, " x"]


class Estimate(NamedTuple):
    """The best value with the two ends of its interval, each one number or a curve."""

    best: Curve | float
    low: Curve | float
    high: Curve | float


# --- which readings count ---


def yearly_maxima(
    ax: Axes,
    times: np.ndarray,
    values: Float[np.ndarray, " day"],
    label: str,
    *,
    days_at_least: int = 1,
) -> None:
    """Every reading in grey, and the largest of each year in black.

    Args:
        ax: The axis.
        times: The day of each reading, `datetime64`.
        values: The readings, NaN where there is none.
        label: The variable and its unit.
        days_at_least: How many readings a year needs for its largest to count. Give
            what the fit asks for, so that the black points are the fitted ones.
    """
    ax.plot(times, values, ".", color="#bdbdbd", ms=1.2, label="Each day")
    years = times.astype("datetime64[Y]")
    largest = []
    for year in np.unique(years):
        own = np.flatnonzero((years == year) & np.isfinite(values))
        if own.size >= days_at_least:
            largest.append(own[np.argmax(values[own])])
    top = {"color": INK, "ms": 3.5, "label": "Largest of the year"}
    ax.plot(times[largest], values[largest], "o", **top)
    _over_time(ax, label)


def peaks_over_threshold(
    ax: Axes,
    times: np.ndarray,
    values: Float[np.ndarray, " day"],
    peaks: Int[np.ndarray, " event"],
    threshold: float,
    label: str,
) -> None:
    """Readings above a threshold: the peak of each spell counts, the others do not.

    Args:
        ax: The axis.
        times: The day of each reading, `datetime64`.
        values: The readings, NaN where there is none.
        peaks: Where in `values` the peak of each spell is, as `runs_declustering` of
            `geobench.kb.backends.numpy.extremes` finds them.
        threshold: What a reading must pass.
        label: The variable and its unit.
    """
    others = np.setdiff1d(np.flatnonzero(values > threshold), peaks)
    ax.plot(times, values, color="#9a9a9a", lw=0.8)
    ax.axhline(threshold, color=RED, lw=1, ls="--", label=f"Threshold, {threshold:g}")
    hollow = {"ms": 3.6, "mfc": "white", "mec": RED, "mew": 0.9}
    ax.plot(times[others], values[others], "o", label="Same spell", **hollow)
    counted = {"ms": 4.5, "color": INK, "label": "Counts as one event"}
    ax.plot(times[peaks], values[peaks], "o", **counted)
    _over_time(ax, label)


def threshold_choice(
    axes: Sequence[Axes],
    thresholds: Curve,
    excess: Estimate,
    shape: Estimate,
    chosen: float,
    unit: str,
) -> None:
    """The mean excess above, and the shape of the tail below, for every threshold.

    From the right threshold on, the first is a straight line and the second is flat.

    Args:
        axes: Two axes that share x.
        thresholds: Those tried.
        excess: The mean of what lies above each, with its interval.
        shape: ξ of the law fitted above each, with its interval.
        chosen: The threshold the analysis uses.
        unit: The unit of the variable.
    """
    names = f"Mean excess [{unit}]", "Shape ξ of the tail"
    for ax, found, name in zip(axes, (excess, shape), names, strict=True):
        _with_interval(ax, thresholds, found, BLUE)
        ax.axvline(chosen, color=RED, lw=1, ls="--")
        ax.set_ylabel(name)
        add_grid(ax)
    axes[1].axhline(0, color=INK, lw=0.8)
    axes[1].set_xlabel(f"Threshold [{unit}]")


# --- does the law fit, and what does it say ---


def fit_check(
    axes: Sequence[Axes],
    maxima: Years,
    density: tuple[Curve, Curve],
    quantiles: Years,
    chance: tuple[Years, Years],
    label: str,
) -> None:
    """The fitted density over the histogram, and the maxima against fitted quantiles.

    Args:
        axes: Two axes.
        maxima: The largest reading of each year; years without one (NaN) are left out.
        density: Values of the variable, and the fitted density at each.
        quantiles: The fitted quantile of each rank, from the lowest.
        chance: The lowest and the highest reading of each rank in records drawn from
            the fitted law.
        label: The variable and its unit.
    """
    left, right = axes
    maxima = maxima[np.isfinite(maxima)]
    bars = {"density": True, "color": "#c9c9c9", "label": "Each year"}
    left.hist(maxima, bins=14, **bars)
    left.plot(*density, color=BLUE, label="Fitted law")
    left.set(xlabel=label, ylabel="Density")
    right.fill_between(quantiles, *chance, color=CHANCE, lw=0, label="Chance")
    ends = quantiles[[0, -1]]
    right.plot(ends, ends, color=INK, lw=0.9)
    right.plot(quantiles, np.sort(maxima), ".", color=BLUE, ms=5)
    right.set(xlabel="Fitted quantile", ylabel="Observed")
    for ax in axes:
        add_grid(ax)
        legend_above(ax)


def tail_types(
    ax: Axes, maxima: Years, periods: Curve, levels: Mapping[str, Curve], label: str
) -> None:
    """Laws that run through the same record and part beyond it, which is shaded.

    Args:
        ax: The axis.
        maxima: The largest reading of each year; years without one (NaN) are left out.
        periods: Return periods, which should run past the record   [year].
        levels: The return level of each law at those periods, by its name; up to three.
        label: The variable and its unit.
    """
    for (name, level), colour in zip(
        levels.items(), (BLUE, GREEN, ORANGE), strict=False
    ):
        ax.plot(periods, level, color=colour, label=name)
    maxima = maxima[np.isfinite(maxima)]
    count = maxima.size
    empirical = (count + 1) / np.arange(1, count + 1)
    points = {"color": INK, "ms": 3.2, "label": "Each year"}
    ax.plot(empirical, np.sort(maxima)[::-1], "o", **points)
    ax.axvspan(count, periods[-1], color=MISSING, lw=0, zorder=0)
    place = {"transform": ax.get_xaxis_transform(), "fontsize": 8.5, "color": MUTED}
    ax.text(1.15 * count, 0.04, "longer than the record", **place)
    _over_periods(ax, label)


def shape_of_tail(ax: Axes, shapes: Float[np.ndarray, " draw"]) -> float:
    """How sure the kind of tail is: with an upper limit left of zero, with none right.

    Args:
        ax: The axis.
        shapes: Draws of ξ, from a posterior or from refitted records.

    Returns:
        The share of the draws with an upper limit.
    """
    reach = max(0.32, 1.05 * float(np.abs(shapes).max()))
    grid = np.linspace(-reach, reach, 401)
    curve = stats.gaussian_kde(shapes)(grid)
    limited = float(np.mean(shapes < 0))
    sides = (
        ("Has an upper limit", limited, grid <= 0, BLUE, 0.04, "left"),
        ("Has none", 1 - limited, grid >= 0, ORANGE, 0.96, "right"),
    )
    for name, share, where, colour, x, side in sides:
        ax.fill_between(grid, curve, where=where, color=colour, alpha=0.35, lw=0)
        place = {"transform": ax.transAxes, "ha": side, "va": "top"}
        ax.text(x, 0.93, f"{name}\n{share:.0%}", weight="bold", **place)
    ax.plot(grid, curve, color=INK, lw=1.2)
    ax.axvline(0, color=INK, lw=0.9)
    top = 1.3 * curve.max()
    ax.set(xlabel="Shape ξ of the tail", ylabel="Density", ylim=(0, top))
    add_grid(ax)
    return limited


# --- does it change ---


def maxima_against_driver(
    ax: Axes,
    driver: Years,
    maxima: Years,
    grid: Curve,
    median: Curve,
    bands: Mapping[float, tuple[Curve, Curve]],
    names: tuple[str, str],
) -> None:
    """The maxima against what drives them, with the bands of the fitted law.

    Args:
        ax: The axis.
        driver: Such as the global mean temperature of each year.
        maxima: The largest reading of each year.
        grid: Values of the driver, for the law.
        median: The law's median at each.
        bands: For each share of the years, the band that holds it, the widest first.
        names: The driver and the variable, each with its unit.
    """
    for step, (share, band) in enumerate(bands.items()):
        shade = {"color": BLUE, "alpha": 0.16 + 0.1 * step, "lw": 0}
        ax.fill_between(grid, *band, label=f"{share:.0%} of years", **shade)
    ax.plot(grid, median, color=BLUE, label="Median")
    ax.plot(driver, maxima, "o", color=INK, ms=3.2, label="Each year")
    ax.set(xlabel=names[0], ylabel=names[1])
    add_grid(ax)
    legend_above(ax, columns=2)


def return_levels_by_climate(
    ax: Axes,
    periods: Curve,
    climates: Mapping[str, Estimate],
    record: tuple[Years, Years, Years],
    label: str,
) -> None:
    """Return levels in an early climate (blue) and a late one (red), on one axis.

    Args:
        ax: The axis.
        periods: Return periods   [year].
        climates: The levels at those periods with their intervals, by the climate's
            name: the early one, then the late one.
        record: The years, their maxima, and the return period of each maximum in the
            climate of its own year.
        label: The variable and its unit.
    """
    for (name, levels), colour in zip(climates.items(), (BLUE, RED), strict=True):
        _with_interval(ax, periods, levels, colour, name)
    years, maxima, own = record
    dots = {"cmap": "coolwarm", "s": 20, "ec": INK, "lw": 0.4, "zorder": 3}
    points = ax.scatter(own, maxima, c=years, **dots)
    colour_bar(ax, points, "Year of the maximum", extend="neither")
    _over_periods(ax, label)


def moving_return_level(
    ax: Axes, years: Years, maxima: Years, moving: Estimate, fixed: Estimate, label: str
) -> None:
    """One return level through time: from a law that moves, and from one that does not.

    Args:
        ax: The axis.
        years: Of the record.
        maxima: The largest reading of each.
        moving: The level in the climate of each year, with its interval.
        fixed: The level of a law fitted as if the climate stood still: three numbers.
        label: The variable and its unit.
    """
    still = Estimate(*(np.full(len(years), value) for value in fixed))
    _with_interval(ax, years, still, ORANGE, "Same climate throughout")
    _with_interval(ax, years, moving, BLUE, "Follows the change")
    ax.plot(years, maxima, ".", color=INK, ms=5, label="Each year")
    ax.set(xlabel="Year", ylabel=label)
    add_grid(ax)
    legend_above(ax, columns=2)


def changed_period(
    ax: Axes,
    periods: Mapping[str, Float[np.ndarray, " draw"]],
    *,
    never: float = 10_000,
) -> None:
    """How often one event comes back, then (blue) and now (red), over all the fits.

    Args:
        ax: The axis.
        periods: Draws of the return period in each climate, by its name: the early one,
            then the late one. Infinite where the law never reaches the event   [year].
        never: Longer periods are piled at this one, the right edge   [year].

    Raises:
        ValueError: If a draw is NaN.
    """
    if any(np.isnan(draws).any() for draws in periods.values()):
        raise ValueError("a return period is NaN; one never reached is infinite")
    edges = np.geomspace(1, never, 49)
    for (name, draws), colour in zip(periods.items(), (BLUE, RED), strict=True):
        shown = np.clip(draws, 1, never)
        low, middle, high = np.percentile(shown, [5, 50, 95])
        spread = f"{_rounded(low, never)} to {_rounded(high, never)}"
        text = f"{name}: once in {_rounded(middle, never)} years ({spread})"
        share = np.full(shown.size, 100 / shown.size)
        ax.hist(shown, edges, weights=share, color=colour, alpha=0.5, label=text)
        dot = {"color": colour, "mec": INK, "ms": 8, "clip_on": False, "zorder": 5}
        ax.plot(middle, 0, "o", **dot)
    ax.set_xscale("log")
    # powers of ten, but none so near the edge that the two labels would touch
    ticks = [*10.0 ** np.arange(np.ceil(np.log10(never / 3))), never]
    names = [_thousands(tick) for tick in ticks]
    ax.set_xticks(ticks, [*names[:-1], f"{names[-1]}\nor more"])
    ax.set(xlabel="Years between two events", ylabel="Share of the fits [%]")
    add_grid(ax)
    legend_above(ax, columns=1)


def events_against_rate(
    ax: Axes,
    events: Float[np.ndarray, " event"],
    times: Curve,
    chance: tuple[Curve, Curve],
    label: str,
) -> None:
    """Events so far minus those of a steady rate: it falls while they are rare.

    Args:
        ax: The axis.
        events: When each came   [year].
        times: The whole record, from its first moment to its last   [year].
        chance: The lowest and the highest excess at each of `times` when as many
            events come at a steady rate.
        label: What an event is.
    """
    so_far = np.searchsorted(np.sort(events), times, side="right")
    steady = events.size * (times - times[0]) / (times[-1] - times[0])
    ax.fill_between(times, *chance, color=CHANCE, lw=0, label="Chance")
    ax.axhline(0, color=INK, lw=0.9)
    ax.plot(times, so_far - steady, color=BLUE, label=label)
    ax.set(xlabel="Year", ylabel="Events more than\na steady rate gives")
    add_grid(ax)
    legend_above(ax)


# --- over many stations ---


def station_levels(
    axes: Sequence[Axes],
    places: tuple[Float[np.ndarray, " station"], Float[np.ndarray, " station"]],
    levels: Float[np.ndarray, " station"],
    widths: Float[np.ndarray, " station"],
    names: tuple[str, str],
    box: tuple[float, float, float, float],
    land: Sequence[Float[np.ndarray, "point 2"]] = (),
    *,
    ticks: float = 4,
) -> None:
    """A return level at each station, and the width of its interval.

    Args:
        axes: Two axes.
        places: The stations' longitudes and latitudes   [°].
        levels: The level at each, none below zero, since the colours start there. NaN
            is left out.
        widths: The width of each level's interval.
        names: What the two colour bars show, with units.
        box: West, east, south, north   [°].
        land: The outlines of the land, as for `maps.add_land`.
        ticks: The step between the labels of the axes   [°].

    Raises:
        ValueError: If a level is below zero.
    """
    if np.nanmin(levels) < 0:
        raise ValueError("a level is below zero, where the colours start")
    columns = (levels, widths), names, ("YlGnBu", "Purples")
    for ax, values, name, colours in zip(axes, *columns, strict=True):
        frame_map(ax, box, ticks)
        add_land(ax, land)
        dots = {"s": 30, "ec": INK, "lw": 0.4, "zorder": 6, "cmap": colours}
        norm = Normalize(0, float(np.nanpercentile(values, 97)))
        points = ax.scatter(*places, c=values, norm=norm, **dots)
        add_grid(ax)
        colour_bar(ax, points, name)


def sorted_stations(
    ax: Axes,
    found: Estimate,
    deviations: Float[np.ndarray, " station"],
    label: str,
    *,
    stated: float = 0.9,
) -> None:
    """Each station's estimate with its interval, in order, over the spread of noise.

    Stations that are all alike would stay in the grey band. Those far outside differ.

    Args:
        ax: The axis.
        found: The parameter at each station, with its interval. A station without an
            estimate (NaN) is left out.
        deviations: The standard error of each.
        label: The parameter and its unit.
        stated: The share of like stations the grey band holds.
    """
    known = np.isfinite(np.asarray(found.best))
    best, low, high = (np.asarray(part)[known] for part in found)
    order, places = np.argsort(best), np.arange(best.size)
    middle = np.median(best)
    half = stats.norm.ppf(0.5 + stated / 2) * np.median(deviations[known])
    band = {"color": CHANCE, "lw": 0, "label": "Noise alone"}
    ax.axhspan(middle - half, middle + half, **band)
    ax.vlines(places, low[order], high[order], color=BLUE, lw=1, alpha=0.5)
    ax.plot(places, best[order], ".", color=BLUE, ms=5, label="Each station")
    ax.set(xlabel="Stations, from lowest to highest", ylabel=label)
    add_grid(ax)
    legend_above(ax)


# --- shared parts ---


def _with_interval(ax: Axes, x, found: Estimate, colour: str, name: str | None = None):
    ax.fill_between(x, found.low, found.high, color=colour, alpha=0.17, lw=0)
    ax.plot(x, found.best, color=colour, label=name)


def _over_time(ax: Axes, label: str) -> None:
    ax.set_ylabel(label)
    date_axis(ax.xaxis)
    add_grid(ax)
    legend_above(ax)


def _over_periods(ax: Axes, label: str) -> None:
    ax.set_xscale("log")
    low, high = ax.get_xlim()
    ticks = [t for t in (2, 5, 10, 20, 50, 100, 200, 500, 1000) if low < t <= high]
    # past 500 years the labels would touch
    ticks = [t for t in ticks if t in (2, 10, 100, 1000)] if high > 900 else ticks
    ax.set_xticks(ticks, [_thousands(tick) for tick in ticks])
    ax.set(xlabel="Return period [years]", ylabel=label)
    add_grid(ax)
    ax.legend(loc="upper left")


def _rounded(years: float, never: float) -> str:
    """A return period with two figures, all that a fit can tell."""
    if years >= 0.999 * never:
        return f"{_thousands(never)} or more"
    return _thousands(float(f"{years:.2g}"))


def _thousands(number: float) -> str:
    return f"{number:,g}".replace(",", " ")
