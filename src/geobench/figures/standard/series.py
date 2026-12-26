"""A series in time: its gaps, a curve fitted to it, a forecast with its bands, how the
interval holds through time and by lead time; and a field over longitude and time."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from jaxtyping import Bool, Float
from matplotlib.axes import Axes
from scipy import stats

from geobench.figures.standard.maps import longitude_label
from geobench.figures.standard.style import (
    BEHIND_TEXT,
    BLUE,
    CHANCE,
    INK,
    MISSING,
    RED,
    VARIABLES,
    add_grid,
    colour_bar,
    colour_map,
    date_axis,
    legend_above,
)


Days = Float[np.ndarray, " day"]


def series_with_gaps(
    ax: Axes, times: np.ndarray, values: Days, label: str, *, smooth_days: int = 30
) -> None:
    """Daily readings in grey, their running mean in black, and the long gaps shaded.

    Args:
        ax: The axis.
        times: Every day of the record, `datetime64`.
        values: The reading of each, NaN where there is none.
        label: The variable and its unit.
        smooth_days: The width of the running mean, which needs half of its days, and
            the shortest gap that is shaded.
    """
    known = np.isfinite(values)
    window = np.ones(smooth_days)
    count = np.convolve(known, window, "same")
    total = np.convolve(np.where(known, values, 0), window, "same")
    mean = np.where(count >= smooth_days / 2, total / np.maximum(count, 1), np.nan)
    ax.plot(times, values, color="#b5b5b5", lw=0.5, label="Daily")
    ax.plot(times, mean, color=INK, lw=1.3, label=f"{smooth_days}-day mean")
    edges = np.flatnonzero(np.diff(np.r_[0, ~known, 0])).reshape(-1, 2)
    label_gap = "No data"
    for start, end in edges[np.diff(edges)[:, 0] >= smooth_days]:
        gap = {"color": MISSING, "lw": 0, "zorder": 0, "label": label_gap}
        ax.axvspan(times[start], times[end - 1], **gap)
        label_gap = None
    ax.set_ylabel(label)
    date_axis(ax.xaxis)
    add_grid(ax)
    legend_above(ax)


def curve_with_band(
    ax: Axes,
    readings: tuple[np.ndarray, Days],
    times: np.ndarray,
    curve: Days,
    band: tuple[Days, Days],
    label: str,
    *,
    holds: str,
    stated: float = 0.9,
    doubtful: Bool[np.ndarray, " day"] | None = None,
) -> None:
    """A curve fitted to every reading, with its band; the doubtful readings in red.

    The method saw each reading drawn, so the plot says how it reads the record and
    nothing about how well it predicts.

    Args:
        ax: The axis.
        readings: The times and the readings the curve was fitted to.
        times: The times of the curve, which may be finer.
        curve: The fitted value at each.
        band: The lower and the upper edge at each; they need not be symmetric.
        label: The variable and its unit.
        holds: What the band holds, such as "the curve" or "a reading". A band of the
            curve is narrower, and most readings may lie outside it.
        stated: The share the band should hold.
        doubtful: Which readings to mark as suspect.
    """
    when, values = readings
    suspect = np.zeros(len(values), bool) if doubtful is None else doubtful
    name = f"{stated:.0%} band of {holds}"
    ax.fill_between(times, *band, color=BLUE, alpha=0.22, lw=0, label=name)
    ax.plot(when[~suspect], values[~suspect], ".", color=INK, ms=3, label="Readings")
    if suspect.any():
        circles = {"ms": 3.6, "mfc": "white", "mec": RED, "mew": 0.9}
        ax.plot(when[suspect], values[suspect], "o", label="Doubtful", **circles)
    ax.plot(times, curve, color=BLUE, label="Fitted curve")
    ax.set_ylabel(label)
    date_axis(ax.xaxis)
    add_grid(ax)
    legend_above(ax)


def forecast_with_bands(
    ax: Axes,
    past: tuple[np.ndarray, Days],
    truth: tuple[np.ndarray, Days],
    times: np.ndarray,
    mean: Days,
    deviation: Days,
    label: str,
) -> None:
    """What was known in black, the forecast with its bands, what came next as circles.

    Args:
        ax: The axis.
        past: The times and the readings the forecast knew.
        truth: The times and the readings that came after.
        times: The times forecast.
        mean: ŷ at each.
        deviation: σ of a reading at each; the bands are the central 50 % and 90 %.
        label: The variable and its unit.
    """
    ax.plot(*past, color=INK, lw=1.3, label="Known")
    ax.axvline(times[0], color=INK, lw=0.9, ls="--")
    for share, alpha in ((0.9, 0.16), (0.5, 0.26)):
        half = stats.norm.ppf(0.5 + share / 2) * deviation
        band = {"color": BLUE, "alpha": alpha, "lw": 0, "label": f"{share:.0%} band"}
        ax.fill_between(times, mean - half, mean + half, **band)
    ax.plot(times, mean, color=BLUE, label="Forecast")
    circles = {"ms": 2.6, "mfc": "white", "mec": INK, "mew": 0.7}
    ax.plot(*truth, "o", label="What came next", **circles)
    ax.set_ylabel(label)
    date_axis(ax.xaxis)
    add_grid(ax)
    legend_above(ax)


def coverage_series(
    axes: Sequence[Axes],
    times: np.ndarray,
    observed: Days,
    mean: Days,
    deviation: Days,
    running: Days,
    chance: tuple[Days, Days],
    label: str,
    *,
    stated: float = 0.9,
) -> None:
    """The band with its misses; below, the running share inside and what chance gives.

    Args:
        axes: Two axes. Set the limits of the upper one to zoom in.
        times: The days forecast.
        observed: What was measured on each, NaN where nothing was.
        mean: ŷ.
        deviation: σ of a reading.
        running: The share inside over a moving window.
        chance: The lowest and the highest running share an honest method gives. Misses
            come in runs, so take it from series drawn from the method itself.
        label: The variable and its unit.
        stated: p, the share the band should hold.
    """
    above, below = axes
    half = stats.norm.ppf(0.5 + stated / 2) * deviation
    band = {"color": BLUE, "alpha": 0.22, "lw": 0, "label": f"{stated:.0%} band"}
    above.fill_between(times, mean - half, mean + half, **band)
    above.plot(times, observed, color=INK, lw=0.9, label="Measured")
    outside = np.abs(observed - mean) > half
    above.plot(times[outside], observed[outside], ".", color=RED, ms=5, label="Outside")
    above.set_ylabel(label)
    legend_above(above)
    low, high = (100 * side for side in chance)
    below.fill_between(times, low, high, color=CHANCE, lw=0, label="Chance")
    below.axhline(100 * stated, color=INK, lw=0.9)
    below.plot(times, 100 * running, color=BLUE)
    below.set(ylabel="Inside [%]")
    below.set_ylim(top=101)
    below.legend(loc="lower left")
    for ax in axes:
        date_axis(ax.xaxis)
        ax.margins(x=0)
        add_grid(ax)


def scores_by_lead(
    axes: Sequence[Axes],
    leads: Float[np.ndarray, " lead"],
    inside: Mapping[float, Float[np.ndarray, " lead"]],
    scores: Mapping[str, tuple[Float[np.ndarray, " lead"], str]],
    label: str,
) -> None:
    """Above, the share inside each band by lead time; below, the score beside rivals'.

    Args:
        axes: Two axes that share x.
        leads: How far ahead   [day].
        inside: For each stated share, the share that lay inside at every lead.
        scores: For each method, its score at every lead and its colour. Give at least a
            rival that needs no model, such as "same as today".
        label: The score and its unit.
    """
    above, below = axes
    for stated, found in inside.items():
        above.axhline(100 * stated, color=INK, lw=0.9)
        above.plot(leads, 100 * found, "o-", color=BLUE, ms=2.5, lw=1.4)
        place = {"ha": "right", "va": "top", "fontsize": 9, "bbox": BEHIND_TEXT}
        above.text(leads[-1], 100 * stated - 5, f"{stated:.0%} band", **place)
    above.set(ylabel="Truth inside [%]", ylim=(0, 101))
    for name, (score, colour) in scores.items():
        below.plot(leads, score, color=colour, label=name)
    below.set(xlabel="Days ahead", ylabel=label, ylim=(0, None))
    below.set_xlim(0, leads[-1] * 1.02)
    below.legend(loc="lower right")
    for ax in axes:
        add_grid(ax)


def hovmoller(
    ax: Axes,
    longitudes: Float[np.ndarray, " x"],
    times: np.ndarray,
    field: Float[np.ndarray, "time x"],
    variable: str,
    **colours: Any,
):
    """Time downwards against longitude: a moving feature is a slanted stripe.

    Args:
        ax: The axis.
        longitudes: [°].
        times: `datetime64`.
        field: The values along one latitude, NaN (grey) where there is none.
        variable: Its name in `VARIABLES`.
        colours: `vmin` and `vmax`, to share a scale.
    """
    style = VARIABLES[variable]
    colours = {**style.limits(field), **colours}
    ax.set_facecolor(MISSING)
    cells = {"shading": "gouraud", "rasterized": True}
    shades = colour_map(style.colours)
    image = ax.pcolormesh(longitudes, times, field, cmap=shades, **cells, **colours)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(lambda x, _: longitude_label(x))
    date_axis(ax.yaxis)
    add_grid(ax, over_image=True)
    colour_bar(ax, image, style.title)
    return image


def add_speed_line(
    ax: Axes,
    longitude: float,
    start: np.datetime64,
    speed: float,
    *,
    km_per_degree: float,
    days: int,
) -> None:
    """A line at a known speed on a Hovmöller diagram, to read other slopes against.

    Args:
        ax: The axis.
        longitude: Where it starts   [°].
        start: When it starts.
        speed: Eastward, so negative goes west   [km/day].
        km_per_degree: One degree of longitude at the diagram's latitude   [km].
        days: How long the line is.
    """
    end = start + np.timedelta64(days, "D")
    travelled = speed * days / km_per_degree
    ax.plot([longitude, longitude + travelled], [start, end], color=INK, lw=2)
    side = "west" if speed < 0 else "east"
    place = {"xytext": (5, 0), "textcoords": "offset points", "va": "top"}
    ax.annotate(f"{abs(speed):g} km/day\n{side}", (longitude, start), **place)
