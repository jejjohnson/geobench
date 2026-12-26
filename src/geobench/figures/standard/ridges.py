"""Ridge plots: one curve for each group, stacked with some overlap on a common axis.

They suit four to about forty groups that have an order, such as decades, months, lead
times or latitudes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from jaxtyping import Float
from matplotlib.axes import Axes
from matplotlib.colors import is_color_like
from matplotlib.ticker import NullLocator
from scipy import stats

from geobench.figures.standard.style import BEHIND_TEXT, BLUE, INK, MUTED, add_grid


Values = Float[np.ndarray, " value"]


def ridges(
    ax: Axes,
    groups: Mapping[str, Values],
    label: str,
    *,
    colours: Any = BLUE,
    behind: Mapping[str, Values] | None = None,
    overlap: float = 1.8,
    notes: Mapping[str, str] | None = None,
) -> None:
    """One smooth density for each group, the first at the top.

    All share one smoothing width and one height scale, so shapes compare. The middle
    half is darker, a white line marks the median, and a curve stops at the lowest and
    the highest value of its group. The axis leaves out the outermost 1 in 5000 of all
    values, so a single far one is not shown: use a plot of extremes for those.

    Args:
        ax: The axis.
        groups: The values of each group by its name, in their natural order. NaN is
            left out.
        label: The variable and its unit.
        colours: One colour, or one for each group.
        behind: Values to compare with, by the same names, as dashed outlines.
        overlap: The height of the tallest ridge, in rows.
        notes: A short text for the right end of each row, by the same names.

    Raises:
        ValueError: If a group has fewer than two different values.
    """
    values = [_known(group) for group in groups.values()]
    others = [_known(behind[name]) for name in groups] if behind else []
    for name, group in zip(groups, values, strict=True):
        if np.unique(group).size < 2:
            raise ValueError(f"no density for {name!r}: it needs two different values")
    pooled = np.concatenate(values + others)
    # all but the outermost 1 in 5000, so that one far value does not squeeze the rest
    low, high = np.percentile(pooled, [0.01, 99.99])
    room = 0.02 * (high - low)
    grid = np.linspace(low - room, high + room, 500)
    # the median of Scott's rule over the groups
    width = float(np.median([np.std(v, ddof=1) * v.size**-0.2 for v in values]))
    curves = [_density(v, grid, width) for v in values]
    outlines = [_density(v, grid, width) for v in others]
    scale = overlap / np.nanmax(curves + outlines)
    shades = [colours] * len(values) if is_color_like(colours) else colours
    for row, (group, curve, colour) in enumerate(
        zip(values, curves, shades, strict=True)
    ):
        z, top = 3 + 0.1 * row, scale * curve - row
        quarter, middle, three = np.percentile(group, [25, 50, 75])
        fill = {"lw": 0, "zorder": z}
        # white first, so that the ridge behind does not shine through
        ax.fill_between(grid, -row, top, color="white", alpha=0.75, **fill)
        ax.fill_between(grid, -row, top, color=colour, alpha=0.45, **fill)
        half = (grid >= quarter) & (grid <= three)
        ax.fill_between(grid, -row, top, where=half, color=colour, alpha=0.75, **fill)
        line = [-row, np.interp(middle, grid, top)]
        ax.plot([middle, middle], line, color="white", lw=1.6, zorder=z + 0.02)
        ax.plot(grid, top, color=INK, lw=1.1, zorder=z + 0.03)
        if outlines:
            dashed = {"color": INK, "lw": 1, "ls": (0, (3, 2)), "zorder": z + 0.04}
            ax.plot(grid, scale * outlines[row] - row, **dashed)
    _name_rows(ax, list(groups), overlap, label)
    for row, name in enumerate(groups):
        place = {"transform": ax.get_yaxis_transform(), "va": "center"}
        ax.text(
            1.015, -row, (notes or {}).get(name, ""), fontsize=8.5, color=MUTED, **place
        )


def stacked_curves(
    ax: Axes,
    x: Float[np.ndarray, " x"],
    curves: Float[np.ndarray, "row x"],
    names: Sequence[str],
    label: str,
    *,
    height: float,
    colour: Any = BLUE,
    below: Any = None,
    overlap: float = 2.0,
) -> None:
    """Curves over one axis, such as spectra by latitude or sections by week.

    Args:
        ax: The axis.
        x: Where the curves are given.
        curves: One row for each, the first at the top, counted from its own zero line.
        names: The name of each row; an empty one leaves the row without a name.
        label: What is on x, and its unit.
        height: The value that stands `overlap` rows high.
        colour: The colour of the parts above zero.
        below: The colour of the parts below zero, which stay empty without one.
        overlap: How many rows `height` covers.
    """
    for row, curve in enumerate(curves):
        z, top = 3 + 0.1 * row, overlap * np.asarray(curve) / height - row
        parts = [(top >= -row, colour)]
        if below is not None:
            parts.append((top <= -row, below))
        for where, shade in parts:
            fill = {"where": where, "lw": 0, "zorder": z, "interpolate": True}
            ax.fill_between(x, -row, top, color="white", alpha=0.8, **fill)
            ax.fill_between(x, -row, top, color=shade, alpha=0.5, **fill)
        ax.plot(x, top, color=INK, lw=0.9, zorder=z + 0.03)
    _name_rows(ax, names, overlap, label)
    if below is not None:
        lowest = min(
            overlap * np.nanmin(curve) / height - row
            for row, curve in enumerate(curves)
        )
        ax.set_ylim(bottom=min(ax.get_ylim()[0], lowest - 0.1))


def add_reference(ax: Axes, value: float, text: str = "") -> None:
    """A dotted line at one value through every ridge, with its name at the top."""
    ax.axvline(value, color=INK, lw=0.9, ls=":", zorder=20)
    if text:
        place = {"transform": ax.get_xaxis_transform(), "va": "top", "zorder": 21}
        ax.text(value, 0.985, f" {text}", fontsize=8.5, bbox=BEHIND_TEXT, **place)


def _known(values: Values) -> Values:
    values = np.asarray(values, float)
    return values[np.isfinite(values)]


def _density(values: Values, grid: Float[np.ndarray, " x"], width: float):
    """A smooth density of standard width `width`, NaN beyond the outermost values."""
    kernel = stats.gaussian_kde(values, width / np.std(values, ddof=1))
    inside = (grid >= values.min()) & (grid <= values.max())
    return np.where(inside, kernel(grid), np.nan)


def _name_rows(ax: Axes, names: Sequence[str], overlap: float, label: str) -> None:
    add_grid(ax)
    ax.set_yticks(-np.arange(len(names)), names)
    # between two rows there is nothing to read off
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set(xlabel=label, ylim=(0.65 - len(names), overlap + 0.1))
    ax.margins(x=0)
