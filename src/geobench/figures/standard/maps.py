"""Maps: a field, a prediction with its spread, the difference of two fields, how often
the truth lies inside the interval, and sources."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from jaxtyping import Float
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm, TwoSlopeNorm

from geobench.figures.standard.style import (
    INK,
    LAND,
    MISSING,
    MUTED,
    VARIABLES,
    add_grid,
    colour_bar,
    colour_map,
)


Field = Float[np.ndarray, "y x"]
Longitudes = Float[np.ndarray, " x"]
Latitudes = Float[np.ndarray, " y"]


def frame_map(
    ax: Axes, box: tuple[float, float, float, float], ticks: float = 2
) -> None:
    """Degrees on the axes, and one kilometre as long eastward as northward.

    Args:
        ax: The axis.
        box: West, east, south, north   [°]. Longitudes may run past 180.
        ticks: The step between the labels   [°].
    """
    west, east, south, north = box
    ax.set(xlim=(west, east), ylim=(south, north))
    ax.set_aspect(1 / np.cos(np.deg2rad((south + north) / 2)))
    ax.xaxis.set_major_locator(plt.MultipleLocator(ticks))
    ax.yaxis.set_major_locator(plt.MultipleLocator(ticks))
    ax.xaxis.set_major_formatter(lambda x, _: longitude_label(x))
    ax.yaxis.set_major_formatter(lambda y, _: latitude_label(y))
    ax.tick_params(length=3)
    ax.spines[:].set_visible(True)


def longitude_label(longitude: float) -> str:
    """A longitude with its side of Greenwich, whichever way it is counted.

    Examples:
        >>> longitude_label(-64), longitude_label(200), longitude_label(180)
        ('64°W', '160°W', '180°')
    """
    turned = (longitude + 180) % 360 - 180
    if turned in (-180, 0):
        return f"{abs(turned):g}°"
    return f"{abs(turned):g}°{'W' if turned < 0 else 'E'}"


def latitude_label(latitude: float) -> str:
    """A latitude with its side of the equator.

    Examples:
        >>> latitude_label(-20), latitude_label(0)
        ('20°S', '0°')
    """
    if latitude == 0:
        return "0°"
    return f"{abs(latitude):g}°{'S' if latitude < 0 else 'N'}"


def add_land(ax: Axes, rings: Iterable[Float[np.ndarray, "point 2"]]) -> None:
    """Land over a map, from the outlines `(longitude, latitude)` of its parts."""
    box = ax.get_xlim(), ax.get_ylim()
    for ring in rings:
        ax.fill(*ring.T, facecolor=LAND, edgecolor=MUTED, lw=0.5, zorder=3)
    ax.set(xlim=box[0], ylim=box[1])


def field_map(
    ax: Axes,
    longitudes: Longitudes,
    latitudes: Latitudes,
    field: Field,
    variable: str,
    *,
    smooth: bool = True,
    bar: bool = True,
    unit: str | None = None,
    ticks: float = 2,
    **colours: Any,
):
    """One field on a regular grid; `smooth=False` shows the cells, for observations.

    Args:
        ax: The axis.
        longitudes: The cells' centres, evenly spaced   [°].
        latitudes: The cells' centres, evenly spaced   [°].
        field: The values, NaN (grey) where there is none.
        variable: Its name in `VARIABLES`, which sets the colours.
        smooth: Whether to interpolate between the cells.
        bar: Whether to add the colour bar.
        unit: The field's unit, when it is not the one in `VARIABLES`.
        ticks: The step between the labels   [°].
        colours: `vmin`, `vmax` or `norm`, to share a scale between maps.
    """
    style = VARIABLES[variable]
    if unit is not None:
        style = dataclasses.replace(style, unit=unit)
    if "norm" not in colours:
        colours = {**style.limits(field), **colours}
    edges = _extent(longitudes, latitudes)
    ax.set_facecolor(MISSING)
    image = ax.imshow(
        field,
        origin="lower",
        cmap=colour_map(style.colours),
        interpolation="bicubic" if smooth else "none",
        extent=edges,
        **colours,
    )
    centres = longitudes[0], longitudes[-1], latitudes[0], latitudes[-1]
    frame_map(ax, centres if smooth else edges, ticks)
    add_grid(ax, over_image=True)
    if bar:
        colour_bar(ax, image, style.title)
    return image


def add_contours(
    ax: Axes, longitudes: Longitudes, latitudes: Latitudes, field: Field, step: float
) -> None:
    """Thin contours every `step`, and a thicker one at zero."""
    first, last = np.nanmin(field) / step, np.nanmax(field) / step
    levels = np.arange(np.floor(first), last + 1) * step
    widths = np.where(np.isclose(levels, 0), 1.3, 0.5)
    style = {"colors": INK, "linestyles": "solid", "alpha": 0.7}
    ax.contour(longitudes, latitudes, field, levels, linewidths=widths, **style)


def height_map(
    ax: Axes,
    longitudes: Longitudes,
    latitudes: Latitudes,
    height: Field,
    **settings: Any,
):
    """Sea surface height at any size: its colours, and a contour every 10 cm.

    Args:
        ax: The axis.
        longitudes: The cells' centres   [°].
        latitudes: The cells' centres   [°].
        height: The sea surface height   [m].
        settings: More arguments of `field_map`.
    """
    image = field_map(ax, longitudes, latitudes, height, "height", **settings)
    add_contours(ax, longitudes, latitudes, height, step=0.1)
    return image


def prediction_and_spread(
    axes: Sequence[Axes],
    longitudes: Longitudes,
    latitudes: Latitudes,
    prediction: Field,
    deviation: Field,
    variable: str,
    *,
    ticks: float = 2,
    largest: float | None = None,
) -> None:
    """The prediction above, one standard deviation below, on the same frame.

    Args:
        axes: Two axes.
        longitudes: The cells' centres   [°].
        latitudes: The cells' centres   [°].
        prediction: ŷ.
        deviation: σ, in the same unit.
        variable: The prediction's name in `VARIABLES`.
        ticks: The step between the labels   [°].
        largest: The top of the spread's colours; without it the outer 2 % are cut.
    """
    top = {} if largest is None else {"vmax": largest}
    unit = VARIABLES[variable].unit
    field_map(axes[0], longitudes, latitudes, prediction, variable, ticks=ticks)
    field_map(
        axes[1],
        longitudes,
        latitudes,
        deviation,
        "spread",
        ticks=ticks,
        unit=unit,
        **top,
    )


def difference_maps(
    axes: Sequence[Axes],
    longitudes: Longitudes,
    latitudes: Latitudes,
    first: Field,
    second: Field,
    *,
    unit: str = "m",
    contours: float = 0.2,
    ticks: float = 4,
) -> None:
    """Second minus first, in two types: signed in red and blue, and its size in reds.

    Both have the same top value. Thin contours of `first` show where the differences
    lie in the flow.

    Args:
        axes: Two axes.
        longitudes: The cells' centres   [°].
        latitudes: The cells' centres   [°].
        first: The field to compare with.
        second: The other one, in the same unit.
        unit: That unit.
        contours: The step between the contours.
        ticks: The step between the labels   [°].
    """
    signed = second - first
    top = VARIABLES["difference"].limits(signed)["vmax"]
    kinds = {"difference": (signed, -top), "size_of_difference": (np.abs(signed), 0.0)}
    for ax, (name, (field, low)) in zip(axes, kinds.items(), strict=True):
        limits = {"vmin": low, "vmax": top}
        image = field_map(
            ax, longitudes, latitudes, field, name, bar=False, ticks=ticks, **limits
        )
        add_contours(ax, longitudes, latitudes, first, contours)
        ax.set_title(VARIABLES[name].label)
        colour_bar(ax, image, unit, orientation="horizontal", aspect=20)


def coverage_map(
    ax: Axes,
    longitudes: Longitudes,
    latitudes: Latitudes,
    inside: Field,
    chance: tuple[float, float],
    *,
    stated: float = 0.9,
    ticks: float = 2,
):
    """How often the truth lay inside the interval at each place.

    White is the stated share, red is overconfident, blue too cautious. A line goes
    round the places that chance does not explain.

    Args:
        ax: The axis.
        longitudes: The cells' centres   [°].
        latitudes: The cells' centres   [°].
        inside: The share of the days on which the truth lay inside.
        chance: The lowest and highest share an honest method gives at one place. Days
            in a row are alike, so take it from fields drawn from the method itself.
        stated: p, the share the interval should hold.
        ticks: The step between the labels   [°].
    """
    image = field_map(
        ax,
        longitudes,
        latitudes,
        100 * inside,
        "coverage",
        bar=False,
        ticks=ticks,
        norm=TwoSlopeNorm(100 * stated, 0, 100),
    )
    outside = (inside < chance[0]) | (inside > chance[1])
    if outside.any() and not outside.all():
        ax.contour(
            longitudes,
            latitudes,
            outside.astype(float),
            [0.5],
            colors=INK,
            linewidths=1.1,
        )
    label = f"Days inside the {stated:.0%} interval [%]"
    bar = colour_bar(ax, image, label, extend="neither")
    bar.set_ticks([*np.linspace(0, 100 * stated, 4), 100])
    return image


def _extent(
    longitudes: Longitudes, latitudes: Latitudes
) -> tuple[float, float, float, float]:
    # the outer edges of the first and last cells
    dx, dy = np.diff(longitudes[:2])[0] / 2, np.diff(latitudes[:2])[0] / 2
    return (
        longitudes[0] - dx,
        longitudes[-1] + dx,
        latitudes[0] - dy,
        latitudes[-1] + dy,
    )


def source_map(
    ax: Axes,
    longitudes: Float[np.ndarray, " source"],
    latitudes: Float[np.ndarray, " source"],
    rates: Float[np.ndarray, " source"],
    box: tuple[float, float, float, float],
    *,
    limits: tuple[float, float] = (100.0, 5000.0),
    biggest: float = 260.0,
    ticks: float = 1,
):
    """Sources as circles: area and colour both follow the rate, small ones on top.

    Args:
        ax: The axis.
        longitudes: Where each source is   [°].
        latitudes: Where each source is   [°].
        rates: The emission rate of each   [kg/h].
        box: West, east, south, north   [°].
        limits: The ends of the logarithmic colour scale   [kg/h].
        biggest: The area of the largest circle   [pt²].
        ticks: The step between the labels   [°].
    """
    order = np.argsort(rates)[::-1]
    frame_map(ax, box, ticks)
    add_grid(ax)
    dots = ax.scatter(
        longitudes[order],
        latitudes[order],
        s=biggest * rates[order] / rates.max(),
        c=rates[order],
        cmap=colour_map("matter"),
        norm=LogNorm(*limits),
        lw=0.5,
        edgecolor="white",
    )
    colour_bar(ax, dots, "Emission rate [kg/h]")
    return dots
