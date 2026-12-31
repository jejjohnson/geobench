"""Profiles in depth: a section, a temperature-salinity diagram, the error by depth."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from jaxtyping import Float
from matplotlib.axes import Axes
from matplotlib.ticker import FixedLocator

from geobench.figures.standard.style import (
    INK,
    MISSING,
    MUTED,
    VARIABLES,
    add_grid,
    colour_bar,
    colour_map,
    date_axis,
)


Layers = Float[np.ndarray, " layer"]


def depth_section(
    ax: Axes,
    times: np.ndarray,
    depths: Float[np.ndarray, " depth"],
    field: Float[np.ndarray, "depth profile"],
    variable: str,
    *,
    contours: Sequence[float] = (),
    **colours: Any,
):
    """Depth downwards against time; the ticks on top mark the profiles behind it.

    Args:
        ax: The axis.
        times: When each profile was made, `datetime64`.
        depths: From the surface down   [m].
        field: The values, NaN (grey) where there is none.
        variable: Its name in `VARIABLES`.
        contours: Values to draw a line at.
        colours: `vmin` and `vmax`, to share a scale.
    """
    style = VARIABLES[variable]
    colours = {**style.limits(field), **colours}
    ax.set_facecolor(MISSING)
    cells = {"shading": "nearest", "rasterized": True}
    shades = colour_map(style.colours)
    image = ax.pcolormesh(times, depths, field, cmap=shades, **cells, **colours)
    if contours:
        lines = ax.contour(times, depths, field, contours, colors=INK, linewidths=0.6)
        ax.clabel(lines, fmt="%g", fontsize=8)
    ax.plot(times, np.zeros(len(times)), "|", color=INK, ms=6, clip_on=False)
    ax.set(ylabel="Depth [m]", ylim=(depths.max(), 0))
    date_axis(ax.xaxis)
    add_grid(ax, over_image=True)
    colour_bar(ax, image, style.title)
    return image


def ts_diagram(
    ax: Axes,
    salinity: Float[np.ndarray, "..."],
    temperature: Float[np.ndarray, "..."],
    depths: Float[np.ndarray, "..."],
    density: Callable[[np.ndarray, np.ndarray], np.ndarray],
):
    """Conservative temperature against absolute salinity, over lines of equal density.

    Args:
        ax: The axis.
        salinity: Absolute salinity of each reading, NaN where there is none   [g/kg].
        temperature: Conservative temperature of each   [°C].
        depths: Where each was taken   [m].
        density: σ₀ of a salinity and a temperature, such as `gsw.sigma0`   [kg/m³].
    """
    known = np.isfinite(salinity) & np.isfinite(temperature)
    salinity, temperature, depths = salinity[known], temperature[known], depths[known]
    across = np.linspace(salinity.min() - 0.1, salinity.max() + 0.1, 80)
    upward = np.linspace(temperature.min() - 1, temperature.max() + 1, 80)
    mesh = density(*np.meshgrid(across, upward))
    levels = np.arange(np.floor(mesh.min()), np.ceil(mesh.max()) + 0.5, 0.5)
    thin = {"colors": "#8fa3b8", "linewidths": 0.9}
    lines = ax.contour(across, upward, mesh, levels, **thin)
    ax.clabel(lines, fmt="%.1f", fontsize=8, colors=MUTED)
    # the shallow readings, which are few, on top
    order = np.argsort(depths)[::-1]
    dots = ax.scatter(
        salinity[order],
        temperature[order],
        c=depths[order],
        s=3,
        lw=0,
        cmap=colour_map("deep"),
        rasterized=True,
    )
    add_grid(ax)
    ax.set(xlabel="Absolute salinity [g/kg]", ylabel="Conservative temperature [°C]")
    colour_bar(ax, dots, "Depth [m]", extend="neither").ax.invert_yaxis()
    return dots


@dataclasses.dataclass(frozen=True)
class DepthCurves:
    """One method's lines of `error_by_depth`.

    Args:
        rmse: The true error in each layer.
        stated: The error the method states.
        inside: The share of the readings inside its interval.
        low: The lower end of the true error's range, from whole profiles drawn again.
        high: Its upper end.
        colour: The method's colour.
    """

    rmse: Layers
    stated: Layers
    inside: Layers
    low: Layers
    high: Layers
    colour: str


def error_by_depth(
    axes: Sequence[Axes],
    depths: Layers,
    methods: Mapping[str, DepthCurves],
    ticks: Sequence[float],
    label: str,
    *,
    stated: float = 0.9,
) -> None:
    """True and stated error on the left, the share inside the interval on the right.

    The depth axis is stretched near the surface (its square root), where errors change
    most. `geobench.scores.calibration.scores_by_layer` computes the lines.

    Args:
        axes: Two axes that share y.
        depths: The middle of each layer   [m].
        methods: The lines of each method.
        ticks: The depths to label, from 0 to the bottom   [m].
        label: The error and its unit.
        stated: p, the share the interval should hold.
    """
    errors, shares = axes
    for name, curves in methods.items():
        colour = curves.colour
        errors.fill_betweenx(
            depths, curves.low, curves.high, color=colour, alpha=0.18, lw=0
        )
        errors.plot(curves.rmse, depths, color=colour, label=name)
        errors.plot(curves.stated, depths, "--", color=colour, lw=1.4)
        shares.plot(100 * curves.inside, depths, "o-", color=colour, ms=3)
    errors.plot([], [], color=MUTED, label="true, with its range")
    errors.plot([], [], "--", color=MUTED, lw=1.4, label="stated")
    shares.axvline(100 * stated, color=INK, lw=0.9)

    # --- the stretched axis ---
    steps = np.linspace(ticks[:-1], ticks[1:], 5)[1:-1]
    for ax in axes:
        ax.set_yscale("function", functions=(_signed_root, _signed_square))
        ax.set_ylim(ticks[-1], 0)
        ax.set_yticks(ticks)
        add_grid(ax)
        ax.yaxis.set_minor_locator(FixedLocator(np.sort(steps.ravel())))
    errors.set(xlabel=label, ylabel="Depth [m]")
    errors.set_xlim(left=0)
    shares.set(xlabel=f"Inside the {stated:.0%} interval [%]", xlim=(0, 100))
    errors.legend(loc="lower right")


def _signed_root(depth: np.ndarray) -> np.ndarray:
    # √|z| with the sign of z, since matplotlib also asks about places above the surface
    return np.sign(depth) * np.sqrt(np.abs(depth))


def _signed_square(root: np.ndarray) -> np.ndarray:
    return np.sign(root) * np.square(root)
