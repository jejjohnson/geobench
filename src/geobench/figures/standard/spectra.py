"""Spectra on two readings of one axis, frequency below and scale above; and how far a
map can be trusted by wavelength and period."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from jaxtyping import Float
from matplotlib import contour
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure
from matplotlib.ticker import LogLocator, NullFormatter, NullLocator
from scipy import interpolate

from geobench.figures.standard.style import (
    BEHIND_TEXT,
    INK,
    MUTED,
    add_grid,
    colour_bar,
    colour_map,
)


Wavenumbers = Float[np.ndarray, " wavenumber"]
Frequencies = Float[np.ndarray, " frequency"]
Plane = Float[np.ndarray, "frequency wavenumber"]


def spectrum_lines(
    ax: Axes,
    spectra: Mapping[str, tuple[Wavenumbers, Float[np.ndarray, " wavenumber"], str]],
    label: str,
) -> None:
    """Power spectra on log axes, each in its own colour.

    Args:
        ax: The axis; `scale_axis` finishes it.
        spectra: For each field, the wavenumbers above zero, the power and the colour.
        label: The power and its unit.
    """
    for name, (wavenumbers, power, colour) in spectra.items():
        ax.loglog(wavenumbers, power, color=colour, label=name)
    ax.set_ylabel(label)
    ax.legend(loc="lower left")


def scale_axis(
    ax: Axes, scale_label: str, frequency_label: str, ticks: Sequence[float]
) -> None:
    """Frequency below on a log axis, and its inverse, the scale, above.

    Args:
        ax: The axis, with its lines drawn.
        scale_label: What is above, such as "Wavelength [km]".
        frequency_label: What is below, such as "Wavenumber [cycle/km]".
        ticks: The scales to label.
    """
    ax.set_xscale("log")
    ax.set_xlabel(frequency_label)
    add_grid(ax)
    # The upper axis takes its log scale from the lower one: setting it here mirrors it.
    top = ax.secondary_xaxis("top", functions=(_inverse, _inverse))
    top.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
    top.xaxis.set_minor_locator(NullLocator())
    top.set_xlabel(scale_label)
    ax.spines["top"].set_visible(True)


def _inverse(value: np.ndarray) -> np.ndarray:
    return 1 / np.maximum(value, 1e-12)


def add_slope(
    ax: Axes,
    slope: float,
    ends: tuple[float, float],
    power: float,
    name: str | None = None,
) -> None:
    """A reference power law s in P(k) ∝ kˢ, through `power` at the first of its ends.

    Args:
        ax: The axis, on log scales.
        slope: s.
        ends: Where the line starts and stops   [frequency].
        power: Its height at the start.
        name: How the slope is written, such as "−11/3".
    """
    along = np.asarray(ends)
    heights = power * (along / along[0]) ** slope
    ax.plot(along, heights, "--", color=MUTED, lw=1.1)
    middle = np.sqrt(np.prod(along)), np.sqrt(np.prod(heights))
    place = {"xytext": (5, 4), "textcoords": "offset points", "bbox": BEHIND_TEXT}
    text = f"slope {name or slope}"
    ax.annotate(text, middle, fontsize=9, color=MUTED, **place)


# --- wavelength against period ---


def finer_plane(
    wavenumbers: Wavenumbers, frequencies: Frequencies, field: Plane, times: int = 8
) -> tuple[Wavenumbers, Frequencies, Plane]:
    """A plane on a finer grid in log k and log f, which never leaves its values' range.

    Args:
        wavenumbers: k, above zero and increasing.
        frequencies: f, above zero and increasing.
        field: The values.
        times: How many times more points along each axis.
    """
    across, upward = np.log(wavenumbers), np.log(frequencies)
    fine_across, fine_upward = (
        np.linspace(axis[0], axis[-1], times * len(axis)) for axis in (across, upward)
    )
    along = interpolate.PchipInterpolator(across, field, axis=1)(fine_across)
    fine = interpolate.PchipInterpolator(upward, along, axis=0)(fine_upward)
    return np.exp(fine_across), np.exp(fine_upward), fine


def resolved_scales(
    wavenumbers: Wavenumbers, frequencies: Frequencies, score: Plane, level: float = 0.5
) -> tuple[float, float]:
    """The shortest wavelength and the shortest period where the score is `level`.

    Returns:
        Both in the units of 1 / k and 1 / f, or NaN when no place has that score.
    """
    lines = (
        Figure().add_subplot().contour(1 / wavenumbers, 1 / frequencies, score, [level])
    )
    points = [line for line in lines.allsegs[0] if len(line)]
    if not points:
        return np.nan, np.nan
    shortest = np.concatenate(points).min(axis=0)
    return float(shortest[0]), float(shortest[1])


def _scale_axes(
    ax: Axes,
    wavenumbers: Wavenumbers,
    frequencies: Frequencies,
    *,
    periods: bool = True,
) -> None:
    # both on log axes and both reversed: large and slow is at the lower left
    ax.set(xscale="log", yscale="log", xlabel="Wavelength [km]")
    ax.set_xlim(1 / wavenumbers[0], 1 / wavenumbers[-1])
    ax.set_ylim(1 / frequencies[0], 1 / frequencies[-1])
    if periods:
        ax.set_ylabel("Period [days]")
    ax.xaxis.set_major_locator(LogLocator(10, subs=(1, 3)))
    ax.yaxis.set_major_locator(LogLocator(10, subs=(1, 2, 5)))
    add_grid(ax, over_image=True)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(lambda value, _: f"{value:g}")
        axis.set_minor_locator(LogLocator(10, subs=np.arange(2, 10)))
        axis.set_minor_formatter(NullFormatter())
    ax.spines[:].set_visible(True)


def space_time_limits(
    ax: Axes,
    wavenumbers: Wavenumbers,
    frequencies: Frequencies,
    power: Plane,
    scores: Mapping[str, tuple[Plane, str]],
) -> None:
    """Every map's limit in one panel, over the power there is to resolve.

    Each line is a score of one half: the map is right below and to the left of it. The
    legend gives the shortest wavelength and the shortest period on the line.

    Args:
        ax: The axis.
        wavenumbers: Above zero   [cycle/km].
        frequencies: Above zero   [cycle/day].
        power: The spectrum of the truth.
        scores: For each map, 1 − power of its error / power of the truth, and its
            colour.
    """
    top = np.ceil(np.log10(power.max()))
    greys = LinearSegmentedColormap.from_list("power", ["#ffffff", "#aeb6c0"])
    wavelengths, periods = 1 / wavenumbers, 1 / frequencies
    shades = {"cmap": greys, "norm": LogNorm(), "extend": "min"}
    ax.contourf(
        wavelengths, periods, power, 10.0 ** np.arange(top - 8, top + 1), **shades
    )
    for name, (score, colour) in scores.items():
        shortest, quickest = resolved_scales(wavenumbers, frequencies, score)
        ax.contour(wavelengths, periods, score, [0.5], colors=colour, linewidths=2.6)
        label = f"{name}: {shortest:.0f} km, {quickest:.0f} days"
        ax.plot([], [], color=colour, lw=2.6, label=label)
    _scale_axes(ax, wavenumbers, frequencies)
    heading = {"title": "Resolved down to", "title_fontsize": 9, "alignment": "left"}
    ax.legend(loc="upper right", **heading)


def space_time_scores(
    axes: Sequence[Axes],
    wavenumbers: Wavenumbers,
    frequencies: Frequencies,
    scores: Mapping[str, tuple[Plane, str]],
) -> None:
    """The score of each map by wavelength and period, a panel per map, red to blue.

    Grey is a score below a tenth, where there is nothing to trust. The line is a half.

    Args:
        axes: One axis per map.
        wavenumbers: Above zero   [cycle/km].
        frequencies: Above zero   [cycle/day].
        scores: As in `space_time_limits`.
    """
    # without the darkest red and blue
    shades = colour_map("RdBu").resampled(12)(np.arange(2, 11))
    wavelengths, periods = 1 / wavenumbers, 1 / frequencies
    levels = np.linspace(0.1, 1, 10)
    image: contour.ContourSet
    for index, (ax, (name, (score, colour))) in enumerate(
        zip(axes, scores.items(), strict=True)
    ):
        fill = {"colors": ["#e4e4e4", *shades], "extend": "min"}
        image = ax.contourf(wavelengths, periods, score, levels, **fill)
        ax.contour(wavelengths, periods, score, [0.5], colors=INK, linewidths=1.8)
        _scale_axes(ax, wavenumbers, frequencies, periods=index == 0)
        ax.tick_params(labelleft=index == 0)
        ax.set_title(name, color=colour, fontsize=9.5)
    beside = {"orientation": "horizontal", "shrink": 0.7, "aspect": 34}
    bar = colour_bar(axes, image, "Score", extend="min", **beside)
    bar.set_ticks([0.1, 0.3, 0.5, 0.7, 0.9])
    bar.ax.axvline(0.5, color=INK, lw=1.8)
