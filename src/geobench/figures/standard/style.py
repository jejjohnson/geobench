"""What every standard plot shares: size, type, grid, and the colours of variables."""

from __future__ import annotations

import dataclasses
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.colors import Colormap, LinearSegmentedColormap, LogNorm
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.ticker import AutoMinorLocator, LogLocator, MaxNLocator, NullFormatter


# inches: one column, still readable on a phone
WIDTH = 5.2
INK, MUTED = "#191919", "#666666"
GRID, MINOR_GRID = "#c4c4c4", "#e6e6e6"
LAND, MISSING = "#d8d5cf", "#e9e9e9"
CHANCE = "#e4e4e0"
# Too cautious, and overconfident; blue is also the first method of a plot.
BLUE, RED = "#257de0", "#d03b3b"
# The second and the third line beside a blue one.
ORANGE, GREEN = "#f47230", "#00a383"
BEHIND_TEXT = {"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5}

# Colours of the cmocean maps at even steps (Thyng et al. 2016, MIT licence), so that
# the package itself is not needed.
_COLOURS = {
    "balance": (
        "181c43 263276 2548b0 0f6abd 3888ba 65a2bc 98bac5 c7d2d7 f1eceb "
        "e2c7be d7a290 cc7d63 bf573a ae2e24 8d1029 630e23 3c0912"
    ),
    "thermal": (
        "042333 082e54 19337c 39339e 563b9c 6d4694 83508f 995889 b15f82 "
        "c96775 df7064 f07f50 f99341 fcac3c f9c641 f2e14d e8fa5b"
    ),
    "haline": (
        "2a186c 2d219d 14439c 0f5b90 206e8b 2f8089 3c9387 48a682 5ab978 "
        "7acb67 aad85c d8e273 fdef9a"
    ),
    "speed": (
        "fffdcd f1e4a0 e1cd73 c9ba45 aaac20 879f08 5f920c 39831c 187328 "
        "0b5f2d 144b2a 193721 172313"
    ),
    "deep": ("fdfecc bbe6ac 78cea3 55aea3 488e9e 3f6e97 404c8b 3b315a 281a2c"),
    "dense": ("e6f1f1 b1d6e3 86b9e3 7397e4 7871d5 784db2 6e2d84 591750 360e24"),
    "matter": ("feedb0 f9c187 f29567 e66a54 ce4356 ab2960 821c63 571756 2f0f3e"),
}


def colour_map(name: str) -> Colormap:
    """One of the ocean's colour maps by name, or any of matplotlib's.

    Examples:
        >>> colour_map("balance").name, colour_map("viridis").name
        ('balance', 'viridis')
    """
    if name not in _COLOURS:
        return plt.get_cmap(name)
    steps = [f"#{step}" for step in _COLOURS[name].split()]
    return LinearSegmentedColormap.from_list(name, steps)


@dataclasses.dataclass(frozen=True)
class Variable:
    """How one variable is drawn, the same in every plot.

    Args:
        label: Its name on an axis or a colour bar.
        unit: Its unit, or nothing.
        colours: The name of its colour map, for `colour_map`.
        scale: "low to high", "from zero" or "around zero".
    """

    label: str
    unit: str
    colours: str
    scale: str = "low to high"

    @property
    def title(self) -> str:
        """The label with its unit."""
        return f"{self.label} [{self.unit}]" if self.unit else self.label

    def limits(self, *fields: np.ndarray, keep: float = 98.0) -> dict[str, float]:
        """One colour range for all the fields, without the outer 2 % of their values.

        Examples:
            >>> Variable("Difference", "m", "RdBu_r", "around zero").limits(
            ...     np.array([-3.0, 1.0]), keep=100
            ... )
            {'vmin': -3.0, 'vmax': 3.0}
        """
        values = np.concatenate([np.ravel(field) for field in fields])
        values = values[np.isfinite(values)]
        if self.scale == "around zero":
            top = float(np.percentile(np.abs(values), keep))
            return {"vmin": -top, "vmax": top}
        low, high = np.percentile(values, [100 - keep, keep])
        return {"vmin": 0.0 if self.scale == "from zero" else float(low), "vmax": high}


VARIABLES = {
    "height": Variable("Sea surface height", "m", "viridis"),
    "height_anomaly": Variable("Sea level anomaly", "m", "balance", "around zero"),
    "temperature": Variable("Temperature", "°C", "thermal"),
    "salinity": Variable("Absolute salinity", "g/kg", "haline"),
    "speed": Variable("Current speed", "m/s", "speed", "from zero"),
    "spread": Variable("Standard deviation", "m", "Purples", "from zero"),
    "error": Variable("RMSE", "m", "Reds", "from zero"),
    # red is overconfident, blue too cautious
    "coverage": Variable("Truth inside the interval", "%", "RdBu"),
    # red and blue when the sign matters, reds when only the size does
    "difference": Variable("Difference", "m", "RdBu_r", "around zero"),
    "size_of_difference": Variable("Size of difference", "m", "Reds", "from zero"),
}


def use_style() -> None:
    """Set matplotlib's defaults to those of every standard plot."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "lines.linewidth": 1.8,
            "lines.solid_capstyle": "round",
            "legend.framealpha": 0.9,
            "legend.edgecolor": "none",
            "legend.fontsize": 9,
            "figure.constrained_layout.use": True,
            "savefig.dpi": 200,
        }
    )


def new_figure(rows: int = 1, columns: int = 1, height: float = 3.4, **settings: Any):
    """A figure of the standard width and its axes, as `matplotlib.pyplot.subplots`."""
    return plt.subplots(rows, columns, figsize=(WIDTH, height), **settings)


def add_grid(ax: Axes, *, over_image: bool = False) -> None:
    """Major and minor grid lines, once the axes have their scales.

    Over an image the lines are half-transparent grey, so that both ends of a colour map
    show them; elsewhere they lie behind the data.
    """
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(_minor_locator(axis))
        axis.set_minor_formatter(NullFormatter())
    if over_image:
        ax.set_axisbelow(False)
        ax.grid(which="major", color="#808080", lw=0.6, alpha=0.6)
        ax.grid(which="minor", color="#808080", lw=0.4, alpha=0.3)
    else:
        ax.grid(which="major", color=GRID, lw=0.7)
        ax.grid(which="minor", color=MINOR_GRID, lw=0.5)
    ax.tick_params(which="minor", length=2)


def _minor_locator(axis: Axis):
    if isinstance(axis.get_major_locator(), AutoDateLocator):
        return AutoDateLocator(minticks=10, maxticks=24)
    if axis.get_scale() != "log":
        return AutoMinorLocator()
    low, high = np.sort(axis.get_view_interval())
    # past six decades, lines at 2 to 9 would fill the plot: mark each decade instead
    steps = [1.0] if high / low > 1e6 else np.arange(2, 10)
    return LogLocator(10, subs=steps, numticks=99)


def date_axis(axis: Axis) -> None:
    """Dates with as few characters as they need."""
    locator = AutoDateLocator(minticks=3, maxticks=7)
    axis.set_major_locator(locator)
    axis.set_major_formatter(ConciseDateFormatter(locator, show_offset=False))


def colour_bar(axes, image, label: str, extend: str | None = None, **settings: Any):
    """A thin colour bar: beside one axis, or shared by several. No arrow below zero.

    Args:
        axes: One axis or several.
        image: What the bar explains.
        label: The variable and its unit.
        extend: Which ends get an arrow; chosen from the lowest colour when not given.
        settings: More arguments of `Figure.colorbar`.
    """
    figure = np.ravel(axes)[0].figure
    extend = extend or ("max" if image.norm.vmin == 0 else "both")
    settings = {"shrink": 0.85, "aspect": 26, "pad": 0.02, **settings}
    bar = figure.colorbar(image, ax=axes, extend=extend, **settings)
    bar.set_label(label)
    if not isinstance(image.norm, LogNorm):
        most = 5 if bar.orientation == "horizontal" else 8
        bar.locator = MaxNLocator(most, steps=[1, 2, 5, 10])
        bar.update_ticks()
    bar.outline.set_visible(False)
    return bar


def legend_above(ax: Axes, columns: int = 3) -> None:
    """The legend on top of the axis, where it hides no line."""
    ax.legend(ncols=columns, loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0.1)
