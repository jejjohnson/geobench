"""How right a method is, and how right its uncertainty: calibration, prediction against
observation, hits against false alarms, and the share of the largest sources."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from jaxtyping import Float
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from scipy import integrate

from geobench.figures.standard.style import (
    BEHIND_TEXT,
    BLUE,
    CHANCE,
    INK,
    RED,
    add_grid,
    colour_bar,
    colour_map,
    legend_above,
)


Shares = Float[np.ndarray, " share"]


def calibration_curve(
    ax: Axes,
    stated: Shares,
    methods: Mapping[str, tuple[Shares, str]],
    chance: tuple[Shares, Shares] | None = None,
) -> None:
    """How much each interval holds minus how much it states: zero is honest.

    Above zero is too cautious, below it overconfident. The difference shows small gaps
    that the usual diagonal hides.

    Args:
        ax: The axis.
        stated: p, the shares the central intervals state, from 0 to 1.
        methods: For each method, the share that lay inside (`share_inside`), and its
            colour.
        chance: The lowest and the highest share an honest method gives. Neighbours are
            alike, so take it from fields drawn from the method, not a binomial law.
    """
    if chance is not None:
        low, high = (100 * (side - stated) for side in chance)
        ax.fill_between(stated, low, high, color=CHANCE, lw=0, label="Chance")
    ax.axhline(0, color=INK, lw=0.9)
    for name, (inside, colour) in methods.items():
        ax.plot(stated, 100 * (inside - stated), color=colour, label=name)
    ax.set(xlabel="Stated share of the interval", xlim=(0, 1))
    ax.set_ylabel("Truly inside, minus stated [points]")
    ax.xaxis.set_major_formatter(lambda share, _: f"{share:.0%}")
    add_grid(ax)
    corner = {"transform": ax.transAxes, "ha": "right", "bbox": BEHIND_TEXT}
    ax.text(0.985, 0.97, "too cautious", color=BLUE, va="top", **corner)
    ax.text(0.985, 0.03, "overconfident", color=RED, va="bottom", **corner)
    legend_above(ax, columns=2)


def density_scatter(
    ax: Axes,
    observed: Float[np.ndarray, " reading"],
    predicted: Float[np.ndarray, " reading"],
    label: str,
    *,
    bins: int = 90,
) -> None:
    """Prediction against observation as counts, with the 1:1 line and three scores.

    Args:
        ax: The axis.
        observed: y.
        predicted: ŷ, in the same unit.
        label: The variable and its unit.
        bins: The cells along each axis.
    """
    both = np.concatenate([observed, predicted])
    low, high = np.percentile(both, [0.05, 99.95])
    counts, across, upward = np.histogram2d(
        observed, predicted, bins, [[low, high], [low, high]]
    )
    shown = np.where(counts > 0, counts, np.nan).T
    shades = {"cmap": colour_map("dense"), "norm": LogNorm(1, max(counts.max(), 2))}
    image = ax.pcolormesh(across, upward, shown, rasterized=True, **shades)
    ax.plot([low, high], [low, high], color=INK, lw=1)
    errors = predicted - observed
    lines = (
        f"RMSE {np.sqrt(np.mean(errors**2)):.3g}",
        f"bias {np.mean(errors):+.3g}",
        f"r {np.corrcoef(observed, predicted)[0, 1]:.3f}",
        f"n {errors.size:,}",
    )
    corner = {"transform": ax.transAxes, "va": "top", "bbox": BEHIND_TEXT}
    ax.text(0.04, 0.96, "\n".join(lines), linespacing=1.5, **corner)
    ax.set(xlabel=f"Observed {label}", ylabel=f"Predicted {label}", aspect="equal")
    ax.set(xlim=(low, high), ylim=(low, high))
    add_grid(ax)
    colour_bar(ax, image, "Readings per cell", extend="neither")


def roc_and_precision(
    axes: Sequence[Axes],
    methods: Mapping[
        str, tuple[Float[np.ndarray, " limit"], Float[np.ndarray, " limit"], str]
    ],
    base_rate: float,
) -> None:
    """Hits against false alarms on the left, precision against hits on the right.

    Precision follows from the two rates, H π / (H π + F (1 − π)) with π the base rate.
    With rare events the left panel alone looks too good.

    Args:
        axes: Two axes.
        methods: For each method, its false alarm rate F and its hit rate H at each
            warning limit, in either order (`diagnostix.skill.roc` gives both), and
            its colour.
        base_rate: π, how often the event happened.
    """
    left, right = axes
    for name, (false_alarms, hits, colour) in methods.items():
        # from no warning at all to a warning every time, whichever way the limits ran
        order = np.lexsort((hits, false_alarms))
        false_alarms, hits = false_alarms[order], hits[order]
        across, upward = np.r_[0, false_alarms, 1], np.r_[0, hits, 1]
        area = integrate.trapezoid(upward, across)
        left.plot(across, upward, color=colour, label=f"{name}, {area:.3f}")
        # H π / (H π + F (1 − π))
        caught = hits * base_rate
        warned = caught + false_alarms * (1 - base_rate)
        some = warned > 0
        right.plot(hits[some], caught[some] / warned[some], color=colour)
    left.plot([0, 1], [0, 1], "--", color=INK, lw=0.9)
    right.axhline(base_rate, ls="--", color=INK, lw=0.9)
    left.set(xlabel="False alarm rate", ylabel="Hit rate", title="ROC")
    right.set(xlabel="Hit rate (recall)", ylabel="Precision")
    right.set_title("Precision and recall")
    for ax in axes:
        ax.set(xlim=(0, 1), ylim=(0, 1.01), aspect="equal")
        ax.set_xticks(np.arange(0, 1.1, 0.25), ["0", ".25", ".5", ".75", "1"])
        add_grid(ax)
    left.legend(loc="lower right", title="Area", title_fontsize=9, alignment="left")


def exceedance(
    ax: Axes, sizes: Float[np.ndarray, " source"], label: str, *, share: float = 0.2
) -> float:
    """How many are at least this large, on log axes, and what the largest add up to.

    Args:
        ax: The axis.
        sizes: The size of each source, above zero.
        label: The size and its unit.
        share: Which part of the sources counts as the largest.

    Returns:
        The largest sources' share of the total.
    """
    order = np.sort(sizes)[::-1]
    ax.loglog(order, np.arange(1, order.size + 1) / order.size, color=INK)
    cut = max(round(share * order.size), 1)
    part = float(order[:cut].sum() / order.sum())
    ax.axvspan(order[cut - 1], order[0], color="#fde3d5", lw=0, zorder=0)
    text = f"The largest {share:.0%}\nmake up {part:.0%}\nof the total"
    ax.text(order[cut - 1] * 1.1, 0.7, text, va="top")
    ax.set(xlabel=label, ylabel="Share of sources at least this large")
    add_grid(ax)
    return part
