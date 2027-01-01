"""The referee of ragged plumes: puffs of gas in a wind that wanders. A plume has
the gas that a smooth one of the same leak has, in another place.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from jaxtyping import Float
from scipy.signal import lfilter
from scipy.special import ndtr


def wandering_gusts(
    rng: np.random.Generator,
    steps: int,
    every: float,
    strong: tuple[float, float],
    lasts: tuple[float, float],
) -> Float[np.ndarray, " steps"]:
    """An Ornstein-Uhlenbeck path of gusts, as a share of the mean wind.

    u_k = a u_{k−1} + √(1 − a²) ε_k, a = exp(−δt / τ), and the gusts are s u

    Args:
        rng: the source of randomness. s is uniform and τ log-uniform.
        steps: how many steps of time.
        every: δt between two steps   [s].
        strong: the smallest and the largest s.
        lasts: the shortest and the longest τ   [s].

    Returns:
        s u, one number for each step.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> gusts = wandering_gusts(rng, 200_000, 1.0, (0.3, 0.3), (5.0, 5.0))
        >>> round(float(gusts.std()), 1)
        0.3
    """
    keep = np.exp(-every / np.exp(rng.uniform(*np.log(lasts))))
    kicks = rng.normal(size=steps) * np.sqrt(1 - keep**2)
    kicks[0] = rng.normal()
    return rng.uniform(*strong) * lfilter([1], [1, -keep], kicks)


def puff_plume_column(
    rng: np.random.Generator,
    source_rate: float,
    wind_speed: float,
    cell_size: float,
    cells: int,
    rule: Mapping[str, Any],
) -> Float[np.ndarray, "cells cells"]:
    """Column mass of puffs that a steady leak lets go in a wandering wind.

    Ω(x) = Σ_k m_k N(x; x_k, σ(|x_k|)² I), averaged over each cell, with
    Σ_k m_k = Q T and σ(d) = w a d / √(1 + b d)

    The source is in the middle of the grid, and the wind blows anywhere.

    Args:
        rng: the source of randomness.
        source_rate: Q   [kg s⁻¹].
        wind_speed: the mean wind   [m s⁻¹].
        cell_size: the side of a cell   [m].
        cells: how many cells a side of the grid has.
        rule: `every`, the time between two puffs   [s]; `slow` and `fast`, the
            `strong` and `lasts` of `wandering_gusts`; `spread`, the a (`near`)
            and b (`bend`) of σ; `wide`, the smallest and the largest w;
            `uneven`, the same for the spread of ln m_k; `longer`, how long the
            leak has lasted, T: in a wind of `slowest` times the mean, the first
            puff is `reach` times as far as the edge.

    Returns:
        Ω   [kg m⁻²].
    """
    step = rule["every"]
    far = cells / 2 * cell_size * rule["longer"]["reach"]
    steps = int(np.ceil(far / (wind_speed * rule["longer"]["slowest"]) / step))
    along, across = (
        wind_speed
        * (
            base
            + wandering_gusts(rng, steps, step, **rule["slow"])
            + wandering_gusts(rng, steps, step, **rule["fast"])
        )
        for base in (1.0, 0.0)
    )
    # where a puff is now: the wind since it left, the last puff first   [m]
    x = (np.cumsum(along[::-1]) - along[::-1] / 2) * step
    y = (np.cumsum(across[::-1]) - across[::-1] / 2) * step
    # σ(d) = w a d / √(1 + b d), and never narrower than an eighth of a cell
    way = np.hypot(x, y)
    near, bend = rule["spread"]["near"], rule["spread"]["bend"]
    wide = near * way / np.sqrt(1 + bend * way)
    wide *= np.exp(rng.uniform(*np.log(rule["wide"])))
    wide = np.maximum(wide, cell_size / 8)
    # m_k   [kg]
    mass = np.exp(rng.uniform(*rule["uneven"]) * rng.normal(size=steps))
    mass *= source_rate * step / mass.mean()
    turn = rng.uniform(0, 2 * np.pi)
    east = np.cos(turn) * x - np.sin(turn) * y
    north = np.sin(turn) * x + np.cos(turn) * y
    edges = (np.arange(cells + 1) - cells / 2) * cell_size

    def inside(at: Float[np.ndarray, " puff"]) -> Float[np.ndarray, "puff cells"]:
        """The share of each puff that lies in each row or column."""
        return np.diff(ndtr((edges - at[:, None]) / wide[:, None]), axis=1)

    # Ω = Σ_k m_k (share in the row) (share in the column) / area
    return np.einsum("p,pr,pc->rc", mass, inside(north), inside(east)) / cell_size**2
