"""The referee of plumes in a wind that is made of eddies and grows with height.

The eddies carry puffs of gas about. Unlike in `puff_plume`, the wind at 10 m isn't the
wind that carries the gas, which is what an effective wind is calibrated for.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from jaxtyping import Float
from scipy.special import ndtr


# κ of the logarithmic wind profile
VON_KARMAN = 0.4


def wind_with_height(
    height: Float[np.ndarray, " *some"],
    wind_10m: float,
    roughness: float,
    depth: float,
    surface_share: float,
) -> Float[np.ndarray, " *some"]:
    """The mean wind at a height above the ground, under a mixed layer.

    U(z) = U₁₀ ln(1 + z/z₀) / ln(1 + 10/z₀), up to z = s h, and the same above

    Args:
        height: z   [m].
        wind_10m: U₁₀   [m s⁻¹].
        roughness: z₀   [m].
        depth: h, the depth of the mixed layer   [m].
        surface_share: s, the share of it where the wind still grows.

    Returns:
        U(z)   [m s⁻¹].

    Examples:
        >>> wind = wind_with_height(np.array([10.0, 50.0, 900.0]), 3, 0.01, 1000, 0.05)
        >>> wind.round(2).tolist()
        [3.0, 3.7, 3.7]
    """
    low = np.minimum(height, surface_share * depth)
    return wind_10m * np.log1p(low / roughness) / np.log1p(10 / roughness)


class Eddies:
    """A wind without divergence that goes nowhere on average: waves of random
    direction and size between the ground and the top of the mixed layer.

    Of the M waves, m has the numbers k (horizontal) and q = n π / h (vertical), and

        w = Σ_m a_m sin(q z) cos(k · x − ω t + φ)
        u = −Σ_m a_m cos(q z) (q / |k|) e_k sin(k · x − ω t + φ)

    so that ∂w/∂z + ∇ · u = 0 and no gas crosses the ground or the top. Small waves are
    weaker, a_m ∝ |K|^(−1/3), as in the cascade of Kolmogorov.

    Args:
        rng: the source of randomness.
        depth: h   [m].
        strength: the standard deviation of w over the whole layer   [m s⁻¹].
        rule: `waves`, M; `smallest`, the largest n; `flat`, the smallest and the
            largest |k| / q; `turns`, how many radians a wave turns in the time
            that its own wind needs to cross it, ω = turns · a_m |K|.
    """

    def __init__(
        self,
        rng: np.random.Generator,
        depth: float,
        strength: float,
        rule: Mapping[str, Any],
    ) -> None:
        count = rule["waves"]
        # n from 1 to the largest, as many in each octave
        n = np.floor(np.exp(rng.uniform(0, np.log(rule["smallest"] + 1), count)))
        up = n * np.pi / depth
        least, most = np.log(rule["flat"])
        along = up * np.exp(rng.uniform(least, most, count))
        size = np.hypot(up, along)
        high = size ** (-1 / 3)
        # the mean square of w over the layer is Σ a² / 4
        high *= strength / np.sqrt((high**2).sum() / 4)
        turn = rng.uniform(0, 2 * np.pi, count)
        self.up = up.astype("float32")
        self.kx = (along * np.cos(turn)).astype("float32")
        self.ky = (along * np.sin(turn)).astype("float32")
        self.high = high.astype("float32")
        self.across = (-high * up / along).astype("float32")
        self.ex, self.ey = (
            np.cos(turn).astype("float32"),
            np.sin(turn).astype("float32"),
        )
        self.omega = (rule["turns"] * high * size * rng.choice([-1, 1], count)).astype(
            "float32"
        )
        self.phase = rng.uniform(0, 2 * np.pi, count).astype("float32")

    def __call__(
        self,
        x: Float[np.ndarray, " puff"],
        y: Float[np.ndarray, " puff"],
        z: Float[np.ndarray, " puff"],
        time: float,
    ) -> tuple[Float[np.ndarray, " puff"], ...]:
        """(u, v, w) at some places and a time   [m s⁻¹]."""
        angle = np.outer(x, self.kx) + np.outer(y, self.ky)
        angle += self.phase - self.omega * np.float32(time)
        height = np.outer(z, self.up)
        flat = np.cos(height) * np.sin(angle) * self.across
        return (
            flat @ self.ex,
            flat @ self.ey,
            (np.sin(height) * np.cos(angle)) @ self.high,
        )


def eddy_plume_column(
    rng: np.random.Generator,
    source_rate: float,
    wind_10m: float,
    depth: float,
    strength: float,
    cell_size: float,
    cells: tuple[int, int],
    source: tuple[float, float],
    rule: Mapping[str, Any],
) -> Float[np.ndarray, "cross along"]:
    """Column mass of a steady leak at the ground, in a wind made of eddies.

    Ω(x) = Σ_k m_k N(x; x_k, σ_k² I), averaged over each cell, where puff k goes with
    U(z) + the eddies at its own height, and σ_k² = σ₀² + 2 D t_k

    The mean wind blows along the second axis.

    Args:
        rng: the source of randomness.
        source_rate: Q   [kg s⁻¹].
        wind_10m: U₁₀   [m s⁻¹].
        depth: h, the depth of the mixed layer   [m].
        strength: of the vertical wind of the eddies   [m s⁻¹].
        cell_size: the side of a cell   [m].
        cells: how many cells there are across the wind and along it.
        source: the cell of the leak, across and along, counted from 0 at the edge.
        rule: `step`, the time step   [s]; `puffs`, how many let go in each;
            `roughness`   [m] and `surface_share` of `wind_with_height`; `mixing`, D,
            what the smallest eddies do   [m² s⁻¹]; `start`, σ₀   [m]; `longer`, how
            long the leak has lasted: as long as the wind at 10 m needs for so many
            times the box; and what `Eddies` needs.

    Returns:
        Ω   [kg m⁻²].
    """
    step, each = rule["step"], rule["puffs"]
    far = (cells[1] - source[1]) * cell_size
    steps = int(np.ceil(rule["longer"] * far / wind_10m / step))
    eddies = Eddies(rng, depth, strength, rule)
    wind = lambda z: wind_with_height(
        z, wind_10m, rule["roughness"], depth, rule["surface_share"]
    )
    # the eddies drift with the wind above the surface layer
    drift = float(wind(np.array(depth)))
    x, y, z = (np.zeros(steps * each, "float32") for _ in range(3))
    friction = VON_KARMAN * wind_10m / np.log1p(10 / rule["roughness"])
    kick = np.sqrt(2 * rule["mixing"] * step)
    for k in range(steps):
        out = slice(0, (k + 1) * each)  # the puffs that have left
        # and are still over the box
        here = np.flatnonzero(x[out] < far + 4 * cell_size)
        a, b, c = x[here], y[here], z[here]
        u, v, w = eddies(a - drift * k * step, b, c, k * step)
        # K(z) = κ u* z (1 − z/h) near the ground, where the waves are too weak to lift
        rough = VON_KARMAN * friction
        lift = rough * c * (1 - c / depth) + rule["mixing"] / 10
        up = rough * (1 - 2 * c / depth) + w
        noise = rng.normal(size=(3, len(here))).astype("float32")
        x[here] = a + (wind(c) + u) * step + kick * noise[0]
        y[here] = b + v * step + kick * noise[1]
        c = np.abs(c + up * step + np.sqrt(2 * lift * step) * noise[2])
        z[here] = np.where(c > depth, 2 * depth - c, c)
    age = (steps - np.arange(steps * each) // each - 0.5) * step
    wide = np.sqrt(rule["start"] ** 2 + 2 * rule["mixing"] * age)
    mass = source_rate * step / each
    # the puffs that went out of the box stand still behind it, and don't count
    stay = x < far + 4 * cell_size
    x, y, wide = x[stay], y[stay], wide[stay]

    def inside(at: Float[np.ndarray, " puff"], count: int, zero: float):
        edges = (np.arange(count + 1) - zero) * cell_size
        return np.diff(ndtr((edges - at[:, None]) / wide[:, None]), axis=1)

    return (
        mass
        * np.einsum(
            "pr,pc->rc", inside(y, cells[0], source[0]), inside(x, cells[1], source[1])
        )
        / cell_size**2
    )
