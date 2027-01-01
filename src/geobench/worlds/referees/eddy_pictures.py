"""The referee of a leak that changes, seen more than once: one world of eddies, a
picture at each of several times, and what each release puts into it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from jaxtyping import Float
from scipy.special import ndtr

from geobench.worlds.referees.eddy_plume import VON_KARMAN, Eddies, wind_with_height


def eddy_pictures(
    rng: np.random.Generator,
    times: Sequence[float],
    releases: Float[np.ndarray, " edge"],
    wind_10m: float,
    depth: float,
    strength: float,
    cell_size: float,
    cells: tuple[int, int],
    source: tuple[float, float],
    rule: Mapping[str, Any],
) -> Float[np.ndarray, "time release cross along"]:
    """Column mass that a leak of 1 kg/s in each span of time puts into each picture.

    Ω(x, t) = Σ_j q_j G_j(x, t), where G_j holds the puffs that left between the edges
    j and j + 1 and are on their way at t

    The gas is a passive tracer, so any leak q(t) that is constant in each span is a sum
    of these. The world is that of `eddy_plume_column`: puffs under a wind that grows
    with height, in eddies that drift with it. The mean wind blows along the second
    axis.

    Args:
        rng: the source of randomness.
        times: when the pictures are taken, in order   [s].
        releases: the edges of the spans in which gas is let go, in order   [s].
        wind_10m: U₁₀   [m s⁻¹].
        depth: h, the depth of the mixed layer   [m].
        strength: of the vertical wind of the eddies   [m s⁻¹].
        cell_size: the side of a cell   [m].
        cells: how many cells there are across the wind and along it.
        source: the cell of the leak, across and along, counted from 0 at the edge.
        rule: what `eddy_plume_column` needs, without `longer`.

    Returns:
        G   [kg m⁻² per kg s⁻¹].

    Raises:
        ValueError: If a picture is taken before the first release.
    """
    if min(times) <= releases[0]:
        raise ValueError(f"a picture at {min(times)} s, before any gas is let go")
    step, each = rule["step"], rule["puffs"]
    far = (cells[1] - source[1] + 4) * cell_size
    born = np.arange(releases[0], min(releases[-1], max(times)), step)
    steps = int(np.ceil((max(times) - releases[0]) / step))
    eddies = Eddies(rng, depth, strength, rule)
    wind = lambda z: wind_with_height(
        z, wind_10m, rule["roughness"], depth, rule["surface_share"]
    )
    # the eddies drift with the wind above the surface layer
    drift = float(wind(np.array(depth)))
    x, y, z = (np.zeros(len(born) * each, "float32") for _ in range(3))
    friction = VON_KARMAN * wind_10m / np.log1p(10 / rule["roughness"])
    rough = VON_KARMAN * friction
    kick = np.sqrt(2 * rule["mixing"] * step)
    span = np.searchsorted(releases, np.repeat(born, each), side="right") - 1
    mass = step / each  # kg in a puff of 1 kg/s
    due = {max(round((t - releases[0]) / step), 1) for t in times}
    kept = {}
    for k in range(steps):
        out = min(k + 1, len(born)) * each  # the puffs that have left
        here = np.flatnonzero(x[:out] < far)  # and are still over the box
        a, b, c = x[here], y[here], z[here]
        now = k * step
        u, v, w = eddies(a - drift * now, b, c, now)
        # K(z) = κ u* z (1 − z/h) near the ground, where the waves are too weak to lift
        lift = rough * c * (1 - c / depth) + rule["mixing"] / 10
        up = rough * (1 - 2 * c / depth) + w
        noise = rng.normal(size=(3, len(here))).astype("float32")
        x[here] = a + (wind(c) + u) * step + kick * noise[0]
        y[here] = b + v * step + kick * noise[1]
        c = np.abs(c + up * step + np.sqrt(2 * lift * step) * noise[2])
        z[here] = np.where(c > depth, 2 * depth - c, c)
        if k + 1 in due:
            kept[k + 1] = x[:out].copy(), y[:out].copy()

    def inside(at: Float[np.ndarray, " puff"], wide, count: int, zero: float):
        edges = (np.arange(count + 1) - zero) * cell_size
        return np.diff(ndtr((edges - at[:, None]) / wide[:, None]), axis=1)

    pictures = np.zeros((len(times), len(releases) - 1, *cells))
    for i, t in enumerate(times):
        k = max(round((t - releases[0]) / step), 1)
        east, north = kept[k]
        age = (k - np.arange(len(east)) // each - 0.5) * step
        wide = np.sqrt(rule["start"] ** 2 + 2 * rule["mixing"] * age)
        # the puffs that went out of the box stand still behind it, and don't count
        for j in np.unique(span[: len(east)]):
            own = (span[: len(east)] == j) & (east < far)
            pictures[i, j] = mass * np.einsum(
                "pr,pc->rc",
                inside(north[own], wide[own], cells[0], source[0]),
                inside(east[own], wide[own], cells[1], source[1]),
            )
    return pictures / cell_size**2
