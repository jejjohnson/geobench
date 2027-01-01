"""What the five pages of chapter 20 share: a plume made of puffs that predicts a picture,
the fit of it, and the simulated plumes and the ground of chapter 19."""

import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
from balance import MADE, SOURCE, draw_mask, mass_and_length
from jax.scipy.fft import dctn
from jax.scipy.special import ndtr

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
BIN = CONFIG["bin"]
HOUR = 3600
# what a fit looks for, in the order of its vector z; then the bends of the chain
NAMES = ("rate", "turn", "along", "aside", "width", "growth")
BENDS = CONFIG["bends"]["count"]
SIZE = len(NAMES) + BENDS
STRAIGHT = jnp.arange(SIZE) < len(NAMES)  # what a chain without bends may change
BENT = jnp.ones(SIZE, bool)


def cells(picture):
    """The mean of each block of BIN x BIN pixels."""
    rows, columns = (n // BIN for n in picture.shape)
    blocks = picture[: rows * BIN, : columns * BIN].reshape(rows, BIN, columns, BIN)
    return blocks.mean((1, 3))


def edges(count, zero, size):
    """The edges of the cells of a picture, in m from the leak. The leaks of chapter 19
    sit in the corner of their pixel."""
    return (jnp.arange(count + 1) - zero) * size


def grid(shape, source=SOURCE, size=MADE["size"]):
    """The edges of the rows and of the columns of a picture [m]."""
    return tuple(edges(n, z, size) for n, z in zip(shape, source, strict=True))


PIXELS = grid(MADE["cells"])
CELLS = tuple(
    edges(n // BIN, z / BIN, BIN * MADE["size"])
    for n, z in zip(MADE["cells"], SOURCE, strict=True)
)
WAY = (jnp.arange(CONFIG["puffs"]["count"]) + 0.5) * CONFIG["puffs"]["every"]
KNOTS = (jnp.arange(BENDS) + 0.5) * (
    CONFIG["puffs"]["count"] * CONFIG["puffs"]["every"] / BENDS
)


def real(z):
    """The parameters behind a vector of standard normal numbers: ln(Q/U) with Q/U in
    kg/m, the turn [rad], the place of the leak along the picture and aside [m], ln of
    the width at 1 km [m], the power of its growth, and the slopes of the bends."""
    between = lambda limits, z: limits[0] + (limits[1] - limits[0]) * ndtr(z)
    return jnp.concatenate(
        [
            jnp.log(CONFIG["rate"][0]) + CONFIG["rate"][1] * z[:1],
            CONFIG["turn"] * z[1:2],
            CONFIG["place"] * z[2:4],
            between(np.log(CONFIG["width"]), z[4:5]),
            between(CONFIG["growth"], z[5:6]),
            CONFIG["bends"]["slope"] * z[6:],
        ]
    )


def puffs(t):
    """Where each puff of a chain is, along the picture and aside [m], and its width."""
    off = jnp.cumsum(jnp.interp(WAY, KNOTS, t[len(NAMES) :])) * CONFIG["puffs"]["every"]
    c, s = jnp.cos(t[1]), jnp.sin(t[1])
    wide = jnp.exp(t[4]) * (WAY / 1000) ** t[5]
    return (
        t[2] + c * WAY - s * off,
        t[3] + s * WAY + c * off,
        jnp.hypot(CONFIG["puffs"]["start"], wide),
    )


def chain(t, where=CELLS):
    """The gas of a chain of puffs, as the mean of each cell   [kg m⁻²].

    Ω = Σ_k (Q/U) Δ N(x; x_k, w_k² I), averaged over each cell

    Args:
        t: what `real` gives.
        where: the edges of the rows and of the columns [m].
    """
    x, y, wide = puffs(t)
    share = [
        jnp.diff(ndtr((edge - at[:, None]) / wide[:, None]), axis=1)
        for edge, at in zip(where, (y, x), strict=True)
    ]
    size = (where[0][1] - where[0][0]) * (where[1][1] - where[1][0])
    mass = jnp.exp(t[0]) * CONFIG["puffs"]["every"]  # kg in a puff
    return mass * jnp.einsum("pr,pc->rc", *share) / size


def waves(picture):
    """A picture as a sum of cosine waves. The errors of the ground hang together from
    cell to cell, but hardly from wave to wave."""
    return dctn(picture, norm="ortho")


class Reader(eqx.Module):
    """What the filter of chapter 13 makes of some gas, and the noise of the ground."""

    unit: float  # kg m⁻² in 1 ppm m
    gas: jax.Array  # ppm m, and what the filter reads of it
    reads: jax.Array
    ground: jax.Array  # the variance of each wave of clean ground [ppm² m²]
    clumps: jax.Array  # how the error of the plume is shared out over the waves, mean 1

    def __call__(self, gas):
        """ppm m that the filter reads of a gas in kg m⁻²."""
        return jnp.interp(gas / self.unit, self.gas, self.reads)

    def picture(self, t, where=CELLS):
        """The picture that a chain of puffs predicts [ppm m]."""
        return self(chain(t, where))

    def variance(self, own):
        """The variance of each wave of a leftover: the ground, and a plume that is off
        by `own` in a typical cell [ppm² m²]."""
        return self.ground + own**2 * self.clumps


def reader_of(ground, clumps=None):
    """The reader for a ground of chapter 19. Without `clumps`, the error of the plume
    jumps from cell to cell."""
    rng = np.random.default_rng(CONFIG["ground"]["seed"])
    clean = [
        waves(cells(ground.piece(rng, MADE["cells"])))
        for _ in range(CONFIG["ground"]["pieces"])
    ]
    return Reader(
        ground.unit,
        jnp.array(ground.gas),
        jnp.array(ground.reads),
        jnp.mean(jnp.square(jnp.array(clean)), 0),
        jnp.ones(clean[0].shape) if clumps is None else jnp.asarray(clumps),
    )


def own_error(reader, left):
    """How far off the plume is in each cell, beyond the ground [ppm m]: the value that
    makes the leftover most likely."""
    tries = jnp.r_[0.0, jnp.geomspace(*CONFIG["own_error"])]
    square = waves(left) ** 2

    def cost(own):
        variance = reader.variance(own)
        return jnp.sum(square / variance + jnp.log(variance))

    return tries[jnp.argmin(jax.vmap(cost)(tries))]


def solve(reader, picture, predict, start):
    """The z whose picture fits best, from a start.

    Args:
        predict: the picture that a z predicts [ppm m].

    Returns:
        z, the error of the plume itself [ppm m], the covariance of z that the slopes at
        the best fit give, and the cost: less is better.
    """
    rule = CONFIG["solver"]
    solver = optx.LevenbergMarquardt(rtol=rule["tolerance"], atol=rule["tolerance"])

    def away(z, own):
        """Everything that a fit wants to be small: each wave of the leftover, in
        standard deviations, and z itself, which is what we thought before."""
        left = waves(picture - predict(z))
        return jnp.concatenate([(left / jnp.sqrt(reader.variance(own))).ravel(), z])

    z, own = start, jnp.sqrt(5 * reader.ground.mean())
    for _ in range(rule["rounds"]):
        z = optx.least_squares(
            away, solver, z, own, max_steps=rule["steps"], throw=False
        ).value
        own = own_error(reader, picture - predict(z))
    slopes = jax.jacfwd(away)(z, own)
    cost = 0.5 * jnp.sum(away(z, own) ** 2)
    cost += 0.5 * jnp.sum(jnp.log(reader.variance(own)))
    return z, own, jnp.linalg.inv(slopes.T @ slopes), cost


@jax.jit
def fit(reader, picture, start, may):
    """The chain that fits a picture best, from a start: what `solve` returns. `may` says
    which numbers of z can change."""
    keep = lambda z: jnp.where(may, z, 0)
    z, *rest = solve(reader, picture, lambda z: reader.picture(real(keep(z))), start)
    return keep(z), *rest


@jax.jit
def best_fit(reader, picture, start, may):
    """The best of some fits that start in directions around the first guess."""
    turns = jnp.radians(jnp.array(CONFIG["solver"]["starts"])) / CONFIG["turn"]
    starts = jnp.tile(start, (len(turns), 1)).at[:, 1].add(turns)
    found = jax.vmap(fit, (None, None, 0, None))(reader, picture, starts, may)
    return jax.tree.map(lambda v: v[jnp.nanargmin(found[3])], found[:3])


def shared_out(left, ground):
    """How the error of the plume is shared out over the waves: the mean square of some
    leftovers beyond the ground, in rings of waves of about the same size."""
    square = np.mean([np.square(waves(one)) for one in left], 0) - np.array(ground)
    rows, columns = (
        n / m for n, m in zip(np.indices(square.shape), square.shape, strict=True)
    )
    size, rings = np.hypot(rows, columns), CONFIG["rings"]
    edges = np.geomspace(rings["first"], size.max(), rings["count"])
    ring = np.digitize(size, edges, right=True)
    mean = np.bincount(ring.ravel(), square.ravel()) / np.bincount(ring.ravel())
    shape = np.maximum(mean, CONFIG["rings"]["least"] * square.mean())[ring]
    return shape / shape.mean()


def save(name, values):
    """Write `fits/<name>.json`."""
    file = HERE / f"fits/{name}.json"
    file.write_text(json.dumps(values, indent=1, allow_nan=False))


def start_at(line, turn=0.0):
    """Where a fit begins: kg of gas in a metre of way, and a direction [rad]."""
    middle, spread = CONFIG["rate"]
    first = jnp.zeros(SIZE).at[0].set(jnp.log(line / middle) / spread)
    return first.at[1].set(turn / CONFIG["turn"])


def first_guess(reading, ground):
    """A start from chapter 19: the mass in the mask over the way that it covers, and
    the direction from the leak to the middle of the gas."""
    mask = draw_mask(reading, ground)
    if not mask.any():
        return start_at(CONFIG["rate"][0])
    mass, far = mass_and_length(reading, mask, ground)["circle"]
    rows, columns = np.nonzero(mask)
    gas = np.maximum(reading[mask], 0)
    aside = (gas * (rows + 0.5 - SOURCE[0])).sum()
    along = (gas * (columns + 0.5 - SOURCE[1])).sum()
    return start_at(max(mass, 1.0) / far, float(np.arctan2(aside, along)))
