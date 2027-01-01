"""What the pages of chapter 21 share: the desert as light and not as a map, a plume
inside the light model, and the fit of both at once."""

import json
import sys
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
# chapters 19 and 20: the simulated plumes and the smooth plume
sys.path += [str(REPORTS / f"ftm-{r}") for r in ("mass-balance", "plume-inversion")]

from balance import MADE, SOURCE
from inversion import (
    CONFIG as PLUME,
    STRAIGHT,
    chain,
    grid,
    real,
)

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
FINE = CONFIG["fine"]
ROWS, COLUMNS = (slice(*CONFIG["frame"][k]) for k in ("rows", "columns"))
SHAPE = ROWS.stop - ROWS.start, COLUMNS.stop - COLUMNS.start
LEAK = SOURCE[0] - ROWS.start, SOURCE[1] - COLUMNS.start  # its pixel in the frame
PARAMS = int(STRAIGHT.sum())  # of a smooth plume


def parts(shape=SHAPE, leak=LEAK, size=MADE["size"], *, fine=FINE):
    """The edges of the parts of the pixels of a picture, rows and columns [m]."""
    inner = lambda pair: tuple(fine * v for v in pair)
    return grid(inner(shape), inner(leak), size / fine)


class Light(eqx.Module):
    """From gas to light, as a spectrometer sees it against the ground of a scene.

    A spectrum here is W (ln y − μ): the logarithm of the light less that of the ground,
    whitened by the covariance of the ground, so that clean ground scatters by 1 in
    every direction. All spectra that gas can make lie in a few directions, the columns
    of `basis`, and the first is the one that the matched filter looks at. The shares of
    the light that are left lie in a few directions too, `shares`, so that the parts of
    a pixel are averaged there and not in every channel.
    """

    unit: float  # kg m⁻² in 1 ppm m
    gas: jax.Array  # ppm m
    kept: jax.Array  # ln of the share of the light that is left, (gas, channel)
    basis: jax.Array  # (channel, direction)
    shares: jax.Array  # (direction, channel)
    fine: int = eqx.field(static=True)

    def pixels(self, parts):
        """The mean over the parts of each pixel."""
        n, (rows, columns, *rest) = self.fine, parts.shape
        return parts.reshape(rows // n, n, columns // n, n, *rest).mean((1, 3))

    def between(self, table, gas):
        """A table over `self.gas`, read at some gas in kg m⁻²."""
        x = gas / self.unit
        i = jnp.clip(jnp.searchsorted(self.gas, x) - 1, 0, len(self.gas) - 2)
        part = (x - self.gas[i]) / (self.gas[i + 1] - self.gas[i])
        part = jnp.minimum(part, 1)[..., None]  # more gas than the table has: its last
        return table[i] * (1 - part) + table[i + 1] * part

    def left(self, gas):
        """ln of the share of the light that some gas in kg m⁻² leaves, by channel."""
        return self.between(self.kept, gas)

    def spectra(self, parts, inside=True):
        """What the pixels see of the gas in their parts, (row, column, channel): the
        mean of the light over the parts or, if not `inside`, the light under the mean
        gas."""
        if inside:
            table = jnp.exp(self.kept) @ self.shares.T
            return jnp.log(self.pixels(self.between(table, parts)) @ self.shares)
        return self.left(self.pixels(parts))


class Sky:
    """The desert scene, and the light model that belongs to it."""

    def __init__(self):
        with np.load(HERE / "fits/sky.npz") as f:
            # ln(light) less that of the ground, (row, column, channel)
            self.cube, self.clean = f["cube"], f["clean"]
            self.whiten, self.faint = f["whiten"], f["faint"]
            self.gas, self.kept, self.nm = f["gas"], f["kept"], f["nm"]
            self.unit, self.size = float(f["unit"]), float(f["size"])
            self.wrong = {n: f[n] for n in ("shift", "strong")}
        self.noise = 1 / float(np.linalg.norm(self.whiten @ self.faint))  # ppm m
        self.light = self.light_of(self.kept)
        self.empty = self.cube.copy()
        rng = np.random.default_rng(CONFIG["seed"])
        for c in range(self.cube.shape[1]):
            good, bad = (np.flatnonzero(self.clean[:, c] == v) for v in (True, False))
            self.empty[bad, c] = self.empty[rng.choice(good, len(bad)), c]

    def light_of(self, kept, fine=FINE):
        """The light model for a table of ln(the light that is left), (gas, channel)."""
        gas, kept = np.r_[0, self.gas], np.r_[np.zeros((1, kept.shape[1])), kept]
        first = self.whiten @ self.faint * self.noise
        rest = kept @ self.whiten.T
        rest -= np.outer(rest @ first, first)
        others = np.linalg.svd(rest, full_matrices=False)[2]
        few = CONFIG["directions"]
        return Light(
            self.unit,
            jnp.array(gas),
            jnp.array(kept),
            jnp.array(self.whiten.T @ np.c_[first, others[: few - 1].T]),
            jnp.array(np.linalg.svd(np.exp(kept), full_matrices=False)[2][:few]),
            fine,
        )

    def piece(self, rng, shape=SHAPE):
        """The light of a clean piece of the desert less its mean, turned over at
        random, (row, column, channel)."""
        while True:
            r, c = (
                rng.integers(0, n - m + 1)
                for n, m in zip(self.clean.shape, shape, strict=True)
            )
            box = slice(r, r + shape[0]), slice(c, c + shape[1])
            if self.clean[box].mean() > CONFIG["mostly_clean"]:
                return self.empty[box][:: rng.choice([-1, 1])]


def solve(away, start, *args):
    """The z that makes a list of misfits smallest, and the covariance that the slopes
    there give."""
    rule = CONFIG["solver"]
    solver = optx.LevenbergMarquardt(rtol=rule["tolerance"], atol=rule["tolerance"])
    z = optx.least_squares(
        away, solver, start, args, max_steps=rule["steps"], throw=False
    ).value
    slopes = jax.jacfwd(away)(z, args)
    return z, jnp.linalg.inv(slopes.T @ slopes)


def smooth_z(z):
    """The z of a straight chain as `inversion` has it, without bends."""
    return jnp.r_[z, jnp.zeros(len(STRAIGHT) - PARAMS)]


def smooth(z, where):
    """The gas of a straight chain of puffs in each part of a picture, kg m⁻²."""
    return chain(real(smooth_z(z)), where)


WAYS = ("line", "curve", "one")  # what a fit takes the light for


def misfit(light, seen, gas, way):
    """What a plume leaves of the light, a few directions a pixel, and how 1 ppm m more
    of gas would change each direction.

    `gas` is that of the parts of the pixels if `way` is "one", and of the pixels if
    not. `way` is "line" for a map that takes the darkness for the gas itself, "curve"
    for the light under the mean gas of each pixel, and "one" for the mean light of its
    parts.
    """
    at = light.pixels(gas) if way == "one" else gas
    if way == "line":
        slope = (light.kept[1] @ light.basis / light.gas[1]).at[1:].set(0)
        left = (seen - at[..., None] / light.unit * slope).at[..., 1:].set(0)
        return left, jnp.broadcast_to(slope, left.shape)
    spectra = light.spectra(gas) if way == "one" else light.left(gas)
    left = seen - spectra @ light.basis
    return left, (light.left(at + light.unit) - light.left(at)) @ light.basis


def edges_for(light, seen, way, leak=LEAK):
    """The edges that `smooth` needs for the gas that `misfit` takes."""
    return parts(seen.shape[:2], leak, fine=light.fine if way == "one" else 1)


def usual(wind=0.0):
    """The z that we believe in before we look: a middling plume, straight downwind."""
    return jnp.zeros(PARAMS).at[1].set(wind / PLUME["turn"])


def cost_of(light, seen, z, own, way, leak=LEAK, wind=0.0):
    """How badly a plume fits: −2 ln of the likelihood and of what we thought before."""
    left, slope = misfit(light, seen, smooth(z, edges_for(light, seen, way, leak)), way)
    part, size = along(left, slope)
    variance = 1 + (own * size) ** 2
    rest = jnp.sum(left**2) - jnp.sum(part**2)
    before = jnp.sum((z - usual(wind)) ** 2)
    return rest + jnp.sum(part**2 / variance + jnp.log(variance)) + before


def fit_ways(light, seen, leak=LEAK, wind=0.0):
    """Three fits of one plume, by `WAYS`. The map is fitted first, from a few
    directions, and the others start where it ends."""
    turns = wind + np.radians(CONFIG["solver"]["starts"])
    out, starts = {}, [usual(t) for t in turns]
    for way in WAYS:
        found = [one_model(light, seen, z, way, leak, wind) for z in starts]
        cost = [float(cost_of(light, seen, f[0], f[2], way, leak, wind)) for f in found]
        z, bars, own = found[int(np.nanargmin(cost))]
        ln = PLUME["rate"][1]
        out[way] = dict(
            z=np.asarray(z),
            line=PLUME["rate"][0] * float(np.exp(ln * z[0])),  # kg/m
            bar=ln * float(bars[0, 0]) ** 0.5,  # of ln(line)
            own=float(own),
        )
        starts = [z]
    return out


def along(left, slope):
    """The part of a leftover that a bit more or less gas explains, and the slopes'
    lengths."""
    size = jnp.linalg.norm(slope, axis=-1)
    return (left * slope).sum(-1) / size, size


def own_error(left, slope):
    """How much gas a pixel holds beyond the smooth plume or short of it [ppm m]: the
    value that makes the leftover most likely."""
    tries = jnp.r_[0.0, jnp.geomspace(*CONFIG["own_error"])]
    part, size = along(left, slope)

    def cost(own):
        variance = 1 + (own * size) ** 2
        return jnp.sum(part**2 / variance + jnp.log(variance))

    return tries[jnp.argmin(jax.vmap(cost)(tries))]


@eqx.filter_jit
def one_model(light: Light, seen: Any, start, way="one", leak=LEAK, wind=0.0):
    """Fits a smooth plume to the light itself, and finds how torn the real one is.

    Args:
        seen: the spectra in the directions of `light.basis`, (row, column, direction).
        start: the z where it starts.
        way: see `misfit`.
        leak: its pixel in the picture.

    Returns:
        z, its covariance, and how much gas a pixel holds beyond the plume [ppm m].
    """
    where = edges_for(light, seen, way, leak)

    def away(z, args):
        left, slope = misfit(light, seen, smooth(z, where), way)
        part, size = along(left, slope)
        less = 1 / jnp.sqrt(1 + (args[0] * size) ** 2) - 1
        left = left + (part * less / size)[..., None] * slope
        return jnp.r_[left.ravel(), z - usual(wind)]

    z, own = start, jnp.array(5 / jnp.linalg.norm(light.kept[1] @ light.basis))
    for _ in range(CONFIG["solver"]["rounds"]):
        z, bars = solve(away, z, own)
        own = own_error(*misfit(light, seen, smooth(z, where), way))
    return z, bars, own


def save(name, values):
    """Write `fits/<name>.json`."""
    (HERE / "fits").mkdir(exist_ok=True)
    file = HERE / f"fits/{name}.json"
    file.write_text(json.dumps(values, indent=1, allow_nan=False))
