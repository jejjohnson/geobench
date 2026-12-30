"""Oxygen in the tropical Pacific as a Gaussian process in which every bottle listens to a few others.

    y = f(x) + ε,   f ~ GP(0, Matérn-3/2 in (km east / ℓ_e, km north / ℓ_n, metres down / ℓ_z)),   ε ~ N(0, noise²)

y is the oxygen (µmol/kg) without its mean profile. The table of all 104,642 bottles would take 88 GB. The Vecchia
approximation (gaussx_linalg.vecchia_*) solves one system of `NEIGHBOURS` equations per bottle instead.
"""

from pathlib import Path
from typing import NamedTuple

import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
NEIGHBOURS = CONFIG["neighbours"]
LOW = CONFIG["low"]  # µmol/kg: "almost no oxygen"
EVERY = CONFIG["every"]  # every tenth cruise is hidden from the fit
LEVELS = np.array(CONFIG["levels"])
FITTED = (
    "east",
    "north",
    "down",
    "noise",
)  # the size is the scatter of the bottles, see fit.py
GUESS = CONFIG["guess"]


class Bottles(NamedTuple):
    lon: np.ndarray  # ° E, 150 to 290
    lat: np.ndarray
    depth: np.ndarray  # m
    oxygen: np.ndarray  # µmol/kg
    cruise: np.ndarray
    station: np.ndarray

    def where(self, chosen):
        return Bottles(*(column[chosen] for column in self))

    @property
    def x(self):
        return places(self.lon, self.lat, self.depth)


def load():
    d = np.load(HERE / "data/bottles.npz")
    return Bottles(
        d["longitude"],
        d["latitude"],
        d["depth"],
        d["oxygen"],
        d["cruise"],
        d["station"],
    )


def hidden(bottles):
    """The bottles of every tenth cruise."""
    return np.isin(bottles.cruise, np.unique(bottles.cruise)[EVERY // 2 :: EVERY])


def places(lon, lat, depth):
    """Km east of 140° W, km north of the equator, and depth in metres, (N, 3)."""
    return np.stack([(lon - 220) * 111.2, lat * 111.2, depth], axis=1)


def profile(bottles):
    """The mean oxygen at `LEVELS`, straight in between, by least squares."""
    hats = np.stack(
        [np.interp(bottles.depth, LEVELS, row) for row in np.eye(len(LEVELS))], 1
    )
    return np.linalg.lstsq(hats, bottles.oxygen, rcond=None)[0]


def reach(theta):
    return jnp.stack([theta["east"], theta["north"], theta["down"]])


def kernel(theta):
    return kl.Matern(lengthscale=reach(theta), variance=theta["size"] ** 2, nu=1.5)


def spread_out(theta, x):
    """The maximin order in lengthscales."""
    return np.asarray(gl.maximin_ordering(jnp.asarray(x / np.asarray(reach(theta)))))


def score(theta, x, y, near):
    """log p̃(y), what `pyrox_gp.VecchiaGPPrior.log_marginal` gives; here on the pieces that the page explains."""
    weights, left = gl.vecchia_factors(
        kernel(theta), x, near, nugget=theta["noise"] ** 2
    )
    z = gl.vecchia_whiten(weights, left, near, y)
    return -0.5 * (z @ z + jnp.sum(jnp.log(2 * jnp.pi * left)))


def predict(theta, x, y, there, count=NEIGHBOURS, near=None, chunk=1024):
    """Mean and variance of f at each place from its own `count` readings, one place at a time."""
    k, nugget = kernel(theta), theta["noise"] ** 2
    if near is None:
        near = gl.vecchia_neighbors(
            k, x, num_neighbors=count, nugget=nugget, new_inputs=there
        )
    weights, left = gl.vecchia_factors(
        k, x, near, nugget=nugget, new_inputs=there, chunk_size=chunk
    )
    return np.asarray(jax.vmap(jnp.dot)(weights, y[near])), np.asarray(left)
