"""The mean NO₂ of February over a shipping lane, as a Gaussian process, and three ways to solve it.

Places are in km east and north of 84° E, 4° N, and NO₂ is in µmol/m². Two models:

    month   y = m + f(x) + ε
    days    y = m + f(x) + g_day(x) + ε, with a field g of its own for every day

f and g are Matérn-3/2. The full A = K + noise² I of 138,770 readings would take 154 GB, so it is only ever read in
blocks of rows.
"""

from pathlib import Path
from typing import NamedTuple

import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
EAST, NORTH = CONFIG["east"], CONFIG["north"]  # km in a degree, at 6° N
HIDDEN = CONFIG["hidden"]  # February
FIT = CONFIG["fit"]  # readings for the settings and for the check against the factor
SETTINGS = {
    "month": ("size", "reach", "noise"),
    "days": ("size", "reach", "noise", "day_size", "day_reach"),
}


class Pixels(NamedTuple):
    x: np.ndarray  # (N, 3): km east, km north, day
    y: np.ndarray  # (N,): µmol/m² above `mean`


def load():
    """The readings, the hidden days, and the mean of the readings."""
    table = np.load(HERE / "data/no2.npy").astype(float)
    x = np.c_[(table[:, 1] - 84) * EAST, (table[:, 2] - 4) * NORTH, table[:, 0]]
    hidden = np.isin(table[:, 0], HIDDEN)
    mean = table[~hidden, 3].mean()
    y = table[:, 3] - mean
    return Pixels(x[~hidden], y[~hidden]), Pixels(x[hidden], y[hidden]), mean


def some(pixels, count=FIT):
    chosen = np.random.default_rng(CONFIG["seed"]).choice(
        len(pixels.y), count, replace=False
    )
    return Pixels(pixels.x[chosen], pixels.y[chosen])


def apart(a, b):
    """Distances in km, (len(a), len(b))."""
    return jnp.sqrt((a[:, 0:1] - b[:, 0]) ** 2 + (a[:, 1:2] - b[:, 1]) ** 2)


def matern(r, reach):
    s = np.sqrt(3) * r / reach
    return (1 + s) * jnp.exp(-s)


def month(theta, a, b):
    """cov(f(a), f(b)): what the map is made of."""
    return theta["size"] ** 2 * matern(apart(a, b), theta["reach"])


def kernel(theta, a, b):
    """cov of two readings without their noise."""
    r = apart(a, b)
    k = theta["size"] ** 2 * matern(r, theta["reach"])
    if "day_size" in theta:
        k = k + theta["day_size"] ** 2 * matern(r, theta["day_reach"]) * (
            a[:, 2:3] == b[:, 2]
        )
    return k


class Rows(lx.AbstractLinearOperator):
    """K of all readings, computed a block of rows at a time and never stored."""

    x: jax.Array
    theta: dict

    def mv(self, v):
        blocks = jnp.arange(len(self.x))
        return jax.lax.map(
            lambda i: kernel(self.theta, self.x[i][None], self.x)[0] @ v,
            blocks,
            batch_size=512,
        )

    def as_matrix(self):
        return kernel(self.theta, self.x, self.x)

    def transpose(self):
        return self

    def in_structure(self):
        return jax.ShapeDtypeStruct((len(self.x),), self.x.dtype)

    out_structure = in_structure


for ask in (lx.is_symmetric, lx.is_positive_semidefinite):
    ask.register(Rows)(lambda _: True)
for ask in (lx.is_negative_semidefinite, lx.is_diagonal, lx.is_tridiagonal, lx.has_unit_diagonal, lx.is_lower_triangular, lx.is_upper_triangular):  # fmt: skip
    ask.register(Rows)(lambda _: False)


@gl.submatrix.register(Rows)
def _(operator, rows, columns):
    return kernel(operator.theta, operator.x[rows], operator.x[columns])


def system(theta, x):
    """A = K + noise² I."""
    K = Rows(x, theta)
    noise = theta["noise"] ** 2 * lx.IdentityLinearOperator(K.in_structure())
    return lx.TaggedLinearOperator(K + noise, lx.positive_semidefinite_tag)


def to_map(theta, places, x, v, block=256):
    """K_*X v for the month's field only: (P, 2), (N, 3), (N, S) → (P, S)."""
    part = jax.jit(lambda at: month(theta, at, x) @ v)
    return np.concatenate(
        [np.asarray(part(places[i : i + block])) for i in range(0, len(places), block)]
    )
