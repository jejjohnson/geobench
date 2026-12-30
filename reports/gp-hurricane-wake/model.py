"""The readings, the kernel, and a sparse GP that is trained on a few hundred random readings at a time.

What the readings say about the values at the inducing places is kept in two sums, `Uᵀ D⁻¹ y` and `I + Uᵀ D⁻¹ U`, with
`U = K_XZ L_ZZ⁻ᵀ`. A batch gives a noisy guess of both, and the running average of these guesses is the natural-gradient
step of stochastic variational inference. The settings and the places follow the slope of `pyrox_gp.svgp_elbo`.
"""

import json
from functools import partial
from pathlib import Path
from typing import NamedTuple

import h5py
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import optax
import pyrox_gp as px
from jax.scipy.linalg import solve_triangular

from geobench.tutorials.globe import equal_area_map
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).parent
SEED = CONFIG["seed"]
MIDDLE = CONFIG["middle"]  # the middle of the flat map, degrees north and east
HOURS = CONFIG["hours"]  # looks per night
NIGHTS = CONFIG["nights"]
SIDE = CONFIG[
    "side"
]  # km: pixels of one night in the same square count as one reading (`shared.py` measures it)
MIDNIGHT = CONFIG["midnight"]  # the middle of the seven looks, in days after 0 UTC
BATCH, PLACES, STEPS = CONFIG["batch"], CONFIG["places"], CONFIG["steps"]
BUOYS = CONFIG["buoys"]


class Settings(NamedTuple):
    size: float  # °C
    reach: float  # km
    days: float
    noise: float  # °C


GUESS = Settings(*CONFIG["guess"])


def flat(lat, lon):
    """Degrees to km east and north of `MIDDLE`, on a flat map that keeps every area."""
    return equal_area_map(lat, lon, MIDDLE)


def celsius(code):
    """The stored numbers as °C (0 stands for no reading, so leave those out)."""
    return code / 100 + 10


class Sea:
    """The pixels of 175 hours, and the squares that they are counted in."""

    def __init__(self, side=SIDE):
        with np.load(HERE / "data/goes.npz") as file:
            self.sst, self.time, lat, lon = (
                file[name] for name in ("sst", "time", "lat", "lon")
            )
        self.lat, self.lon = lat, lon
        self.pixel = flat(
            np.nan_to_num(lat, nan=0.0), np.nan_to_num(lon, nan=0.0)
        ).reshape(-1, 2)
        self.hour, self.row = (
            part.astype("u4") for part in np.divmod(np.flatnonzero(self.sst), lat.size)
        )
        self.square = np.floor((self.pixel + 2000) / side).astype(int) @ [1000, 1]
        self.night = self.hour // HOURS
        self.keep = np.ones(len(self.hour), bool)
        self.sort()

    def __len__(self):
        return len(self.hour)

    def sort(self):
        """Put the kept readings of one night and square next to each other."""
        kept = np.flatnonzero(self.keep).astype("u4")
        code = (self.night[kept].astype("i8") << 24) | self.square[self.row[kept]]
        self.order = kept[np.argsort(code, kind="stable")]
        _, self.start, self.count = np.unique(
            np.sort(code), return_index=True, return_counts=True
        )

    @property
    def groups(self):
        return len(self.start)

    def at(self, i):
        """Place (km, km), day and temperature (°C) of the readings `i`."""
        hour, row = self.hour[i], self.row[i]
        x = np.concatenate([self.pixel[row], self.time[hour, None]], 1)
        return x, celsius(self.sst.reshape(len(self.time), -1)[hour, row])

    def batch(self, rng, size, grouped):
        """Random readings: one of a random group, or any one of them."""
        if grouped:
            g = rng.integers(self.groups, size=size)
            i = self.order[self.start[g] + rng.integers(self.count[g])]
        else:
            i = self.order[rng.integers(len(self.order), size=size)]
        return self.at(i)


def kernel(log_settings):
    size, reach, days, _ = jnp.exp(log_settings)
    return kl.Matern(jnp.stack([reach, reach, days]), size**2, nu=1.5)


def likelihood(log_settings):
    return px.GaussianLikelihood(jnp.exp(log_settings[3]) ** 2)


def sparse(log_settings, places):
    return px.SparseGPPrior(kernel(log_settings), Z=places, jitter=1e-5)


# ---- the exact GP, for a few thousand readings


@jax.jit
def exact_score(log_settings, x, y):
    A = kernel(log_settings)(x, x) + jnp.exp(log_settings[3]) ** 2 * jnp.eye(len(y))
    root = jnp.linalg.cholesky(A)
    white = solve_triangular(root, y, lower=True)
    return (
        -0.5 * (white @ white + len(y) * jnp.log(2 * jnp.pi))
        - jnp.log(jnp.diag(root)).sum()
    )


@jax.jit
def exact_predict(log_settings, x, y, new):
    k = kernel(log_settings)
    root = jnp.linalg.cholesky(
        k(x, x) + jnp.exp(log_settings[3]) ** 2 * jnp.eye(len(y))
    )
    cross = solve_triangular(root, k(x, new), lower=True)
    return cross.T @ solve_triangular(root, y, lower=True), k.diag(new) - (
        cross**2
    ).sum(0)


@jax.jit
def exact_weights(log_settings, x, y):
    A = kernel(log_settings)(x, x) + jnp.exp(log_settings[3]) ** 2 * jnp.eye(len(y))
    return jax.scipy.linalg.cho_solve((jnp.linalg.cholesky(A), True), y)


# ---- the summary q(u), kept as its two sums


class Summary(NamedTuple):
    b: jax.Array  # Uᵀ D⁻¹ y, (M,)
    B: jax.Array  # I + Uᵀ D⁻¹ U, (M, M)

    @classmethod
    def empty(cls, count):
        return cls(jnp.zeros(count), jnp.eye(count))

    def guide(self):
        """q(w) = 𝒩(B⁻¹ b, B⁻¹), as pyrox's whitened guide."""
        half = solve_triangular(
            jnp.linalg.cholesky(self.B), jnp.eye(len(self.b)), lower=True
        ).T
        return px.WhitenedGuide(half @ (half.T @ self.b), half)


def patterns(log_settings, places, x):
    K_zz, K_xz, _ = sparse(log_settings, places).predictive_blocks(x)
    return solve_triangular(jnp.linalg.cholesky(K_zz.as_matrix()), K_xz.T, lower=True).T


def sums(log_settings, places, x, y, weight):
    """Uᵀ D⁻¹ y and Uᵀ D⁻¹ U, with the diagonal `weight` of D⁻¹ (a number, or one for each reading)."""
    U = patterns(log_settings, places, x)
    return U.T @ (weight * y), (U.T * weight) @ U


@partial(jax.jit, static_argnames="total")
def average(state, log_settings, places, x, y, rho, total):
    """The running average: (1 − ρ) old + ρ what this batch says about all `total` readings."""
    b, B = sums(
        log_settings, places, x, y, total / len(y) / jnp.exp(log_settings[3]) ** 2
    )
    return Summary(
        (1 - rho) * state.b + rho * b, (1 - rho) * state.B + rho * (jnp.eye(len(b)) + B)
    )


def bound(log_settings, places, guide, x, y, total=None):
    return px.svgp_elbo(
        sparse(log_settings, places),
        guide,
        likelihood(log_settings),
        x,
        y,
        num_data=total,
    )


@jax.jit
def predict(log_settings, places, state, new):
    return sparse(log_settings, places).condition(state.guide()).predict(new)


def in_blocks(function, new, block=20_000):
    parts = [
        function(jnp.asarray(new[i : i + block])) for i in range(0, len(new), block)
    ]
    return tuple(
        np.concatenate([np.asarray(p[k]) for p in parts]) for k in range(len(parts[0]))
    )


# ---- training

MOVE = jnp.array(
    CONFIG["move"]
)  # km, km, days: a step of Adam for a place, in these units
MOVERS = optax.adam(CONFIG["mover_rate"])


@partial(jax.jit, static_argnames="total")
def climb(theta, places, state, memory, x, y, rho, total):
    """One step: the batch into the summary, then the settings and the places up the slope of the bound per reading."""
    state = average(state, theta, places, x, y, rho, total)
    guide = state.guide()
    loss = lambda theta, scaled: (
        -bound(theta, scaled * MOVE, guide, x, y, total) / total
    )
    value, slopes = jax.value_and_grad(loss, (0, 1))(theta, places / MOVE)
    change, memory = MOVERS.update(slopes, memory)
    return theta + change[0], places + change[1] * MOVE, state, memory, -value


def train(
    sea,
    level,
    theta,
    places,
    rng,
    *,
    grouped,
    steps=STEPS,
    batch=BATCH,
    last=100,
    look=None,
):
    """`steps` batches for everything, then `last` more with the settings and the places held still.

    `look(step, theta, places, state)` is called now and then."""
    total = sea.groups if grouped else len(sea.order)
    state, memory, values = (
        Summary.empty(len(places)),
        MOVERS.init((theta, places / MOVE)),
        [],
    )
    for step in range(steps):
        x, y = (jnp.asarray(v) for v in sea.batch(rng, batch, grouped))
        theta, places, state, memory, value = climb(
            theta, places, state, memory, x, y - level, max(0.05, 1 / (step + 1)), total
        )
        values.append(float(value))
        if look and (step % 20 == 0 or step == steps - 1):
            look(step, theta, places, state)
    state = settle(
        sea, level, theta, places, rng, grouped=grouped, steps=last, batch=batch
    )
    return theta, places, state, values


def settle(sea, level, theta, places, rng, *, grouped, steps, batch=BATCH):
    """The plain average over `steps` batches, with fixed settings and places."""
    total, state = sea.groups if grouped else len(sea.order), Summary.empty(len(places))
    for step in range(steps):
        x, y = (jnp.asarray(v) for v in sea.batch(rng, batch, grouped))
        state = average(state, theta, places, x, y - level, 1 / (step + 1), total)
    return state


def first_places(sea, count, rng, theta, grouped=True):
    """`count` of 15,000 random readings, each the one that the others say the least about."""
    x, _ = sea.batch(rng, 15_000, grouped)
    return px.init_inducing(
        jnp.asarray(x),
        count,
        kernel=kernel(theta),
        method="greedy",
        key=jax.random.key(CONFIG["seed_first_places"]),
    )


def guess():
    return jnp.log(jnp.array(GUESS))


def save(name, theta, places, state, **more):
    np.savez_compressed(
        HERE / f"fits/{name}.npz",
        theta=theta,
        places=places,
        b=state.b,
        B=np.asarray(state.B),
        **more,
    )


def load(name):
    with np.load(HERE / f"fits/{name}.npz") as file:
        return (
            jnp.asarray(file["theta"]),
            jnp.asarray(file["places"]),
            Summary(jnp.asarray(file["b"]), jnp.asarray(file["B"])),
        )


# ---- the buoys


def read_buoy(name):
    """Place (km, km), and the mean temperature between 3 and 10 UTC of every night (nan if there is none)."""
    with h5py.File(HERE / f"data/buoy_{name}.nc") as file:
        water, good = (
            file["sea_surface_temperature"][:].astype(float) - 273.15,
            file["sea_surface_temperature_qc"][:] == 1,
        )
        day = (file["time"][:] - 1693526400) / 86400  # since 1 September 2023, 0 UTC
        lat, lon = (
            float(np.median(file[part][:])) for part in ("latitude", "longitude")
        )
    good &= (day % 1 > 3 / 24) & (day % 1 < 10 / 24)
    night = np.floor(day).astype(int)
    return (lat, lon), np.array(
        [
            water[good & (night == n)].mean() if (good & (night == n)).any() else np.nan
            for n in range(NIGHTS)
        ]
    )


def write_json(name, said):
    (HERE / f"fits/{name}.json").write_text(
        json.dumps(said, indent=1, default=float) + "\n"
    )
