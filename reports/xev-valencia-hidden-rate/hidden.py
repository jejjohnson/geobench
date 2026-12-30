"""The wet days of València under a log-rate that has a hidden part: the chance of each day given the days before it, the posterior of the numbers, and draws of the hidden rate.

On day d the rate is λ_d = exp(β₀ + x_d · β + s g_d), and the chance of a wet day is 1 − exp(−λ_d), as in tutorial 16.4. The hidden part g is a Gaussian process with the kernel exp(−|d − d′| / ℓ). For this kernel all that tomorrow needs of the past is g today, so the days can be added up over a grid of values of g, and no path has to be drawn to fit the numbers.
"""

from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from rain import CONFIG as RAIN, daily_rain, log_chances, season
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings
from geobench.tutorials.weighted import weighted_draws


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
PRIOR = CONFIG["prior"]
FITS = HERE / "fits"
NUMBERS = ("level", "waves", "spread", "memory")


def record():
    """The days, whether each is wet, whether it was measured, and whether it is hidden from the fits that are scored."""
    rain = daily_rain()
    wet = (rain.fillna(0).to_numpy() >= RAIN["wet"]).astype(float)
    late = np.asarray(rain.index.year >= RAIN["hidden_from"])
    return rain, wet, rain.notna().to_numpy(), late


def log_counts(rate, wet):
    """The log-probability of a Poisson count of 0 or 1 a day, for the fit that takes a day for a tiny step."""
    return jnp.where(wet > 0, jnp.log(rate), 0.0) - rate


def moves(memory, cells):
    """The grid of g, the chance of each value on the first day, and of each move from one day to the next."""
    end = CONFIG["reach"]
    g = jnp.linspace(-end, end, cells)
    move = jnp.exp(
        -0.5 * (g - jnp.exp(-1 / memory) * g[:, None]) ** 2 / -jnp.expm1(-2 / memory)
    )
    first = jnp.exp(-0.5 * g**2)
    return g, first / first.sum(), move / move.sum(1, keepdims=True)


@partial(jax.jit, static_argnames=("cells", "poisson", "keep"))
def day_by_day(
    level,
    beta,
    spread,
    memory,
    waves,
    wet,
    there,
    cells=CONFIG["cells"],
    poisson=False,
    keep=False,
):
    """For each day the log of the chance of what came, given the days before it, and the chance of a wet day. With `keep`, also the law of g given the days until then."""
    g, first, move = moves(memory, cells)
    law = log_counts if poisson else log_chances

    def day(now, seen):
        base, y, counts = seen
        rate = jnp.exp(jnp.minimum(base + spread * g, CONFIG["top"]))
        before = now @ move
        weight = before * jnp.where(counts, jnp.exp(law(rate, y)), 1.0)
        total = weight.sum()
        now = weight / total
        out = jnp.log(total), before @ -jnp.expm1(-rate)
        return now, (*out, now) if keep else out

    data = level + waves @ beta, jnp.asarray(wet, float), there
    return jax.lax.scan(day, first, data)[1]


def unpacked(q):
    """The numbers of the model from the nine that are searched: the high log-rate, the waves, log s and log ℓ."""
    spread = jnp.exp(q[7])
    return q[0] - PRIOR["at"] * spread, q[1:7], spread, jnp.exp(q[8])


def loss(q, waves, wet, counts, cells, poisson=False):
    """−log posterior."""
    lost = 0.5 * ((q[0] - PRIOR["high"][0]) / PRIOR["high"][1]) ** 2
    lost += 0.5 * ((q[1:7] / PRIOR["wave"]) ** 2).sum()
    lost += 0.5 * (jnp.exp(q[7]) / PRIOR["spread"]) ** 2 - q[7]
    lost += 0.5 * ((q[8] - jnp.log(PRIOR["memory"][0])) / PRIOR["memory"][1]) ** 2
    args = unpacked(q), waves, wet, counts
    chances = day_by_day(*args[0], *args[1:], cells=cells, poisson=poisson)[0]
    return lost - jnp.where(counts, chances, 0.0).sum()


downhill = partial(jax.jit, static_argnames=("cells", "poisson"))(
    jax.value_and_grad(loss)
)


def peak(waves, wet, counts, cells, start=None, poisson=False):
    """The numbers at the peak of the posterior."""
    c = CONFIG["search"]
    found = minimize(
        lambda q: [
            np.asarray(v) for v in downhill(q, waves, wet, counts, cells, poisson)
        ],
        c["start"] if start is None else start,
        jac=True,
        method="L-BFGS-B",
        bounds=c["bounds"],
        options=dict(maxiter=c["steps"]),
    )
    if not found.success:
        raise ValueError(found.message)
    return found.x


def posterior(early, poisson=False):
    """Weighted draws of the numbers, from the whole record or from the seen years: exact up to the grid."""
    c, cells = CONFIG["draws"], CONFIG["fit_cells"]
    rain, wet, there, late = record()
    waves = jnp.asarray(season(rain.index))
    data = waves, wet, there & ~late if early else there
    top = peak(*data, cells, poisson=poisson)
    lost = partial(loss, cells=cells, poisson=poisson)
    bend = np.asarray(jax.jit(jax.hessian(lambda q: lost(q, *data)))(jnp.asarray(top)))
    value = jax.jit(
        lambda q: jax.lax.map(lambda one: lost(one, *data), q, batch_size=8)
    )
    kept, worth = weighted_draws(
        lambda q: -np.asarray(value(jnp.asarray(q))),
        top,
        np.linalg.inv(bend),
        np.random.default_rng(c["seed"]),
        **{k: v for k, v in c.items() if k != "seed"},
    )
    numbers = jax.vmap(unpacked)(jnp.asarray(kept))
    out = {k: np.asarray(v) for k, v in zip(NUMBERS, numbers, strict=True)}
    return dict(numbers=out, worth=worth, peak=top.tolist())


@jax.jit
def one_path(key, level, beta, spread, memory, waves, wet, there):
    """A draw of the log-rate of every day, given all the wet days: forward over the grid, then back from the last day."""
    args = level, beta, spread, memory, waves, wet, there
    laws = day_by_day(*args, keep=True)[2]
    g, _, move = moves(memory, CONFIG["cells"])
    log_move = jnp.log(move + 1e-300)

    def back(after, seen):
        law, key = seen
        at = jax.random.categorical(key, jnp.log(law + 1e-300) + log_move[:, after])
        return at, at

    keys = jax.random.split(key, len(wet))
    last = jax.random.categorical(keys[-1], jnp.log(laws[-1] + 1e-300))
    rest = jax.lax.scan(back, last, (laws[:-1], keys[:-1]), reverse=True)[1]
    return level + waves @ beta + spread * g[jnp.append(rest, last)]


def made(numbers, waves, rng):
    """A made record for each draw of the numbers: whether each day (row) is wet."""
    many = len(numbers["level"])
    keep = np.exp(-1 / numbers["memory"])
    new = np.sqrt(-np.expm1(-2 / numbers["memory"]))
    base = numbers["level"] + waves @ numbers["waves"].T
    g, out = rng.normal(size=many), np.zeros((len(waves), many), bool)
    for d in range(len(waves)):
        rate = np.exp(base[d] + numbers["spread"] * g)
        out[d] = rng.random(many) < -np.expm1(-rate)
        g = keep * g + new * rng.normal(size=many)
    return out
