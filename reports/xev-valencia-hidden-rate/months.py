"""The days with rain in each month of València, under a log-rate with one or two hidden curves that a Kalman filter follows.

A curve is a Gaussian process with the kernel s² exp(−|t − t'| / ℓ), t in years. A fast one is kept from month to month, a slow one from year to year. In the state each has one number, so the filter carries a mean and a covariance of size one or two.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from hidden import RAIN, moves
from pyrox.likelihoods import DistLikelihood
from pyrox_ssm import (
    ExpectationPropagationMarkov,
    MarkovGPPrior,
    MaternSDE,
    SumSDE,
)
from rain import daily_rain

from geobench.tutorials.kernels import yearly_waves
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PRIOR = CONFIG["prior"]
CURVES = {"season": (), "noise": ("fast",), "fast": ("fast",), "both": ("fast", "slow")}


def monthly():
    """The first day of each month, its days with rain, its waves of the season, the logarithm of its measured days over the days of a mean month, and whether it is hidden from the fits that are scored."""
    rain = daily_rain()
    months = rain.index.to_period("M")
    count = (rain >= CONFIG["wet"]).groupby(months).sum()
    part = rain.notna().groupby(months).sum().to_numpy() / CONFIG["days"]
    year = (count.index.month.to_numpy() - 0.5) / 12
    waves = yearly_waves(year, CONFIG["waves"])[:, 1:]
    late = np.asarray(count.index.year >= RAIN["hidden_from"])
    first = count.index.to_timestamp()
    return first, count.to_numpy(float), waves, np.log(part), late


def numbers_of(model, q):
    """The level, the waves, and s and ℓ of each curve, from the numbers that are searched."""
    many = 2 * CONFIG["waves"]
    spreads, memories = [], []
    for i, name in enumerate(CURVES[model]):
        spreads.append(jnp.exp(q[1 + many + i]))
        at = 1 + many + len(CURVES[model]) + i
        known = model == "noise" and name == "fast"
        memories.append(CONFIG["no_memory"] if known else jnp.exp(q[at]))
    return q[0], q[1 : 1 + many], jnp.array(spreads), jnp.array(memories)


def start(model):
    """Where the search starts: the middle of each prior."""
    curves = CURVES[model]
    q = [PRIOR["level"][0], *[0.0] * (2 * CONFIG["waves"])]
    q += [np.log(PRIOR[name]["spread"] / 2) for name in curves]
    if model != "noise":
        q += [np.log(PRIOR[name]["memory"][0]) for name in curves]
    return np.array(q)


def log_prior(model, q):
    many = 2 * CONFIG["waves"]
    out = -0.5 * ((q[0] - PRIOR["level"][0]) / PRIOR["level"][1]) ** 2
    out -= 0.5 * ((q[1 : 1 + many] / PRIOR["wave"]) ** 2).sum()
    for i, name in enumerate(CURVES[model]):
        log_s = q[1 + many + i]
        out += log_s - 0.5 * (jnp.exp(log_s) / PRIOR[name]["spread"]) ** 2
        if model != "noise":
            middle, width = PRIOR[name]["memory"]
            log_l = q[1 + many + len(CURVES[model]) + i]
            out -= 0.5 * ((log_l - jnp.log(middle)) / width) ** 2
    return out


def base(numbers, waves, part):
    """The log-rate without the curves, for a level that is the logarithm of the mean rate."""
    level, beta, spreads, _ = numbers
    return level + waves @ beta + part - 0.5 * (spreads**2).sum()


COUNTS = DistLikelihood(lambda f, _, data: dist.Poisson(jnp.exp(f + data["base"])))


def conditioned(numbers, count, waves, part, there, strategy=None):
    """The curves given the counts, with a Gaussian in place of what each month says (pyrox-ssm)."""
    _, _, spreads, memories = numbers
    kernels = [
        MaternSDE(s**2, m, order=0) for s, m in zip(spreads, memories, strict=True)
    ]
    kernel = kernels[0] if len(kernels) == 1 else SumSDE(tuple(kernels))
    times = jnp.arange(len(count)) / 12
    return MarkovGPPrior(kernel, times).condition_nongauss(
        COUNTS,
        jnp.asarray(count),
        strategy=strategy or ExpectationPropagationMarkov(evidence="ep"),
        mask=there,
        data=dict(base=base(numbers, waves, part)),
    )


def log_evidence(model, q, count, waves, part, there):
    """The log-probability of the counts, with the curves summed out."""
    numbers = numbers_of(model, q)
    if not CURVES[model]:
        law = dist.Poisson(jnp.exp(base(numbers, waves, part)))
        return jnp.where(there, law.log_prob(count), 0.0).sum()
    return conditioned(numbers, count, waves, part, there).log_marginal_approx


@jax.jit
def one_pass(numbers, count, waves, part, there):
    """A Kalman filter that takes each count once: predict, look at the count, and keep the mean and the covariance.

    For each month it gives the mean and the variance of the curves' sum before and after the count, and the probabilities of 0, 1, 2, … days with rain before it, on Gauss–Hermite nodes.
    """
    _, _, spreads, memories = numbers
    keep = jnp.exp(-1 / 12 / memories)
    still = jnp.diag(spreads**2)
    z, weight = np.polynomial.hermite_e.hermegauss(CONFIG["nodes"])
    weight = weight / weight.sum()
    some = jnp.arange(CONFIG["most"] + 1)
    row = jnp.ones(len(spreads))

    def month(state, seen):
        mean, cov = state
        at, y, known = seen
        mean, cov = keep * mean, keep * cov * keep[:, None] + still * (1 - keep**2)
        m, v = row @ mean, row @ cov @ row
        f = m + jnp.sqrt(v) * z
        chance = jnp.exp(dist.Poisson(jnp.exp(at + f)).log_prob(some[:, None])) @ weight
        given = weight * jnp.exp(dist.Poisson(jnp.exp(at + f)).log_prob(y))
        given = given / given.sum()
        m_new = given @ f
        v_new = given @ (f - m_new) ** 2
        gain = cov @ row / v
        after = (
            mean + gain * (m_new - m),
            cov - jnp.outer(gain, gain) * (v - v_new),
        )
        state = jax.tree.map(lambda a, b: jnp.where(known, a, b), after, (mean, cov))
        out = m, v, row @ state[0], row @ state[1] @ row, chance
        return state, out

    data = base(numbers, waves, part), jnp.asarray(count), there
    return jax.lax.scan(month, (jnp.zeros(len(spreads)), still), data)[1]


@partial(jax.jit, static_argnames="cells")
def on_a_grid(numbers, count, waves, part, there, cells=CONFIG["cells"]):
    """The same log-probability without a Gaussian: every combination of the curves' values, on a grid with `cells` to each side."""
    _, _, spreads, memories = numbers
    steps, f, law = [], jnp.zeros(()), jnp.ones(())
    for s, m in zip(spreads, memories, strict=True):
        g, first, move = moves(12 * m, cells)
        steps.append(move)
        f, law = f[..., None] + s * g, law[..., None] * first

    def month(now, seen):
        at, y, known = seen
        for axis, move in enumerate(steps):
            now = jnp.moveaxis(jnp.tensordot(now, move, (axis, 0)), -1, axis)
        chance = jnp.exp(dist.Poisson(jnp.exp(at + f)).log_prob(y))
        now = now * jnp.where(known, chance, 1.0)
        return now / now.sum(), jnp.log(now.sum())

    data = base(numbers, waves, part), jnp.asarray(count), there
    return jax.lax.scan(month, law, data)[1].sum()


def made(numbers, waves, part, rng):
    """A made record for a draw of the numbers: the days with rain of each month."""
    _, _, spreads, memories = (np.asarray(v) for v in numbers)
    f = np.asarray(base(numbers, waves, part)).copy()
    for s, m in zip(spreads, memories, strict=True):
        keep, g = np.exp(-1 / 12 / m), rng.normal()
        for i in range(len(f)):
            f[i] += s * g
            g = keep * g + np.sqrt(1 - keep**2) * rng.normal()
    return rng.poisson(np.exp(f))
