"""A GEV for the hottest day of every month: a season, plus two hidden states of which one is slow and the other fast.

    yₜ ~ GEV(aₜ + uₜ + wₜ, σₜ, ξ),   u ~ Matérn 3/2, over years,   w ~ Matérn 1/2, over months

aₜ and log σₜ are waves of the calendar. The states run through a Kalman filter in pyrox-ssm, and each month's likelihood is replaced by a Gaussian (expectation propagation).
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pyrox_ssm as pss
from laws import CONFIG as LAWS, SEVILLE
from pyrox.likelihoods import DistLikelihood
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import gev_log_prob, gev_survival
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
PLACES, SPREADS = 7, 5  # coefficients: a mean and three waves, a mean and two waves
UNITS = np.r_[[0.3] * PLACES, [0.1] * SPREADS, 0.05, 0.5, 0.5, 0.3, 0.5]


class Settings(NamedTuple):
    place: jax.Array  # (wave,) °C
    spread: jax.Array  # (wave,) of the logarithm of the scale
    bend: jax.Array  # ξ
    slow: jax.Array  # °C
    length: jax.Array  # years
    fast: jax.Array  # °C
    memory: jax.Array  # years


def record(until=CONFIG["until"]):
    """The hottest day of each month at Seville airport, °C, for the whole months up to a year."""
    days = pd.read_csv(SEVILLE / "data/noaa.csv", index_col="day", parse_dates=True)
    top = days.highest.resample("MS").max()
    whole = days.index[-1] >= top.index[-1] + pd.offsets.MonthEnd(0)
    top = top if whole else top[:-1]
    return top[top.index.year <= until]


def clock(many):
    """Years since the first January, and the calendar's waves, for `many` months from a January on."""
    month = jnp.arange(many)
    turn = 2 * jnp.pi * month / 12
    waves = [jnp.ones(many)]
    waves += [f(k * turn) for k in (1, 2, 3) for f in (jnp.cos, jnp.sin)]
    return month / 12.0, jnp.stack(waves, 1)


def unpack(v):
    sizes = jnp.exp(v[-4:])
    return Settings(v[:PLACES], v[PLACES:-5], v[-5], *sizes)


def season(s, waves):
    """The location without the states, and the scale, of each month."""
    return waves @ s.place, jnp.exp(waves[:, :SPREADS] @ s.spread)


def states(s):
    slow = pss.MaternSDE(s.slow**2, s.length, order=1)
    fast = pss.MaternSDE(s.fast**2, s.memory, order=0)
    return pss.SumSDE((slow, fast))


def gev(state, theta, data):
    return GeneralizedExtremeValueDistribution(
        data["place"] + state, data["scale"], theta["shape"]
    )


def fitted(s, y, times, waves, how=None):
    """The states given all months: a Gaussian for each month's likelihood, and the evidence."""
    how = how or pss.ExpectationPropagationMarkov(
        evidence="ep", max_iter=CONFIG["passes"]
    )
    place, scale = season(s, waves)
    return how.fit(
        pss.MarkovGPPrior(states(s), times),
        DistLikelihood(gev, theta=dict(shape=s.bend)),
        y,
        data=dict(place=place, scale=scale),
    )


def belief(v):
    """log p(settings), in the coordinates of the search."""
    s, c = unpack(v), CONFIG
    normal = lambda x, middle, sd: -0.5 * (((x - middle) / sd) ** 2).sum()
    size = lambda x, reach: normal(x, 0, reach) + jnp.log(x)
    return (
        normal(s.place[0], *c["season"])
        + normal(s.place[1:], 0, c["waves"])
        + normal(s.spread[0], *c["spread"])
        + normal(s.spread[1:], 0, c["spread_waves"])
        + normal(s.bend, 0, LAWS["prior"]["shape"])
        + size(s.slow, c["slow"][0])
        + normal(jnp.log(s.length / c["slow"][1]), 0, c["slow"][2])
        + size(s.fast, c["fast"][0])
        + normal(jnp.log(12 * s.memory / c["fast"][1]), 0, c["fast"][2])
    )


@jax.jit
@jax.value_and_grad
def loss(v, y, times, waves):
    return -(fitted(unpack(v), y, times, waves).log_marginal_approx + belief(v))


def climb(y, begin, slow=True, fast=True):
    """The best settings. A state that is left out gets a size of nearly nothing, which costs it its prior in the logarithm: the evidences of two models are compared, not their heights."""
    times, waves = clock(len(y))
    y = jnp.asarray(y)
    v = np.zeros(len(UNITS))
    v[:PLACES] = np.linalg.lstsq(waves, y)[0]
    v[PLACES] = begin[0]
    v[-4:] = np.log(np.array(begin[1:]) / [1, 1, 1, 12])
    free = np.ones(len(v), bool)
    if not slow:
        v[-4], free[-4:-2] = np.log(1e-4), False
    if not fast:
        v[-2], free[-2:] = np.log(1e-3), False

    def f(z):
        top, slope = loss(jnp.asarray(v + UNITS * z), y, times, waves)
        good = np.isfinite(top) and np.isfinite(slope).all()
        # outside of the support of the GEV: a wall for the search
        return (float(top), np.where(free, slope * UNITS, 0)) if good else (1e6, 0 * z)

    end = minimize(f, 0 * v, jac=True, method="L-BFGS-B", options=dict(ftol=1e-8))
    return v + UNITS * end.x


def covariance(s, gaps, which):
    """k(gap) of the slow state (0) or the fast one (1), from its matrices: h A(gap) P∞ hᵀ."""
    kernel = states(s).kernels[which]
    row, still = kernel.measurement_row(), kernel.sde_params().P_inf
    flat, back = np.unique(np.round(np.abs(np.asarray(gaps)) * 12), return_inverse=True)
    each = jax.vmap(lambda g: (row @ kernel.discretise(g)[0] @ still @ row.T)[0, 0])
    return each(jnp.asarray(flat) / 12)[back.reshape(np.shape(gaps))]


def nodes(asked):
    """Where a Gaussian is summed: [reach in standard deviations, how many points]."""
    reach, many = asked
    return jnp.linspace(-reach, reach, int(many))


class Belief(NamedTuple):
    mean: jax.Array  # (state,)
    spread: jax.Array  # (state, state)


@jax.jit
def forward(s, y, seen, waves):
    """Month by month, each one before it's seen: log p(month | those before), the chance of a hotter one, and the states of the month after the last. The Gaussian that is kept has the mean and the variance of the exact product, taken on an even grid."""
    kernel = states(s)
    row = kernel.measurement_row()[0]
    a, q = kernel.discretise(1 / 12)  # all months count as equally long
    place, scale = season(s, waves)
    grid = nodes(CONFIG["nodes"])
    shares = jax.nn.log_softmax(-0.5 * grid**2)

    def one(now, month):
        y, seen, place, scale = month
        mean, spread = now
        m, v = row @ mean, row @ spread @ row
        at = m + jnp.sqrt(v) * grid
        each = gev_log_prob(y, place + at, scale, s.bend)
        each = shares + jnp.where(jnp.isfinite(each), each, -jnp.inf)
        score = jax.nn.logsumexp(each)
        above = (jnp.exp(shares) * gev_survival(y, place + at, scale, s.bend)).sum()
        w = jnp.exp(each - score)
        m_new = w @ at
        v_new = w @ (at - m_new) ** 2
        gain = spread @ row / v
        after = Belief(
            mean + gain * (m_new - m), spread - jnp.outer(gain, gain) * (v - v_new)
        )
        after = jax.tree.map(
            lambda a, b: jnp.where(seen, a, b), after, Belief(mean, spread)
        )
        ahead = Belief(a @ after.mean, a @ after.spread @ a.T + q)
        return ahead, (score, above, m, v)

    begin = Belief(jnp.zeros(len(row)), kernel.initial_covariance())
    return jax.lax.scan(one, begin, (y, seen, place, scale))
