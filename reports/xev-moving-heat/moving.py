"""What the pages of chapter 8 share: a GEV whose location, log scale and shape are linear in some coefficients, and its posterior.

The posterior is a mixture: for each value of a hyperparameter (how rough may the trend be?) the top and the curvature give a wide Student t, draws from it are weighted by the exact posterior, and the weights also say how likely that hyperparameter is. It needs no chain, so it runs on hundreds of made-up records at once.
"""

from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from laws import ENDS
from pyrox_xtreme.primitives import gev_log_prob

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)


class Law(NamedTuple):
    """μₜ = Xₜθ, log σₜ = Sₜθ, ξₜ = Kₜθ, with θ ~ N(centre, precision⁻¹) for each hyperparameter, and one coefficient that is the log of a scale with a half-normal prior."""

    place: (
        jax.Array
    )  # (year, coefficient), or one for each hyperparameter: (hyper, year, coefficient)
    width: jax.Array  # (year, coefficient)
    bend: jax.Array  # (year, coefficient)
    centre: jax.Array  # (coefficient,)
    precision: jax.Array  # (hyper, coefficient, coefficient)
    belief: jax.Array  # (hyper,): log prior
    at: int  # which coefficient is the log scale
    spread: float  # of the half-normal prior of the scale


def log_posterior(v, y, law, precision, seen=None):
    """log p(y | θ) + log p(θ), with the constant of the Gaussian prior."""
    each = gev_log_prob(y, law.place @ v, jnp.exp(law.width @ v), law.bend @ v)
    if seen is not None:
        each = jnp.where(seen, each, 0.0)
    off, log_s = v - law.centre, v[law.at]
    prior = -0.5 * off @ precision @ off + 0.5 * jnp.linalg.slogdet(precision)[1]
    return each.sum() + prior + log_s - 0.5 * (jnp.exp(log_s) / law.spread) ** 2


def start(y, law, precision, seen):
    """A Gumbel around a ridge regression: it allows every value."""
    w = jnp.ones_like(y) if seen is None else seen.astype(y.dtype)
    y = jnp.where(w > 0, y, 0.0)
    X, n = law.place, w.sum()
    mean = (w * y).sum() / n
    s = jnp.sqrt((w * (y - mean) ** 2).sum() / n) * jnp.sqrt(6.0) / jnp.pi
    lhs = (X * w[:, None]).T @ X / s**2 + precision
    rhs = X.T @ (w * (y - jnp.euler_gamma * s - X @ law.centre)) / s**2
    v = law.centre + jnp.linalg.solve(lhs, rhs)
    v = jnp.where(law.bend.any(0), 0.0, v)
    return v.at[law.at].set(jnp.log(s))


def climb(y, law, precision, seen=None):
    """The top of the posterior by Newton's method with positive curvature and shorter steps, and the curvature there."""
    loss = lambda v: -log_posterior(v, y, law, precision, seen)
    grad, bend = jax.grad(loss), jax.hessian(loss)
    halves = jnp.append(0.5 ** jnp.arange(CONFIG["halvings"]), 0.0)

    def step(_, v):
        size, turn = jnp.linalg.eigh(bend(v))
        go = -turn @ (
            (turn.T @ grad(v)) / jnp.maximum(jnp.abs(size), CONFIG["least_curvature"])
        )
        tried = v + halves[:, None] * go
        found = jax.vmap(loss)(tried)
        return tried[jnp.argmin(jnp.where(jnp.isfinite(found), found, jnp.inf))]

    v = jax.lax.fori_loop(0, CONFIG["steps"], step, start(y, law, precision, seen))
    size, turn = jnp.linalg.eigh(bend(v))
    return v, turn / jnp.sqrt(jnp.maximum(size, CONFIG["least_curvature"]))


@partial(jax.jit, static_argnames="many")
def posterior(y, whole, many, key, seen=None):
    """Draws of the coefficients (hyper · draw, coefficient) and their weights, which sum to one."""
    p, nu = whole.centre.shape[0], CONFIG["tails"]
    a, b = jax.random.split(key)
    z = jax.random.normal(a, (many, p))
    t = z / jnp.sqrt(jax.random.chisquare(b, nu, (many, 1)) / nu)
    q = -0.5 * (nu + p) * jnp.log1p((t**2).sum(-1) / nu)

    def one(place, precision, belief):
        law = whole._replace(place=place)
        v, root = climb(y, law, precision, seen)
        draws = v + t @ root.T
        log_p = jax.vmap(lambda u: log_posterior(u, y, law, precision, seen))(draws)
        log_p = jnp.where(jnp.isfinite(log_p), log_p, -jnp.inf)
        return draws, log_p + belief - q + jnp.linalg.slogdet(root)[1]

    hypers = whole.belief.shape
    places = jnp.broadcast_to(whole.place, (*hypers, *whole.place.shape[-2:]))
    draws, w = jax.vmap(one)(places, whole.precision, whole.belief)
    return draws.reshape(-1, p), jax.nn.softmax(w.ravel())


def quantiles(values, weights, shares):
    """Weighted quantiles along the first axis: (share, ...)."""
    order = jnp.argsort(values, 0)
    v = jnp.take_along_axis(values, order, 0)
    w = weights[order]
    c = jnp.cumsum(w, 0) - 0.5 * w
    flat_v, flat_c = v.reshape(len(v), -1), c.reshape(len(v), -1)
    got = jax.vmap(lambda a, b: jnp.interp(jnp.asarray(shares), a, b), (1, 1), 1)(
        flat_c, flat_v
    )
    return got.reshape(len(shares), *values.shape[1:])


def worth(weights):
    """How many equal draws the weighted ones are worth."""
    return 1.0 / (weights**2).sum()


def told(values, weights):
    """The median and the ends of the interval, along the last axis."""
    return np.asarray(quantiles(values, weights, ENDS)).T.tolist()


def numbers_of(law, draws, year):
    """Location, scale and shape of one year for each draw of `posterior`."""
    hypers, p = law.belief.shape[0], draws.shape[-1]
    places = jnp.broadcast_to(law.place[..., year, :], (hypers, p))
    each = draws.reshape(hypers, -1, p)
    place = jnp.einsum("hdp,hp->hd", each, places).ravel()
    return place, jnp.exp(draws @ law.width[year]), draws @ law.bend[year]


def ahead(years, y, first, law_given, many, key, batch=8):
    """Stand at the end of each year from `first` on and score the next one: log p(yₙ₊₁ | y₁…yₙ) in nats, and what the draws were worth. `law_given(seen)` is the law of someone who has seen those years."""
    n, y = len(years), jnp.asarray(y)
    ends = np.arange(int(np.searchsorted(years, first)) + 1, n)

    def one(asked):
        end, key = asked
        seen = jnp.arange(n) < end
        law = law_given(seen)
        draws, w = posterior(y, law, many, key, seen)
        each = gev_log_prob(y[end], *numbers_of(law, draws, end))
        return jnp.log((w * jnp.exp(each)).sum()), worth(w)

    asked = (jnp.asarray(ends), jax.random.split(key, len(ends)))
    scores, worths = jax.lax.map(one, asked, batch_size=batch)
    return years[ends], np.asarray(scores), np.asarray(worths)
