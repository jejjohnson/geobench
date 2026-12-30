"""What the pages of chapter 7 share: a GEV whose numbers follow covariates, and its posterior by importance sampling round the top, for one record or for a thousand."""

from functools import cache, partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.primitives import (
    gev_cdf,
    gev_log_prob,
    gev_return_level,
    gev_survival,
)

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
ENDS = (0.5, (1 - CONFIG["inside"]) / 2, (1 + CONFIG["inside"]) / 2)


def shift(v, x):
    """μ = β₀ + xβ, with σ and ξ the same in every year. v = (β₀, β, log σ, ξ), x: (year, covariate)."""
    k = x.shape[-1]
    if len(v) != 3 + k:
        raise ValueError(f"{len(v)} unknowns do not fit {k} covariates")
    loc = v[0] + x @ v[1 : 1 + k]
    return loc, jnp.exp(v[1 + k]) * jnp.ones_like(loc), v[2 + k]


def factor(v, x):
    """μ and σ both times exp(xβ): the covariate makes every value larger by the same share."""
    k = x.shape[-1]
    by = jnp.exp(x @ v[1 : 1 + k])
    return v[0] * by, jnp.exp(v[1 + k]) * by, v[2 + k]


def both(v, x):
    """μ = β₀ + xβ and log σ = γ₀ + xγ, each on its own. v = (β₀, β, γ₀, γ, ξ)."""
    k = x.shape[-1]
    return v[0] + x @ v[1 : 1 + k], jnp.exp(v[1 + k] + x @ v[2 + k : 2 + 2 * k]), v[-1]


def log_prior(v, law, prior):
    """Normal priors on the level, the effects and the shape, and a half-normal one on σ, with the step from σ to log σ."""
    k = len(v) - 3 if law is not both else (len(v) - 3) // 2
    s = v[1 + k]
    p = ((v[0] - prior["centre"]) / prior["reach"]) ** 2
    p += ((v[1 : 1 + k] / prior["effect"]) ** 2).sum()
    p += (jnp.exp(s) / prior["spread"]) ** 2 + (v[-1] / prior["shape"]) ** 2
    if law is both:
        p += ((v[2 + k : -1] / prior["stretch"]) ** 2).sum()
    return -0.5 * p + s


def each(v, y, x, law):
    """log p(yₜ | θ, xₜ) of every year."""
    return gev_log_prob(y, *law(v, x))


@cache
def at_least(low):
    """`each` for maxima of which only those above `low` are known: a smaller one says just that it is smaller."""

    def terms(v, y, x, law):
        loc, scale, shape = law(v, x)
        above = jnp.maximum(y, low)
        below = jnp.log(gev_cdf(low, loc, scale, shape))
        return jnp.where(y > low, gev_log_prob(above, loc, scale, shape), below)

    return terms


def start(y, w, x, law):
    """The Gumbel with the mean and the standard deviation of the record, and no effect: it allows every value."""
    mean = (w * y).sum() / w.sum()
    scale = jnp.sqrt((w * (y - mean) ** 2).sum() / w.sum() * 6) / jnp.pi
    k, first = x.shape[-1], mean - jnp.euler_gamma * scale
    zero = jnp.zeros(k)
    tail = (
        [jnp.log(scale)[None], zero, jnp.zeros(1)]
        if law is both
        else [jnp.log(scale)[None], jnp.zeros(1)]
    )
    return jnp.concatenate([first[None], zero, *tail])


def draw(key, y, x, w, prior, law, many, terms=each):
    """Draws of θ, by importance sampling from a Student law round the top of the posterior.

    Args:
        key: Of the random numbers.
        y: The maxima. (year,)
        x: The covariates. (year, covariate)
        w: 1 for a year that is seen, 0 for one that is hidden.
        prior: The settings of the priors.
        law: How the covariates move the GEV.
        many: How many draws.
        terms: The log-likelihood of each value, `each` or `at_least(low)`.

    Returns:
        The draws (draw, unknown), and how many independent ones they are worth.
    """

    def loss(v):
        fit = terms(v, y, x, law)
        return -(jnp.where(w > 0, w * fit, 0.0).sum() + log_prior(v, law, prior))

    def step(_, v):
        g, bend = jax.grad(loss)(v), jax.hessian(loss)(v)
        size, turn = jnp.linalg.eigh(bend)
        move = -turn @ (
            (turn.T @ g) / jnp.maximum(jnp.abs(size), CONFIG["least_curvature"])
        )
        # no number moves by more than 1 at once: where the loss is nearly flat, Newton's step is far too long
        move = move / jnp.maximum(1.0, jnp.abs(move).max())
        lengths = jnp.append(0.5 ** jnp.arange(CONFIG["halvings"]), 0.0)
        found = jax.vmap(lambda a: loss(v + a * move))(lengths)
        return (
            v
            + lengths[jnp.argmin(jnp.where(jnp.isfinite(found), found, jnp.inf))] * move
        )

    top = jax.lax.fori_loop(0, CONFIG["steps"], step, start(y, w, x, law))
    size, turn = jnp.linalg.eigh(jax.hessian(loss)(top))
    root = (
        turn / jnp.sqrt(jnp.maximum(size, CONFIG["least_curvature"])) * CONFIG["wider"]
    )
    a, b, c = jax.random.split(key, 3)
    df, d = CONFIG["degrees"], len(top)
    z = jax.random.normal(a, (many, d)) / jnp.sqrt(
        jax.random.chisquare(b, df, (many, 1)) / df
    )
    v = top + z @ root.T
    log_w = -jax.lax.map(loss, v, batch_size=256) + 0.5 * (df + d) * jnp.log1p(
        (z**2).sum(1) / df
    )
    share = jax.nn.softmax(jnp.where(jnp.isfinite(log_w), log_w, -jnp.inf))
    # one draw for each equal step of the sum of the shares
    place = jnp.searchsorted(
        jnp.cumsum(share), (jnp.arange(many) + jax.random.uniform(c)) / many
    )
    return v[jnp.minimum(place, many - 1)], 1 / (share**2).sum()


@partial(jax.jit, static_argnames=("law", "many", "terms"))
def posterior(key, y, x, w=None, *, prior, law=shift, many=CONFIG["draws"], terms=each):
    return draw(
        key, y, x, jnp.ones_like(y) if w is None else w, prior, law, many, terms
    )


@partial(jax.jit, static_argnames=("law", "many", "terms"))
def posteriors(keys, y, x, w, *, prior, law=shift, many=CONFIG["draws"], terms=each):
    """`posterior` for many records at once; y, x and w have a first axis for the record."""
    one = lambda a: draw(a[0], a[1], a[2], a[3], prior, law, many, terms)
    return jax.lax.map(one, (keys, y, x, w), batch_size=16)


@partial(jax.jit, static_argnames="law")
def _levels(period, v, x, law):
    return jax.vmap(lambda u: gev_return_level(period, *law(u, x[None]))[0])(v)


@partial(jax.jit, static_argnames="law")
def _chances(value, v, x, law):
    return jax.vmap(lambda u: gev_survival(value, *law(u, x[None]))[0])(v)


def level(period, v, x, law=shift):
    """The level that a year with covariates x passes with a chance of 1 / period, for each draw. x: (covariate,)"""
    return np.asarray(_levels(float(period), v, np.asarray(x, float), law))


def chance(value, v, x, law=shift):
    """The chance that a year with covariates x passes a value, for each draw. x: (covariate,)"""
    return np.asarray(_chances(float(value), v, np.asarray(x, float), law))


def three(values, axis=0):
    """Median, and the two ends of the interval."""
    return np.quantile(np.asarray(values), ENDS, axis=axis).T.tolist()


@partial(jax.jit, static_argnames=("law", "terms"))
def _foreseen(v, y, x, law, terms):
    fit = jax.vmap(lambda u: terms(u, y, x, law))(v)
    return jax.nn.logsumexp(fit, axis=0) - jnp.log(len(v))


def foreseen(v, y, x, law=shift, terms=each):
    """log p(yₜ | the years that were seen) of each year, a mean over the draws."""
    return np.asarray(_foreseen(v, y, x, law, terms))
