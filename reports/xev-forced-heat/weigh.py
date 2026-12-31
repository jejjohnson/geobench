"""A posterior without a chain: draw very many curves from the prior, once, and weigh each one by how well a record fits it.

The same curves serve every record, so hundreds of made-up ones cost seconds. It works because a curve in time has only a few directions that matter.
"""

from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.primitives import gev_log_prob

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
PRIOR = CONFIG["prior"]
HALF_NORMAL = 0.5 * np.log(2 / np.pi)
NORMAL = -0.5 * np.log(2 * np.pi)


class Said(NamedTuple):
    """Draws from a posterior, each as likely as the others."""

    curve: np.ndarray  # which of the curves (draw,)
    scale: np.ndarray  # °C (draw,)
    shape: np.ndarray  # (draw,)
    evidence: float  # log p(y), nats
    worth: float  # how many different curves carry the weight


@partial(jax.jit, static_argnames="many")
def _weigh(key, y, seen, curves, many):
    """Pick curves by their distance to the record, then weigh them by the GEV. `curves`: (curve, year), °C."""
    n = seen.sum()
    a, b, c, d = jax.random.split(key, 4)
    w = seen.astype(curves.dtype)
    kept = jnp.where(seen, y, 0.0).astype(curves.dtype)
    # the squared distance to the record, without the part that a wrong level explains
    far = (curves**2) @ w - 2 * curves @ kept + (kept**2).sum()
    lean = ((curves @ w) - kept.sum()) / n
    lift = CONFIG["lift"]  # a year lies above the location, in units of the scale
    guess = jnp.sqrt((far / n - lean**2).min())
    away = far + n * (2 * lean * lift * guess + (lift * guess) ** 2)
    cold = -0.5 * CONFIG["temper"] * away.astype(jnp.float64) / guess**2
    log_q = jax.nn.log_softmax(cold)
    # one pick for each equal step of the sum
    steps = (jnp.arange(many) + jax.random.uniform(a, (many,))) / many
    pick = jnp.searchsorted(jnp.cumsum(jnp.exp(log_q)), steps)
    pick = jnp.minimum(pick, len(curves) - 1)
    # the scale and the shape come from wide laws round what such a record has
    wide, bend = CONFIG["propose"]["scale"], CONFIG["propose"]["shape"]
    u, v = jax.random.normal(b, (many,)), jax.random.normal(c, (many,))
    middle = jnp.log(CONFIG["propose"]["share"] * guess)
    log_s = middle + wide * u
    shape = bend[0] + bend[1] * v
    s = jnp.exp(log_s)
    each = gev_log_prob(y, curves[pick].astype(jnp.float64), s[:, None], shape[:, None])
    fit = jnp.where(seen, jnp.where(jnp.isfinite(each), each, -jnp.inf), 0.0).sum(1)
    prior = HALF_NORMAL - jnp.log(PRIOR["spread"]) - 0.5 * (s / PRIOR["spread"]) ** 2
    prior += log_s + NORMAL - jnp.log(PRIOR["shape"])
    prior -= 0.5 * (shape / PRIOR["shape"]) ** 2
    drawn = 2 * NORMAL - 0.5 * (u**2 + v**2) - jnp.log(wide) - jnp.log(bend[1])
    log_w = fit + prior - drawn - log_q[pick] - jnp.log(len(curves))
    share = jax.nn.softmax(log_w)
    by_curve = jnp.zeros(len(curves)).at[pick].add(share)
    steps = (jnp.arange(many) + jax.random.uniform(d, (many,))) / many
    last = jnp.minimum(jnp.searchsorted(jnp.cumsum(share), steps), many - 1)
    evidence = jax.nn.logsumexp(log_w) - jnp.log(many)
    return pick[last], s[last], shape[last], evidence, 1 / (by_curve**2).sum()


def posterior(key, y, curves, seen=None, many=CONFIG["draws"]):
    """What a record says about the curve, the scale and the shape of its GEV.

    Args:
        key: Of the random numbers.
        y: The maxima, °C. (year,)
        curves: Locations drawn from the prior, °C. (curve, year)
        seen: Which years count. (year,)
        many: How many draws.
    """
    seen = np.ones(len(y), bool) if seen is None else seen
    y = jnp.asarray(y)
    *draws, evidence, worth = _weigh(key, y, seen, curves[:, : len(y)], many)
    return Said(*map(np.asarray, draws), float(evidence), float(worth))


@jax.jit
def _foreseen(y, where, scale, shape):
    each = gev_log_prob(y, where, scale[:, None], shape[:, None])
    return jax.nn.logsumexp(each, 0) - jnp.log(len(where))


def foreseen(said, curves, y):
    """log p(yₜ | the years that were seen) of each year."""
    where = np.asarray(curves[said.curve][:, : len(y)], float)
    return np.asarray(_foreseen(jnp.asarray(y), where, said.scale, said.shape))


def later(key, y, curves, years, splits, ahead):
    """The log-score of the years that came next, for fits that end early, nats."""
    out = {}
    for split in splits:
        said = posterior(key, y, curves, split >= years)
        ask = (split < years) & (split + ahead >= years)
        out[str(split)] = float(foreseen(said, curves, y)[ask].sum())
    return out
