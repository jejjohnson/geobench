"""What a record says about a Hawkes process: the priors of tutorial 16.3, and draws from the posterior.

The draws are proposed around the peak of the posterior and weighted, which for three or four numbers takes less time than a chain. `check_branching.py` compares them with NUTS.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln
from quakes import KERNELS
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
RATES = np.exp(
    np.arange(
        CONFIG["rates"]["first"], CONFIG["rates"]["last"], CONFIG["rates"]["step"]
    )
)


def children(prior, u):
    """The number of children from a number on the whole line, and the log-prior of that number."""
    ((law, numbers),) = CONFIG["children"][prior].items()
    if law == "half_normal":
        n = jnp.exp(u)
        return n, u - 0.5 * (n / numbers) ** 2
    a, b = numbers
    return jax.nn.sigmoid(u), a * jax.nn.log_sigmoid(u) + b * jax.nn.log_sigmoid(-u)


def numbers_of(prior, q):
    """The background, the children and the kernel's numbers."""
    return jnp.exp(q).at[1].set(children(prior, q[1])[0])


def left_over(times):
    """What is left at each event of the exponentials e^(−x s) that the earlier ones started, a column for each rate x: Ozaki's recursion."""
    left = np.zeros((len(times), len(RATES)))
    for k in range(1, len(times)):
        left[k] = np.exp(-(times[k] - times[k - 1]) * RATES) * (1 + left[k - 1])
    return left


def exponential_law(times, mask, end, p):
    """The log-likelihood with Ozaki's recursion, one event after the other. pyrox-xtreme's `exp_hawkes_log_prob` gives the same, but here it runs for thousands of proposals at once, and then a plain loop is faster."""
    mu, n, w = p
    fades = jnp.exp(-jnp.diff(times, prepend=times[0]) / w)

    def event(left, fade):
        left = fade * left
        return left + 1, left

    logs = jnp.log(mu + n / w * jax.lax.scan(event, 0.0, fades)[1])
    come = -jnp.expm1(-jnp.where(mask, end - times, 1.0) / w)
    return jnp.where(mask, logs - n * come, 0.0).sum() - mu * end


def power_law(times, mask, end, left, p):
    """The log-likelihood with the power law as a sum of many exponentials.

    (c + s)^(−1−θ) = ∫ x^θ e^(−(c + s) x) dx / Γ(1 + θ), and with x = eʸ steps of the same length in y are enough. The sums over the past are the same for every c and θ, so they are made once.
    """
    n, c, theta = p[1:]
    share = (1 + theta) * jnp.log(RATES) - c * RATES - gammaln(1 + theta)
    share = jnp.exp(share + theta * jnp.log(c)) * theta * CONFIG["rates"]["step"]
    logs = jnp.log(p[0] + n * (left @ share))
    come = KERNELS["power"].before(jnp.where(mask, end - times, 1.0), p[2:], jnp)
    return jnp.where(mask, logs, 0.0).sum() - p[0] * end - n * (mask * come).sum()


@partial(jax.jit, static_argnums=(0, 1))
def log_posterior(kernel, prior, q, times, mask, end, left):
    """Without its constant."""
    p = numbers_of(prior, q)
    middle, width = np.array([CONFIG["background"], *CONFIG[kernel]]).T
    others = jnp.delete(q, 1, assume_unique_indices=True)
    log_prior = children(prior, q[1])[1]
    log_prior -= 0.5 * (((others - np.log(middle)) / width) ** 2).sum()
    if kernel == "exponential":
        return log_prior + exponential_law(times, mask, end, p)
    return log_prior + power_law(times, mask, end, left, p)


slopes = jax.jit(jax.value_and_grad(log_posterior, argnums=2), static_argnums=(0, 1))
bends = jax.jit(jax.hessian(log_posterior, argnums=2), static_argnums=(0, 1))


@partial(jax.jit, static_argnums=(0, 1))
def heights(kernel, prior, qs, *record):
    one = partial(log_posterior, kernel, prior)
    return jax.lax.map(lambda q: one(q, *record), qs, batch_size=CONFIG["at_once"])


def filled(times, end):
    """The times, filled up to a multiple of `places` with a time after the end; which ones are real; and the end."""
    room = -(-max(len(times), 1) // CONFIG["places"]) * CONFIG["places"]
    rest = room - len(times)
    times = np.pad(times, (0, rest), constant_values=end + 1)
    return times, np.arange(room) < room - rest, end


def posterior(kernel, prior, times, end, rng):
    """Draws of the numbers given the events before the end, a column each; the most likely ones; and how many independent draws the weighted ones are worth."""
    times, mask, end = filled(times[times < end], end)
    record = times, mask, end, left_over(times)
    middle = np.array([CONFIG["background"], [CONFIG["start"], 1.0], *CONFIG[kernel]])[
        :, 0
    ]
    start = np.log(middle)
    if "beta" in CONFIG["children"][prior]:
        start[1] = np.log(CONFIG["start"] / (1 - CONFIG["start"]))
    peak = minimize(
        lambda q: [-np.asarray(v) for v in slopes(kernel, prior, q, *record)],
        start,
        jac=True,
    ).x
    middle, spread = (
        peak,
        np.linalg.inv(-np.asarray(bends(kernel, prior, peak, *record))),
    )
    many, tails = CONFIG["proposals"], CONFIG["tails"]
    for _ in range(CONFIG["rounds"]):
        z = rng.standard_normal((many, len(peak)))
        z /= np.sqrt(rng.chisquare(tails, many) / tails)[:, None]
        qs = middle + CONFIG["widen"] * z @ np.linalg.cholesky(spread).T
        proposed = -0.5 * (tails + len(peak)) * np.log1p((z**2).sum(1) / tails)
        logs = np.asarray(heights(kernel, prior, qs, *record)) - proposed
        # numbers so far out that the likelihood overflows count for nothing
        logs = np.where(np.isfinite(logs), logs, -np.inf)
        weight = np.exp(logs - logs.max())
        weight /= weight.sum()
        # the next round is proposed from what this one found, where no draw counts for too much
        fair = np.minimum(weight, many**-0.5)
        middle = np.average(qs, axis=0, weights=fair)
        spread = np.cov(qs.T, aweights=fair)
    worth = float(1 / (weight**2).sum())
    if worth < CONFIG["least"]:
        raise ValueError(f"only {worth:.0f} effective draws")
    kept = qs[rng.choice(many, CONFIG["kept"], p=weight)]
    to_numbers = partial(numbers_of, prior)
    return np.asarray(jax.vmap(to_numbers)(kept)).T, np.asarray(to_numbers(peak)), worth


@jax.jit
def surprise(q, times, mask, end):
    """The exponential kernel's −log-likelihood, with hardly any prior: only so that the search can't go to infinity."""
    p, middle = jnp.exp(q), jnp.log(np.array(CONFIG["search_from"]))
    weak = 0.5 * (((q - middle) / CONFIG["search_width"]) ** 2).sum()
    return weak - exponential_law(times, mask, end, p)


uphill, bend = jax.jit(jax.value_and_grad(surprise)), jax.jit(jax.hessian(surprise))


def most_likely(times, end):
    """The most likely number of children without a prior, and its 90 % range: 1.64 standard errors to each side."""
    record = filled(times, end)
    found = minimize(
        lambda q: [np.asarray(v) for v in uphill(q, *record)],
        np.log(CONFIG["search_from"]),
        jac=True,
    ).x
    n = float(np.exp(found[1]))
    error = n * np.sqrt(np.linalg.inv(np.asarray(bend(found, *record)))[1, 1])
    return n, n - CONFIG["errors"] * error, n + CONFIG["errors"] * error


def within(kernel, p, days):
    """The children that come within so many days."""
    return p[1] * KERNELS[kernel].before(float(days), p[2:], np)
