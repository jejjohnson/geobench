"""Winters in Yakutsk, read from a mercury thermometer: y = f(day) + ε, and below the limit there is no reading. In °C and days.

Four ways to treat the frozen days, all with the same GP. Expectation propagation puts a Gaussian site on each day with a non-Gaussian likelihood.
"""

import datetime as dt
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from jax.scipy.stats import norm
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
LIMIT, DAYS = CONFIG["limit"], jnp.arange(CONFIG["days"], dtype=float)
NONE, SEEN, FROZEN, GONE = range(
    4
)  # what the journal says: nothing to use, a number, "frozen", no entry and no reason
WAYS = ("skip", "limit", "censored", "unsaid", "all")


class Winters:
    """The true temperatures `celsius`, and the entries that the observer forgot, (winter, day)."""

    def __init__(self):
        z = np.load(HERE / "data/days.npz")
        first, last = CONFIG["winters"]
        self.year = np.arange(first, last + 1)
        self.celsius = np.full((len(self.year), CONFIG["days"]), np.nan)
        for row, year in zip(self.celsius, self.year, strict=True):
            day = z["date"] - dt.date(int(year), 11, 1).toordinal()
            k = (day >= 0) & (day < CONFIG["days"])
            row[day[k]] = z["celsius"][k]
        self.there = np.isfinite(self.celsius)
        self.cold = self.there & (self.celsius < LIMIT)
        self.forgotten = self.there & (
            np.random.default_rng(CONFIG["seed"]).random(self.celsius.shape)
            < CONFIG["forgotten"]
        )
        self.learn = np.arange(len(self.year)) % CONFIG["learn"] == 0

    def journal(self, way):
        """The entries y and their kind for one way of reading the journal."""
        y, kind = (
            np.where(self.there, self.celsius, 0.0),
            np.where(self.there, SEEN, NONE),
        )
        if way == "limit":
            y = np.maximum(y, LIMIT)
        else:
            kind = np.where(
                self.cold,
                dict(skip=NONE, censored=FROZEN, unsaid=GONE, all=SEEN)[way],
                kind,
            )
        return y, np.where(self.forgotten, GONE if way == "unsaid" else NONE, kind)


def prior(p):
    """Mean of a winter, and its covariance: one number for the whole winter, and a Matérn-3/2 kernel for the weather."""
    s = (DAYS - DAYS.mean()) / DAYS.mean()
    r = jnp.sqrt(3) * abs(DAYS[:, None] - DAYS) / p["length"]
    return p["level"] + p["bend"] * s**2, p["winter"] ** 2 + p["size"] ** 2 * (
        1 + r
    ) * jnp.exp(-r)


def tilted(kind, m, v, p):
    """log Z, mean and variance of N(f | m, v) times the likelihood of a day without a number.

    Frozen: Φ((c − f)/σ). No entry and no reason: π + (1 − π) Φ((c − f)/σ).
    """
    s = jnp.sqrt(v + p["noise"] ** 2)
    z = (LIMIT - m) / s
    log_cdf = norm.logcdf(z)
    log_z = jnp.where(
        kind == GONE,
        jnp.logaddexp(jnp.log(p["lost"]), jnp.log1p(-p["lost"]) + log_cdf),
        log_cdf,
    )
    share = jnp.where(
        kind == GONE, jnp.exp(jnp.log1p(-p["lost"]) + log_cdf - log_z), 1.0
    )  # that it was frozen
    ratio = jnp.exp(norm.logpdf(z) - log_cdf)
    slope, bend = (
        -share * ratio / s,
        -share * ratio * (z + ratio) / s**2 + share * (1 - share) * (ratio / s) ** 2,
    )
    return log_z, m + v * slope, jnp.maximum(v + v**2 * bend, 1e-6)


def posterior(K, tau, nu):
    """Mean and covariance of N(0, K) times exp(ν f − τ f²/2), and the log of its integral."""
    B = (
        jnp.eye(len(tau)) + K * tau
    )  # not symmetric, since the sites of a gap without a reason can have τ < 0
    S = jnp.linalg.solve(B, K)
    S = (S + S.T) / 2
    return S @ nu, S, 0.5 * nu @ S @ nu - 0.5 * jnp.linalg.slogdet(B)[1]


def cavity(mean, S, tau, nu):
    v = 1 / (1 / jnp.diag(S) - tau)
    return v * (mean / jnp.diag(S) - nu), v


def sites(y, kind, p):
    """The Gaussian sites of one winter."""
    m0, K = prior(p)
    open_ = kind >= FROZEN
    tau = jnp.where(kind == SEEN, 1 / p["noise"] ** 2, 0.0)
    nu = tau * (y - m0)

    def sweep(_, old):
        tau, nu = old
        mean, S, _ = posterior(K, tau, nu)
        m, v = cavity(mean, S, tau, nu)
        _, a, b = tilted(kind, m0 + m, v, p)
        new_tau = 1 / b - 1 / v
        new_nu = (a - m0) * (new_tau + 1 / v) - m / v
        w = CONFIG["damp"]
        return jnp.where(open_, (1 - w) * tau + w * new_tau, tau), jnp.where(
            open_, (1 - w) * nu + w * new_nu, nu
        )

    return jax.lax.fori_loop(0, CONFIG["sweeps"], sweep, (tau, nu))


def evidence(y, kind, p):
    """EP's log p(what the journal says) for one winter. At the fixed point its slope needs no slope of the sites."""
    m0, K = prior(p)
    tau, nu = jax.lax.stop_gradient(sites(y, kind, p))
    seen, open_ = kind == SEEN, kind >= FROZEN
    tau, nu = (
        jnp.where(seen, 1 / p["noise"] ** 2, tau),
        jnp.where(seen, (y - m0) / p["noise"] ** 2, nu),
    )
    mean, S, total = posterior(K, tau, nu)
    m, v = cavity(mean, S, jnp.where(open_, tau, 0.0), jnp.where(open_, nu, 0.0))
    log_z = tilted(kind, m0 + m, v, p)[0]
    site = -0.5 * jnp.log1p(tau * v) + 0.5 * (
        (nu + m / v) ** 2 / (tau + 1 / v) - m**2 / v
    )
    number = (
        -0.5 * jnp.log(2 * jnp.pi * p["noise"] ** 2)
        - 0.5 * (y - m0) ** 2 / p["noise"] ** 2
    )
    number += jnp.where((kind == GONE).any(), jnp.log1p(-p["lost"]), 0.0)
    return (
        total
        + jnp.where(open_, log_z - site, 0.0).sum()
        + jnp.where(seen, number, 0.0).sum()
    )


FREE = ("level", "bend")  # the others are positive, and `lost` is a share


def values(q):
    return {
        k: v if k in FREE else jax.nn.sigmoid(v) if k == "lost" else jnp.exp(v)
        for k, v in q.items()
    }


def learn(y, kind):
    """The settings that make the journals of all these winters most likely."""
    start = {
        k: float(v) if k in FREE else np.log(v / (1 - v)) if k == "lost" else np.log(v)
        for k, v in CONFIG["start"].items()
    }
    x, back = ravel_pytree(start)
    slope = jax.jit(
        jax.value_and_grad(
            lambda x: -jax.vmap(evidence, (0, 0, None))(y, kind, values(back(x))).sum()
        )
    )
    found = minimize(
        lambda x: [np.asarray(a, float) for a in slope(x)],
        x,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=CONFIG["steps"]),
    )
    return (
        {k: float(v) for k, v in values(back(found.x)).items()},
        -float(found.fun),
        found.message,
    )


@jax.jit
def days_of(y, kind, p):
    """For a winter: mean and variance of f, and of each new reading *without* what the journal says about its own day."""
    m0, K = prior(p)
    tau, nu = sites(y, kind, p)
    mean, S, _ = posterior(K, tau, nu)
    open_ = kind >= FROZEN
    m, v = cavity(mean, S, jnp.where(open_, tau, 0.0), jnp.where(open_, nu, 0.0))
    return m0 + mean, jnp.diag(S), m0 + m, v + p["noise"] ** 2


def hidden(kind, m, v, p):
    """The law of a temperature without a number, on a grid: N(m, v), cut at the limit when we know the reason."""
    grid = np.arange(
        CONFIG["grid"]["low"], CONFIG["grid"]["high"], CONFIG["grid"]["step"]
    )
    log_p = -0.5 * (grid - np.asarray(m)[..., None]) ** 2 / np.asarray(v)[..., None]
    kind = np.asarray(kind)[..., None]
    lost = p["lost"]
    weight = np.where(
        kind == FROZEN,
        grid < LIMIT,
        np.where(kind == GONE, lost + (1 - lost) * (grid < LIMIT), 1.0),
    )
    q = np.exp(log_p - log_p.max(-1, keepdims=True)) * weight
    return grid, q / q.sum(-1, keepdims=True)
