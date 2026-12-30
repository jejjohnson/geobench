"""A year with uneven noise: y = f(day) + e^{g(day)/2} ε, with a GP for f and another for g. All in °C and days.

Given q(g), f is an ordinary GP whose readings have the noises R_n = exp(m_n − v_n/2) (Lázaro-Gredilla and Titsias, 2011).
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from jax.scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
YEAR, FLOOR = 365.25, np.log(2 * np.pi)
NODES, WEIGHTS = (
    np.asarray(a) for a in np.polynomial.hermite_e.hermegauss(CONFIG["nodes"])
)


class Days:
    """The daily temperatures of the climate years, and all of them."""

    def __init__(self):
        z = np.load(HERE / "data/days.npz")
        self.year, self.day, self.celsius = (
            z["year"],
            z["day"],
            z["celsius"].astype(float),
        )
        self.climate = (self.year >= CONFIG["climate"][0]) & (
            self.year <= CONFIG["climate"][1]
        )

    def of(self, years, every=1):
        """Every so many days of these years."""
        k = np.isin(self.year, years) & (np.arange(len(self.year)) % every == 0)
        return self.day[k], self.celsius[k]

    def truth(self, grid):
        """Mean and spread of all climate years, in a window around each day."""
        near = [
            self.celsius[self.climate & (apart(self.day, d) <= CONFIG["truth"])]
            for d in grid
        ]
        return np.array([a.mean() for a in near]), np.array([a.std() for a in near])


def apart(a, b):
    """Days between two days of the year, the short way round."""
    return abs((a - b + YEAR / 2) % YEAR - YEAR / 2)


def kernel(a, b, length):
    """The periodic kernel of size 1. For near days it is an RBF of this length in days."""
    return jnp.exp(
        -2
        * (
            jnp.sin(jnp.pi * (a[:, None] - b[None]) / YEAR)
            * YEAR
            / (2 * jnp.pi * length)
        )
        ** 2
    )


def maximise(score, start):
    x, back = ravel_pytree(start)
    slope = jax.jit(jax.value_and_grad(lambda x: -score(back(x))))
    found = minimize(
        lambda x: [np.asarray(a, float) for a in slope(x)],
        x,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=CONFIG["steps"]),
    )
    return jax.tree.map(np.asarray, back(found.x)), -float(found.fun)


class Way:
    """What each way gives: mean of f, variance of f, mean and variance of the log-variance g, on a grid of days."""

    def __init__(self, day, celsius):
        self.x, self.middle, self.y = day, celsius.mean(), celsius - celsius.mean()

    def score(self, day, celsius):
        """Nats of each new reading, averaged over g."""
        f, vf, g, vg = self.at(day)
        s = vf[:, None] + np.exp(g[:, None] + np.sqrt(vg)[:, None] * NODES)
        p = np.exp(-0.5 * (celsius - f)[:, None] ** 2 / s) / np.sqrt(2 * np.pi * s)
        return np.log(p @ WEIGHTS / np.sqrt(2 * np.pi))

    def spread(self, day):
        """The standard deviation of a new reading."""
        _, vf, g, vg = self.at(day)
        return np.sqrt(vf + np.exp(g + vg / 2))


class Smooth(Way):
    """What the two GP ways share: f."""

    def covariance(self, p, a, b):
        return (
            jnp.exp(2 * p["size_f"]) * kernel(a, b, jnp.exp(p["length_f"]))
            + CONFIG["level"] ** 2
        )

    def evidence(self, p, noise):
        L = jnp.linalg.cholesky(self.covariance(p, self.x, self.x) + jnp.diag(noise))
        return (
            -0.5 * (solve_triangular(L, self.y, lower=True) ** 2).sum()
            - jnp.log(jnp.diag(L)).sum()
            - 0.5 * len(self.y) * FLOOR
        )

    def mean(self, noise, day):
        L = jnp.linalg.cholesky(
            self.covariance(self.p, self.x, self.x) + jnp.diag(noise)
        )
        C = self.covariance(self.p, day, self.x)
        v = (
            jnp.exp(2 * self.p["size_f"])
            + CONFIG["level"] ** 2
            - (solve_triangular(L, C.T, lower=True) ** 2).sum(0)
        )
        return np.asarray(self.middle + C @ cho_solve((L, True), self.y)), np.asarray(v)


class One(Smooth):
    """The same noise on every day."""

    name = "one"

    def __init__(self, day, celsius):
        super().__init__(day, celsius)
        start = {k: np.log(CONFIG["start"][k]) for k in ("size_f", "length_f", "noise")}
        self.p, self.bound = maximise(
            lambda p: self.evidence(p, jnp.exp(p["noise"]) * jnp.ones(len(day))), start
        )

    def at(self, day):
        flat = np.ones(len(day))
        return (
            *self.mean(np.exp(self.p["noise"]) * np.ones(len(self.x)), day),
            self.p["noise"] * flat,
            0 * flat,
        )


class Two(Smooth):
    """A second GP for the log-variance. q(g) has one number `lam` for each reading."""

    name = "two"

    def __init__(self, day, celsius):
        super().__init__(day, celsius)
        start = {k: np.log(v) for k, v in CONFIG["start"].items()} | dict(
            lam=np.full(len(day), np.log(0.5))
        )
        self.p, self.bound = maximise(self.elbo, start)
        self.noise = np.asarray(self.guess(self.p)[0])

    def guess(self, p):
        """Noises R, the variances of g, KL(q(g) ‖ p(g)), the weights of g, and the factor of I + √Λ K √Λ."""
        n, root = len(self.x), jnp.exp(0.5 * p["lam"])
        K = jnp.exp(2 * p["size_g"]) * kernel(
            self.x, self.x, jnp.exp(p["length_g"])
        ) + CONFIG["jitter"] * jnp.eye(n)
        L = jnp.linalg.cholesky(jnp.eye(n) + root[:, None] * K * root)
        v = jnp.diag(K) - (solve_triangular(L, root[:, None] * K, lower=True) ** 2).sum(
            0
        )
        a = root**2 - 0.5
        distance = jnp.log(jnp.diag(L)).sum() + 0.5 * (
            jnp.trace(cho_solve((L, True), jnp.eye(n))) - n + a @ K @ a
        )
        return jnp.exp(p["noise"] + K @ a - v / 2), v, distance, a, L

    def elbo(self, p):
        noise, v, distance, *_ = self.guess(p)
        return self.evidence(p, noise) - v.sum() / 4 - distance

    def at(self, day):
        p = self.p
        _, _, _, a, L = self.guess(p)
        C = jnp.exp(2 * p["size_g"]) * kernel(day, self.x, jnp.exp(p["length_g"]))
        v = jnp.exp(2 * p["size_g"]) - (
            solve_triangular(L, jnp.exp(0.5 * p["lam"])[:, None] * C.T, lower=True) ** 2
        ).sum(0)
        return (
            *self.mean(self.noise, day),
            np.asarray(p["noise"] + C @ a),
            np.asarray(v),
        )


class Window(Way):
    """No model: mean and variance of the readings within some days."""

    name = "window"
    bound = None

    def at(self, day):
        out = []
        for d in day:
            y = self.y[apart(self.x, d) <= CONFIG["window"]]
            s = y.var(ddof=1)
            out.append((self.middle + y.mean(), s / len(y), np.log(s), 0.0))
        return tuple(np.array(out).T)


WAYS = {w.name: w for w in (One, Window, Two)}
