"""GP-LVM: one curve for many profiles, and a hidden number for each. Three ways: linear (PCA), point estimates, Bayesian.

Temperatures are standardised, level by level. `mu`, `v` are the means and variances of the hidden numbers, (N, Q).
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from jax.scipy.linalg import solve_triangular
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
FLOOR = np.log(2 * np.pi)


class Profiles:
    """The profiles to learn from, some to set the error bars, and the test, all of different floats."""

    def __init__(self):
        z = np.load(HERE / "data/profiles.npz")
        rng = np.random.default_rng(CONFIG["seed"])
        floats = rng.permutation(np.unique(z["float"]))
        a, b = np.cumsum([CONFIG["floats"][k] for k in ("test", "spare")])
        parts = dict(test=floats[:a], spare=floats[a:b], fit=floats[b:])
        pick = {
            k: rng.permutation(np.flatnonzero(np.isin(z["float"], f)))[
                : CONFIG["profiles"][k]
            ]
            for k, f in parts.items()
        }
        self.levels, self.all = (
            z["levels"],
            {k: z[k] for k in ("float", "day", "lon", "lat", "height")},
        )
        self.seen, self.pick, self.total = (
            self.levels <= CONFIG["seen"],
            pick,
            len(z["day"]),
        )
        self.celsius = {k: z["celsius"][i].astype(float) for k, i in pick.items()}

    def about(self, name, part="fit"):
        return self.all[name][self.pick[part]].astype(float)


def maximise(loss, start, steps):
    """The parameters with the smallest loss, by L-BFGS."""
    x, back = ravel_pytree(start)
    slope = jax.jit(jax.value_and_grad(lambda x: loss(back(x)) / 1e3))
    found = minimize(
        lambda x: [np.asarray(a, float) for a in slope(x)],
        x,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=steps, maxfun=2 * steps),
    )
    return (
        jax.tree.map(np.asarray, back(found.x)),
        -1e3 * float(found.fun),
        int(found.nit),
    )


def kernel(a, b, length, size):
    return size * jnp.exp(-0.5 * (((a[:, None] - b[None]) / length) ** 2).sum(-1))


def averages(mu, v, Z, length, size):
    """Ψ₁ (N, M) and Ψ₂ (N, M, M): the kernel, and products of two, averaged over 𝒩(mu, v)."""
    wide = v[:, None] + length**2
    one = (
        size
        * jnp.exp(-0.5 * ((mu[:, None] - Z[None]) ** 2 / wide).sum(-1))
        / jnp.sqrt((1 + v / length**2).prod(-1))[:, None]
    )
    middle, apart = 0.5 * (Z[:, None] + Z[None]), Z[:, None] - Z[None]
    near = jnp.exp(-(apart**2 / (4 * length**2)).sum(-1))
    v = v[:, None, None]
    two = (
        size**2
        * near
        * jnp.exp(
            -((mu[:, None, None] - middle[None]) ** 2 / (2 * v + length**2)).sum(-1)
        )
        / jnp.sqrt((1 + 2 * v / length**2).prod(-1))
    )
    return one, two


def far(mu, v):
    """KL of 𝒩(mu, v) from 𝒩(0, 1), one per profile."""
    return 0.5 * (v + mu**2 - 1 - jnp.log(v)).sum(-1)


class Way:
    """Standardised levels, and a start from the principal components."""

    def __init__(self, celsius, numbers):
        self.middle, self.scale, self.numbers = celsius.mean(0), celsius.std(0), numbers
        self.y = (celsius - self.middle) / self.scale
        left = np.linalg.svd(self.y, full_matrices=False)[0]
        self.start = left[:, :numbers] * np.sqrt(len(celsius))
        self.guess = dict(
            length=np.log(CONFIG["length"]) * np.ones(numbers),
            size=0.0,
            noise=2 * np.log(CONFIG["noise"]) * np.ones(self.y.shape[1]),
        )

    def settings(self, p):
        return jnp.exp(p["length"]), jnp.exp(p["size"]), jnp.exp(p["noise"])

    def back(self, mean, var):
        return np.asarray(mean * self.scale + self.middle), np.asarray(
            var * self.scale**2
        )


class Linear(Way):
    """PCA as a model: a straight line (or plane) in the space of profiles, and noise."""

    name = "linear"

    def __init__(self, celsius, numbers, steps=0):
        super().__init__(celsius, numbers)
        w, V = np.linalg.eigh(self.y.T @ self.y / len(self.y))
        w, V = w[::-1], V[:, ::-1]
        rest = w[numbers:].mean()
        self.C = (V[:, :numbers] * (w[:numbers] - rest)) @ V[
            :, :numbers
        ].T + rest * np.eye(len(w))
        self.bound, self.steps = None, 0

    def fill(self, celsius, seen, steps=0):
        y = (celsius - self.middle) / self.scale
        gain = self.C[:, seen] @ np.linalg.inv(self.C[np.ix_(seen, seen)])
        return self.back(
            y[:, seen] @ gain.T,
            np.broadcast_to(np.diag(self.C - gain @ self.C[seen]), y.shape),
        )


class Point(Way):
    """The best hidden numbers, as if they were readings."""

    name = "point"

    def __init__(self, celsius, numbers, steps):
        super().__init__(celsius, numbers)
        many = np.eye(len(self.y))

        def loss(p):
            length, size, noise = self.settings(p)
            K = kernel(p["x"], p["x"], length, size) + CONFIG["jitter"] * size * many

            def level(s, y):
                L = jnp.linalg.cholesky(K + s * many)
                return (
                    jnp.log(jnp.diag(L)).sum()
                    + 0.5 * (solve_triangular(L, y, lower=True) ** 2).sum()
                    + 0.5 * len(y) * FLOOR
                )

            return (
                jax.vmap(level, (0, 1))(noise, self.y).sum()
                + 0.5 * (p["x"] ** 2 + FLOOR).sum()
            )

        self.p, self.bound, self.steps = maximise(
            loss, self.guess | dict(x=self.start), steps
        )
        length, size, noise = self.settings(self.p)
        self.x = self.p["x"]
        K = (
            np.asarray(kernel(self.x, self.x, length, size))
            + CONFIG["jitter"] * float(size) * many
        )
        self.inverse = np.linalg.inv(K[None] + np.asarray(noise)[:, None, None] * many)
        self.weights = np.einsum("dij,jd->id", self.inverse, self.y)

    def at(self, x):
        length, size, noise = self.settings(self.p)
        k = kernel(x, self.x, length, size)
        return k @ self.weights, size - jnp.einsum(
            "ni,dij,nj->nd", k, self.inverse, k
        ) + noise

    def fill(self, celsius, seen, steps):
        y = (celsius - self.middle) / self.scale

        def loss(p):
            m, v = self.at(p["x"])
            return (
                0.5 * ((y - m) ** 2 / v + jnp.log(v))[:, seen].sum()
                + 0.5 * (p["x"] ** 2).sum()
            )

        near = ((y[:, None, seen] - self.y[None][:, :, seen]) ** 2).sum(-1).argmin(1)
        p, *_ = maximise(loss, dict(x=self.x[near]), steps)
        return self.back(*self.at(p["x"]))


class Bayes(Way):
    """A distribution for every hidden number, and the bound of Titsias and Lawrence (2010) with a noise for each level."""

    name = "bayes"

    def __init__(self, celsius, numbers, steps):
        super().__init__(celsius, numbers)
        rng = np.random.default_rng(CONFIG["seed"])
        places = self.start[rng.permutation(len(self.y))[: CONFIG["places"]]]
        start = self.guess | dict(
            mu=self.start,
            v=2 * np.log(CONFIG["spread"]) * np.ones_like(self.start),
            Z=places,
        )
        self.p, self.bound, self.steps = maximise(
            lambda p: -self.evidence(p), start, steps
        )
        length, size, noise = (np.asarray(a) for a in self.settings(self.p))
        self.mu, self.v, self.Z, self.length = (
            self.p["mu"],
            np.exp(self.p["v"]),
            self.p["Z"],
            length,
        )
        one, two = (
            np.asarray(a) for a in averages(self.mu, self.v, self.Z, length, size)
        )
        K = np.asarray(self.prior(self.Z, length, size))
        middle = np.linalg.inv(K[None] + two.sum(0)[None] / noise[:, None, None])
        self.weights = np.einsum(
            "dij,nj,nd,d->id", middle, one, self.y, 1 / noise
        )  # (M, D)
        self.known = np.linalg.inv(K)[None] - middle  # (D, M, M)

    def prior(self, Z, length, size):
        return kernel(Z, Z, length, size) + CONFIG["jitter"] * size * jnp.eye(len(Z))

    def evidence(self, p):
        """log p(Y) is at least this."""
        length, size, noise = self.settings(p)
        n, v = len(self.y), jnp.exp(p["v"])
        one, two = averages(p["mu"], v, p["Z"], length, size)
        L = jnp.linalg.cholesky(self.prior(p["Z"], length, size))
        A = solve_triangular(
            L, solve_triangular(L, two.sum(0), lower=True).T, lower=True
        )
        R = solve_triangular(L, one.T @ self.y, lower=True)

        def level(s, r, yy):
            B = jnp.linalg.cholesky(jnp.eye(len(L)) + A / s)
            c = solve_triangular(B, r, lower=True) / s
            return (
                -0.5 * n * (FLOOR + jnp.log(s))
                - jnp.log(jnp.diag(B)).sum()
                - 0.5 * (n * size - jnp.trace(A) + yy) / s
                + 0.5 * (c**2).sum()
            )

        return (
            jax.vmap(level, (0, 1, 0))(noise, R, (self.y**2).sum(0)).sum()
            - far(p["mu"], v).sum()
        )

    def moments(self, mu, v):
        """Of the curve at uncertain places: mean, what the curve doesn't know, and the mean of its square."""
        length, size, _ = self.settings(self.p)
        one, two = averages(mu, v, self.Z, length, size)
        return (
            one @ self.weights,
            size - jnp.einsum("nij,dij->nd", two, self.known),
            jnp.einsum("id,nij,jd->nd", self.weights, two, self.weights),
        )

    def place(self, celsius, seen, steps):
        """q(x) of new profiles, from the levels that were seen."""
        y, noise = (celsius - self.middle) / self.scale, np.exp(self.p["noise"])

        def loss(p):
            v = jnp.exp(p["v"])
            m, unknown, square = self.moments(p["mu"], v)
            return (0.5 * (y**2 - 2 * y * m + square + unknown) / noise)[
                :, seen
            ].sum() + far(p["mu"], v).sum()

        curve = np.asarray(self.moments(self.mu, self.v)[0])
        near = (
            ((y[:, None, seen] - curve[None][:, :, seen]) ** 2 / noise[seen])
            .sum(-1)
            .argmin(1)
        )
        p, *_ = maximise(loss, dict(mu=self.mu[near], v=np.log(self.v[near])), steps)
        return p["mu"], np.exp(p["v"])

    def fill(self, celsius, seen, steps):
        m, unknown, square = self.moments(*self.place(celsius, seen, steps))
        return self.back(m, unknown + square - m**2 + np.exp(self.p["noise"]))


def weight(way):
    """How much a hidden number can change the curve: its spread over the profiles in units of its length."""
    return way.mu.std(0) / way.length


def score(celsius, mean, var, deep, wider=1.0):
    """Error in °C, nats per reading and the share inside 90 % ranges, over the levels that were hidden."""
    d, v = (celsius - mean)[:, deep], var[:, deep] * wider**2
    return dict(
        error=float(np.sqrt((d**2).mean())),
        nats=float(-0.5 * (FLOOR + np.log(v) + d**2 / v).mean()),
        inside=float((abs(d) < 1.645 * np.sqrt(v)).mean()),
    )


def widening(celsius, mean, var, deep):
    """One factor for all error bars, from profiles that are in no fit and no test."""
    return float(np.sqrt(((celsius - mean)[:, deep] ** 2 / var[:, deep]).mean()))
