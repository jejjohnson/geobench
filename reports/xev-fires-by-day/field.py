"""A field over space and time on top of a rate: a sum of parts, each a GP with a Matern-3/2 covariance in space times an exponential one in time, held at a few places and filtered day by day. For tutorial 22.6."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln
from pyrox_ssm import PlaceFeatures
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
PARTS = tuple(CONFIG["parts"])


def matern(a, b, length):
    """The Matern-3/2 correlation between places   [row row]."""
    r = jnp.sqrt(jnp.sum((a[:, None] - b[None]) ** 2, -1) + 1e-12) * jnp.sqrt(3.0) / length
    return (1 + r) * jnp.exp(-r)


class Field:
    """The parts of the field at the boxes, as states that forget.

    Attributes:
        where: The middle of each box   [box 2], km.
        spots: The places where the field is held   [spot 2].
    """

    def __init__(self, where, parts=PARTS):
        self.where, self.parts = jnp.asarray(where), tuple(parts)
        step = CONFIG["spots"]
        low, high = where.min(0), where.max(0)
        grid = np.stack(np.meshgrid(*[np.arange(a, b + step, step) for a, b in zip(low, high, strict=True)], indexing="ij"), -1).reshape(-1, 2)
        near = np.sqrt(((grid[:, None] - where[None]) ** 2).sum(-1)).min(1) < step / 2
        self.spots = jnp.asarray(grid[near])
        self.start = np.log(np.r_[np.array([CONFIG["parts"][k] for k in self.parts]).ravel(), CONFIG["own"]])

    def split(self, q):
        """Strengths, lengths, times, the shape of the own pushes, and the shift of the level that keeps the mean of the rate as it is."""
        s, length, tau = jnp.exp(q[:-1]).reshape(-1, 3).T
        return s, length, tau, jnp.exp(q[-1]), -0.5 * jnp.sum(s**2)

    def joined(self, numbers):
        """The point of the search for the strengths `size`, lengths `km`, times `days` and the shape `own`: `split` the other way."""
        table = np.stack([numbers[k] for k in ("size", "km", "days")], 1)
        return jnp.asarray(np.log(np.r_[table.ravel(), numbers["own"]]))

    def build(self, q):
        """The weights of the states at the boxes   [box state], and what a state keeps in a day   [state]."""
        s, length, tau, *_ = self.split(q)
        phi, keep = [], []
        for i in range(len(self.parts)):
            space = partial(matern, length=length[i])
            phi.append(s[i] * PlaceFeatures(space, self.spots, CONFIG["jitter"])(self.where))
            keep.append(jnp.full(len(self.spots), jnp.exp(-1 / tau[i])))
        return jnp.hstack(phi), jnp.concatenate(keep)

    def filter(self, q, counts, log_rate, states=True):
        """Go through the days: guess the state from yesterday, then correct it with the fires of the day.

        Each day gets the normal law that is closest to the exact one: the one with the highest bound on the evidence. The mean of a rate exp(f) is exp(mean + variance / 2), so a filter that puts the best f into the rate would expect too few fires where f is not well known, and make up for it with a wrong level.

        Args:
            counts, log_rate: [box day].
            states: Return the states as well.

        Returns:
            The bound on the log evidence of each day, and the state and its covariance after each day.
        """
        phi, keep = self.build(q)
        *_, own, level = self.split(q)
        one = jnp.eye(len(keep))

        def terms(z, S, y, base):
            """The bound of the log-likelihood of the day, its slope and its curvature along the mean, and what the day adds to the precision."""
            eta = base + phi @ z
            mean = jnp.exp(eta + 0.5 * jnp.sum((phi @ S) * phi, 1))
            like = gammaln(y + own) - gammaln(own) - gammaln(y + 1) + own * jnp.log(own) + y * eta - (y + own) * jnp.log(own + mean)
            adds = mean * (y + own) / (own + mean)
            return like.sum(), phi.T @ ((y - mean) * own / (own + mean)), (phi.T * (adds * own / (own + mean))) @ phi, (phi.T * adds) @ phi

        def day(carry, today):
            m, P = carry
            y, base = today
            m, P = keep * m, keep[:, None] * P * keep + (1 - keep**2) * one
            z, S = m, P
            for _ in range(CONFIG["newton"]):
                _, slope, curve, adds = terms(z, S, y, base)
                z = m + jnp.linalg.solve(one + P @ curve, P @ (slope + curve @ (z - m)))
                S = jnp.linalg.solve(one + P @ adds, P)
                S = (S + S.T) / 2
            like, slope, _, adds = terms(z, S, y, base)
            inner = one + P @ adds
            # at the best mean, P^-1 (z - m) is the slope of the log-likelihood
            gap = (z - m) @ slope + jnp.trace(jnp.linalg.inv(inner)) - len(keep) + jnp.linalg.slogdet(inner)[1]
            evidence = like - 0.5 * gap
            return (z, S), (evidence, z, S) if states else (evidence,)

        first = jnp.zeros(len(keep)), one
        # checkpointed: the gradient keeps the states only, and works out the rest again
        return jax.lax.scan(jax.checkpoint(day), first, (counts.T, log_rate.T + level))[1]

    def fit(self, counts, log_rate):
        """The numbers of the field with the highest evidence, and wide priors on their logarithms."""
        counts, log_rate, start = jnp.asarray(counts), jnp.asarray(log_rate), jnp.asarray(self.start)

        @jax.jit
        @jax.value_and_grad
        def loss(q):
            return -self.filter(q, counts, log_rate, False)[0].sum() + 0.5 * jnp.sum(((q - start) / CONFIG["loose"]) ** 2)

        found = minimize(
            lambda q: [np.asarray(v, float) for v in loss(q)], self.start, jac=True, method="L-BFGS-B",
            options=dict(maxiter=CONFIG["steps"], ftol=CONFIG["enough"]),
        )
        print("search:", found.message, found.nit, found.nfev, float(found.fun))
        return found.x

    def ahead(self, q, states, covariances, log_rate, lead):
        """The mean and the variance of the log rate `lead` days after each day   [box day], for the days that have such a past.

        The first column is day `lead`.
        """
        phi, keep = self.build(q)
        far = keep**lead
        z, P = states[:-lead] * far, covariances[:-lead]
        mean = log_rate[:, lead:] + self.split(q)[-1] + phi @ z.T

        def spread(P):
            P = far[:, None] * P * far + jnp.diag(1 - far**2)
            return jnp.sum((phi @ P) * phi, 1)

        return mean, jax.lax.map(spread, P).T
