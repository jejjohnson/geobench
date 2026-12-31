"""How dry the ground is, as a store of water that rain fills and thirsty air empties: a latent ODE for each box, with an exact step for each day. For tutorials 22.5 and 22.6."""

import jax
import jax.numpy as jnp
import numpy as np
from by_day import CONFIG as SHARED
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)


def fill(rain, thirst, loss):
    """The water in a store at the end of each day: dW/dt = rain - loss thirst W, with rain and thirst even over the day.

    Args:
        rain: [day box] mm a day.
        thirst: [day box] hPa.
        loss: Of the water in the store, for each day and hPa.
    """

    def day(water, today):
        rain, out = today[0], loss * today[1] + CONFIG["least"]
        water = water * jnp.exp(-out) - rain * jnp.expm1(-out) / out
        return water, water

    return jax.lax.scan(day, jnp.zeros(rain.shape[1]), (rain, thirst))[1]


class Dry:
    """The rate of 22.1 with stores of water in it: log rate = the terms of 22.1 - sum of a log(1 + W / W0)."""

    def __init__(self, days, offset, stores):
        self.days, self.stores = days, stores
        # handed to JAX with each call: as constants of the compiled function they would take gigabytes
        self.data = dict(
            season=jnp.asarray(np.stack(days.season(SHARED["waves"]))),  # [wave day]
            columns=jnp.asarray(np.stack(days.season_by_place() + days.today())),  # [column box day]
            rain=jnp.asarray(days.weather["rain"].T),
            thirst=jnp.asarray(days.weather["thirst"].T),
            offset=jnp.asarray(offset),
            counts=jnp.asarray(days.counts),
        )
        self.start = np.r_[
            np.log(CONFIG["loss"][:stores]),
            np.log(CONFIG["water"][:stores]),
            np.full(stores, CONFIG["pull"]),
            np.log(days.counts[:, days.known].sum() / days.known.sum()),
            np.zeros(len(self.data["season"]) + len(self.data["columns"])),
        ]

    def split(self, p):
        """The loss, the water W0 and the pull a of each store, and the slopes of 22.1."""
        n = self.stores
        return jnp.exp(p[:n]), jnp.exp(p[n : 2 * n]), p[2 * n : 3 * n], p[3 * n :]

    def water(self, p, data=None):
        """The water in each store   [store box day]."""
        data = self.data if data is None else data
        each = [fill(data["rain"], data["thirst"], k).T for k in self.split(p)[0]]
        return jnp.stack(each)

    def log_rate(self, p, data=None):
        """[box day]."""
        data = self.data if data is None else data
        _, most, pull, slopes = self.split(p)
        m = len(data["season"])
        out = data["offset"] + slopes[0] + slopes[1 : m + 1] @ data["season"]
        out = out + jnp.tensordot(slopes[m + 1 :], data["columns"], 1)
        return out - jnp.tensordot(pull, jnp.log1p(self.water(p, data) / most[:, None, None]), 1)

    def loss(self, p, known, data):
        """Minus the log posterior density, but for a constant."""
        log_rate, n = self.log_rate(p, data), self.stores
        fit = jnp.sum(jnp.where(known, data["counts"] * log_rate - jnp.exp(log_rate), 0.0))
        wide = jnp.asarray(self.start[: 2 * n])
        return (
            -fit
            + 0.5 * jnp.sum(((p[: 2 * n] - wide) / CONFIG["prior"]) ** 2)
            + 0.5 * jnp.sum((jnp.r_[p[2 * n : 3 * n], p[3 * n + 1 :]] / SHARED["prior"]) ** 2)
        )

    def fit(self, known=None):
        """The best numbers, learnt from the known days."""
        known = jnp.asarray(self.days.known if known is None else known)
        slope = jax.jit(jax.value_and_grad(self.loss))
        found = minimize(
            lambda p: [np.asarray(v, float) for v in slope(p, known, self.data)],
            self.start,
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=CONFIG["steps"], maxcor=CONFIG["memory"], ftol=CONFIG["enough"]),
        )
        if not found.success:
            raise RuntimeError(f"the search has not ended: {found.message}")
        return found.x
