"""The group without a chain: the three numbers of a station are integrated out with a Gaussian at the top of its hill (Laplace), which leaves the six numbers of the group."""

import jax
import jax.numpy as jnp
import numpy as np
from network import ALONE, CENTRE, REACH, Group, climb, climb_all
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings
from geobench.tutorials.weighted import weighted_draws


CONFIG = read_settings(__file__)


def unpack(theta, free):
    """The group from its numbers: three centres, and the log spread of what may differ."""
    spread = np.full((len(theta), 3), CONFIG["nothing"])
    spread[:, free] = np.exp(theta[:, 3:])
    return Group(theta[:, :3], spread)


@jax.jit
def _evidence(y, groups, start):
    near = lambda y, v, g: climb(y, g, v, CONFIG["steps_near"])[2]
    one = lambda g: jax.vmap(near, (0, 0, None))(y, start, g).sum()
    return jax.lax.map(one, groups, batch_size=4)


def evidence(theta, y, free, start):
    """How likely all records are for a group, one row of `theta` each, up to a constant. `start` is near the tops of the stations."""
    return np.asarray(
        _evidence(y, Group(*map(jnp.asarray, unpack(theta, free))), start)
    )


def log_group(theta, y, free, start):
    """The log posterior of the numbers of the group, up to a constant."""
    off = (theta[:, :3] - CENTRE) / REACH
    logs = theta[:, 3:]
    wide = np.exp(logs) / REACH[free]
    out = evidence(theta, y, free, start)
    return out - 0.5 * (off**2).sum(1) + (logs - 0.5 * wide**2).sum(1)


def group_of(y, seed, free):
    """Draws of the group, centre and spread (draw, 3), for the numbers `free` that may differ, and what they are worth."""
    y, free = jnp.asarray(y), np.flatnonzero(free)
    v = np.asarray(climb_all(y, ALONE)[0])
    first = np.r_[
        v.mean(0),
        np.log(np.maximum(CONFIG["first"][0] * v.std(0), CONFIG["first"][1]))[free],
    ]
    tops = lambda t: climb_all(
        y, Group(*(jnp.asarray(q[0]) for q in unpack(t[None], free)))
    )[0]
    start = tops(first)
    fine = CONFIG["fine"]

    def slope(t):
        """The loss and its slope by differences, all at once."""
        away = fine * np.eye(len(t))
        found = -log_group(np.vstack([t, t + away, t - away]), y, free, start)
        return found[0], (found[1 : len(t) + 1] - found[len(t) + 1 :]) / (2 * fine)

    best = minimize(
        slope, first, jac=True, method="BFGS", options=dict(gtol=CONFIG["slope"])
    )
    start = tops(best.x)
    rng = np.random.default_rng(seed)
    theta, worth = weighted_draws(
        lambda t: log_group(t, y, free, start),
        best.x,
        best.hess_inv,
        rng,
        proposed=CONFIG["proposed"],
        kept=CONFIG["draws"],
        least=CONFIG["least"],
    )
    return unpack(theta, free), worth
