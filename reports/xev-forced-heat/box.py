"""One box of heat: C dT/dt = F − λT, driven by the measured forcing, and curves of a GEV's location that follow it."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from maps import CONFIG as MAPS, by_month
from node import FIRST, LAST, UNTIL
from rivals import CONFIG as RIVALS, levels
from weigh import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
DELAYS = np.geomspace(*CONFIG["delays"][:2], CONFIG["delays"][2])
FUTURES = CONFIG["futures"]


def forcing():
    """The forcing of each year from 1750 to 2025, W/m²."""
    return pd.read_csv(HERE / "data/forcing.csv", index_col="year").loc[:LAST]


def to_come(table, name):
    """The forcing until the last year of the figures, for one of the made-up futures. The sun and the volcanoes stay at the mean of the last years."""
    past = CONFIG["recent"]
    years = np.arange(LAST + 1, UNTIL + 1)
    human = table.anthro
    lean = (human[LAST] - human[LAST - past]) / past
    goes = FUTURES[name]
    if goes is None:
        later = human[LAST] + lean * (years - LAST)
    else:
        later = human[LAST] * np.linspace(1, goes, len(years) + 1)[1:]
    nature = (table.total - table.anthro).loc[LAST - past + 1 : LAST].mean()
    return np.append(table.total.to_numpy(), later + nature)


def respond(force, delay):
    """R of τ dR/dt = F − R, from 0 in the first year, W/m²: exact for a forcing that is a straight line between two years."""
    kept = jnp.exp(-1 / delay)
    bent = 1 - delay * (1 - kept)

    def step(r, pair):
        a, b = pair
        r = r * kept + a * (1 - kept) + (b - a) * bent
        return r, r

    path = jax.lax.scan(step, 0.0, (force[:-1], force[1:]))[1]
    return jnp.append(0.0, path)


responses = jax.jit(jax.vmap(respond, (None, 0)))


def shapes(force, first, delays=DELAYS):
    """The response in the years from 1950 on, for each delay, scaled so that it rises by one from 1950 to 2025, and zero on average in between: (delay, year). And the rise in W/m²."""
    r = np.asarray(responses(jnp.asarray(force), jnp.asarray(delays)))
    r = r[:, FIRST - first :]
    rise = r[:, LAST - FIRST] - r[:, 0]
    return (r - r[:, : LAST - FIRST + 1].mean(1, keepdims=True)) / rise[:, None], rise


@partial(jax.jit, static_argnames="many")
def driven(key, many, shape, belief):
    """Locations that follow the box: a level, the warming over the record with the prior of the line, and a delay. Returns the curves, the warming and the number of the delay."""
    a, b, c = jax.random.split(key, 3)
    which = jax.random.choice(a, len(shape), (many,), p=belief)
    span = (LAST - FIRST) / 10
    rise = RIVALS["slope"] * span * jax.random.normal(b, (many, 1))
    curves = levels(c, many) + rise * jnp.asarray(shape)[which]
    return curves.astype(jnp.float32), rise[:, 0], which


def globe():
    """How much warmer each year was than the mean of the years that global warming is counted from, °C."""
    monthly = by_month("globe").anomaly
    yearly = monthly.groupby(monthly.index.year).mean().loc[:LAST]
    return yearly - yearly.loc[slice(*MAPS["before"])].mean()


def globe_says(force, first):
    """What the temperature of the globe says about the delay: log-evidence of each delay, and the best 1/λ with its spread.

    The globe is a level plus R/λ plus noise that remembers the year before. The level and 1/λ are integrated with flat priors, the noise on a grid.
    """
    seen = globe()
    z, n = seen.to_numpy(), len(seen)
    r = np.asarray(responses(jnp.asarray(force), jnp.asarray(DELAYS)))
    r = r[:, seen.index[0] - first :][:, :n]
    memories = np.linspace(*CONFIG["memory"])
    sizes = np.linspace(*CONFIG["noise"])
    fit = np.empty((len(DELAYS), len(memories), len(sizes)))
    gain = np.empty((len(DELAYS), len(memories), 2))
    for j, memory in enumerate(memories):
        first_one = np.sqrt(1 - memory**2)
        calm = lambda v: np.concatenate([first_one * v[:1], v[1:] - memory * v[:-1]])
        for i in range(len(DELAYS)):
            x, w = calm(np.c_[np.ones(n), r[i]]), calm(z)
            a = x.T @ x
            best = np.linalg.solve(a, x.T @ w)
            left = ((w - x @ best) ** 2).sum()
            fit[i, j] = -(n - 2) * np.log(sizes) - 0.5 * left / sizes**2
            fit[i, j] += np.log(first_one) - 0.5 * np.linalg.slogdet(a)[1]
            gain[i, j] = best
    p = np.exp(fit - fit.max())
    said = p.sum((1, 2))
    by_memory = p.sum(2)
    share = by_memory / by_memory.sum(1, keepdims=True)
    middle = (share[..., None] * gain).sum(1)  # level and 1/λ for each delay
    return said / said.sum(), middle
