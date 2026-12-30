"""The heat of chapter 13: the hottest day of the summer at stations in and around the Alps."""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from fields import CONFIG as FIELDS, HERE, vote
from moving import Law, posterior, worth
from pyrox_xtreme.primitives import gev_log_prob, gev_log_survival

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PRIOR = FIELDS["kinds"]["heat"]


def alps():
    """Where the stations are, with what the land is like there, and the hottest day of each whole summer, °C: (station, year), nan where there is none."""
    where = pd.read_csv(HERE / "data/alps.csv", index_col="station_id")
    land = pd.read_csv(HERE / "data/alps_land.csv", index_col="station_id")
    tops = pd.read_csv(HERE / "data/alps_years.csv")
    y = tops.pivot(index="station_id", columns="year", values="top")
    return where.join(land.drop(columns="altitude")), y.reindex(where.index).to_numpy()


def votes_of(y, seed):
    """The vote of each station on μ (°C), log σ and ξ, from the posterior that it has by itself."""
    n = y.shape[1]
    centre, reach = np.array(PRIOR["centre"]), np.array(PRIOR["reach"])
    precision = np.diag(1 / reach**2)
    law = Law(
        place=jnp.tile(jnp.array([1.0, 0, 0]), (n, 1)),
        width=jnp.tile(jnp.array([0, 1.0, 0]), (n, 1)),
        bend=jnp.tile(jnp.array([0, 0, 1.0]), (n, 1)),
        centre=jnp.asarray(centre),
        precision=jnp.asarray(precision)[None],
        belief=jnp.zeros(1),
        at=1,
        spread=CONFIG["spread"],
    )

    def one(asked):
        y, key = asked
        seen = jnp.isfinite(y)
        draws, w = posterior(jnp.where(seen, y, 0.0), law, CONFIG["draws"], key, seen)
        mean = w @ draws
        off = draws - mean
        return mean, (w * off.T) @ off, worth(w)

    keys = jax.random.split(jax.random.PRNGKey(seed), len(y))
    mean, cov, good = map(np.asarray, jax.lax.map(one, (jnp.asarray(y), keys)))
    if good.min() < CONFIG["least"]:
        raise ValueError(f"a station's draws are worth only {good.min():.0f}")
    # `moving` gives the scale a half-normal prior too, wide enough to be just a factor σ
    pull = precision @ centre + np.array([0.0, 1.0, 0.0])
    return vote(mean, cov, precision, pull)


def law(v):
    """Location, scale and shape from the numbers of a place."""
    return v[..., 0], jnp.exp(v[..., 1]), v[..., 2]


def judged(draws, y):
    """The draws of (draw, place, number) asked about years that they haven't seen: nats and the chance of a hotter day for (place, year), nan where there is no year."""

    @jax.jit
    def one(asked):
        v, y = asked
        many = law(v[:, None])
        nats = jax.nn.logsumexp(gev_log_prob(y, *many), 0) - jnp.log(len(v))
        return nats, jnp.exp(gev_log_survival(y, *many)).mean(0)

    out = jax.lax.map(one, (jnp.asarray(draws).swapaxes(0, 1), jnp.asarray(y)))
    return tuple(np.where(np.isfinite(y), np.asarray(o), np.nan) for o in out)
