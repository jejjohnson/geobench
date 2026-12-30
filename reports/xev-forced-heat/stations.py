"""Many stations that follow one hidden curve: the records, the box or the network that draws the curve, how much each station moves with it, and what a hot year does to all of them at once."""

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from box import DELAYS, forcing, respond
from node import FIRST, LAST, curves
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.primitives import assemble_nonstationary_gev_fields, gev_log_prob
from rivals import CONFIG as RIVALS
from weigh import HERE, PRIOR

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FROM = HERE.parent / "xev-two-climates/data"
KINDS = ("box", "network", "line")  # what draws the hidden curve
RECORD = LAST - FIRST + 1
FORCE = jnp.asarray(forcing().total)


def records():
    """The hottest day of each year at each station, °C, nan where there is none: (year, station). And the stations."""
    tops = pd.read_csv(FROM / "tops.csv").query("kind == 'heat'")
    about = pd.read_csv(FROM / "stations.csv")
    table = tops.pivot(index="year", columns="station_id", values="top")
    return table.reindex(columns=about.station_id).to_numpy(float), about


def apart(about):
    """Kilometres between each two stations."""
    lat, lon = np.radians(about.lat.to_numpy()), np.radians(about.lon.to_numpy())
    a = np.sin((lat[:, None] - lat) / 2) ** 2
    b = np.sin((lon[:, None] - lon) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a + np.cos(lat[:, None]) * np.cos(lat) * b))


def far_enough(tops, about):
    """Which stations are left if of two close ones only the longer record counts."""
    between, left = apart(about), []
    for i in np.argsort(-np.isfinite(tops).sum(0), kind="stable"):
        if all(between[i, left] >= CONFIG["close"]):
            left.append(i)
    return np.sort(left)


@lru_cache
def main_ways():
    """The few shapes that make up nearly all curves of the networks of 11.1, before any data: (way, year), °C. A standard normal height of each gives a curve with the mean and the covariance of theirs."""
    runs = np.asarray(curves(jax.random.key(0), CONFIG["networks"]))[:, :RECORD]
    runs = runs - runs.mean(1, keepdims=True)
    size, ways = np.linalg.eigh(np.cov(runs.T))
    size, ways = size[::-1], ways[:, ::-1]
    many = int(np.searchsorted(np.cumsum(size) / size.sum(), CONFIG["share"])) + 1
    return jnp.asarray((ways[:, :many] * np.sqrt(size[:many])).T)


def curve(kind, years):
    """The hidden curve, °C: zero on average over the record. What a station with a loading of one does."""
    if kind == "network":
        ways = main_ways()[:, :years]
        heights = numpyro.sample(
            "heights", dist.Normal(0, 1).expand([len(ways)]).to_event(1)
        )
        z = heights @ ways
        return z - z.mean()
    rise = numpyro.sample("rise", dist.Normal(0, RIVALS["slope"] * (years - 1) / 10))
    if kind == "line":
        r = jnp.arange(years, dtype=float)
    else:
        long = numpyro.sample("log_delay", dist.Uniform(0.0, jnp.log(DELAYS[-1])))
        r = respond(FORCE, jnp.exp(long))[-years:]
    return rise * (r - r.mean()) / (r[-1] - r[0])


def model(tops, seen, kind="box", together=True):
    """`seen` says which numbers count. `together`: a hot year is hot for all stations."""
    years, many = tops.shape
    z = numpyro.deterministic("curve", curve(kind, years))
    own = lambda name, middle, spread: numpyro.sample(
        name, dist.Normal(middle, spread).expand([many]).to_event(1)
    )
    level = own("level", CONFIG["level"][0], CONFIG["level"][1])
    apart = numpyro.sample("apart", dist.HalfNormal(CONFIG["apart"]))
    loading = own("loading", 1.0, apart)
    width = numpyro.sample("width", dist.Normal(*CONFIG["width"]))
    wide = numpyro.sample("wide", dist.HalfNormal(CONFIG["wide"]))
    log_scale = own("log_scale", width, wide)
    shape = numpyro.sample("shape", dist.Normal(0, PRIOR["shape"]))
    where, scale, bend = assemble_nonstationary_gev_fields(
        level, loading, log_scale, shape, z
    )
    if together:
        size = numpyro.sample("size", dist.HalfNormal(CONFIG["size"]))
        push = dist.Normal(0, size).expand([years]).to_event(1)
        where = where + numpyro.sample("push", push)[:, None]
    # a number that is not there costs nothing, and leaves no nan in the gradient
    y = jnp.where(seen, tops, where)
    each = gev_log_prob(y, where, scale, bend)
    numpyro.factor("y", jnp.where(seen, each, 0.0).sum())


def fit(
    key, tops, seen, kind="box", together=True, warmup=None, draws=None, chains=None
):
    """NUTS from the law that stands still. Returns the draws, and the largest R-hat of what the page quotes."""
    asked = CONFIG["nuts"]
    chains = chains or asked["chains"]
    kept = np.where(seen, tops, np.nan)
    start = dict(
        level=jnp.asarray(np.nanmean(kept, 0)),
        loading=jnp.ones(tops.shape[1]),
        log_scale=jnp.asarray(np.log(np.nanstd(kept, 0))),
        width=jnp.array(0.6),
        wide=jnp.array(0.2),
        apart=jnp.array(0.3),
        shape=jnp.array(-0.05),
        rise=jnp.array(1.0),
        log_delay=jnp.array(2.5),
        size=jnp.array(0.5),
        push=jnp.zeros(tops.shape[0]) + 1e-3,
    )
    if kind == "network":
        start["heights"] = jnp.zeros(len(main_ways())) + 0.1
    run = MCMC(
        NUTS(
            model,
            init_strategy=init_to_value(values=start),
            target_accept_prob=asked["accept"],
            max_tree_depth=asked["depth"],
        ),
        num_warmup=warmup or asked["warmup"],
        num_samples=draws or asked["draws"],
        num_chains=chains,
        chain_method="vectorized",
        progress_bar=False,
    )
    run.run(
        key,
        jnp.asarray(np.where(seen, tops, 0.0)),
        jnp.asarray(seen),
        kind,
        together,
        extra_fields=("num_steps", "diverging"),
    )
    by_chain = run.get_samples(group_by_chain=True)
    watched = {
        "curve": by_chain["curve"][..., -1],
        **{k: by_chain[k] for k in ("shape", "level", "loading", "log_scale")},
    }
    watched |= {
        k: by_chain[k] for k in ("log_delay", "rise", "size", "apart") if k in by_chain
    }
    worst = (
        max(
            float(np.max(numpyro.diagnostics.split_gelman_rubin(np.asarray(v))))
            for v in watched.values()
        )
        if chains > 1
        else 1.0
    )
    extra = run.get_extra_fields()
    return (
        {k: np.asarray(v) for k, v in run.get_samples().items()},
        dict(
            rhat=worst,
            diverging=int(extra["diverging"].sum()),
            steps=float(extra["num_steps"].mean()),
        ),
    )
