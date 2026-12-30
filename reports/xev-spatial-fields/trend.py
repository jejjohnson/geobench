"""Space and time for tutorial 13.5: the hottest day of the summer at stations in Spain, whose level and trend are maps, and a push of each summer that is a map too."""

import time

import group  # noqa: F401  # first: it sets how many chains run at once
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from fields import CONFIG as FIELDS, HERE, ball
from numpyro.diagnostics import split_gelman_rubin
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_gp import GPPrior, gp_sample
from pyrox_xtreme.primitives import gev_log_prob

from geobench.tutorials.settings import read_settings
from geobench.tutorials.years import warming as warming_of


CONFIG = read_settings(__file__)
FIRST, LAST = CONFIG["years"]


def warming():
    """The warming of the globe in each year, °C above the years `before`: the mean of the last `smooth` years, as in tutorial 7.1."""
    globe = pd.read_csv(HERE.parent / "xev-iberia-drivers/data/globe.csv")
    year = globe.month.str[:4].astype(int)
    return warming_of(year, globe.anomaly, CONFIG["before"], CONFIG["smooth"]).loc[FIRST:LAST].to_numpy()


def stations():
    """Where the stations are, with what the land is like there, and the hottest day of each whole summer, °C: (station, year), nan where there is none."""
    where = pd.read_csv(HERE / "data/heat.csv", index_col="station_id")
    land = pd.read_csv(HERE / "data/iberia_land.csv", index_col="station_id")
    tops = pd.read_csv(HERE / "data/heat_years.csv")
    y = tops.pivot(index="station_id", columns="year", values="top")
    y = y.reindex(index=where.index, columns=range(FIRST, LAST + 1)).to_numpy()
    return where.join(land.drop(columns="altitude")), y


def field(name, X, prior, mean=0.0):
    """A number that is a map plus a bit of each station: `prior` gives the size of the map, and of the bits as a share of it."""
    size = numpyro.sample(f"{name}_size", dist.HalfNormal(prior["size"]))
    own = numpyro.sample(f"{name}_own", dist.HalfNormal(FIELDS["own"] * prior["size"]))
    length = numpyro.sample(f"{name}_length", dist.LogNormal(*FIELDS["length"]))
    kernel = kl.Matern(nu=1.5, lengthscale=length, variance=size**2) + kl.White(own**2)
    if prior["hidden"]:
        return mean + gp_sample(name, GPPrior(kernel, X), whitened=True)
    return gp_sample(name, GPPrior(kernel, X, mean_fn=lambda X: mean))


def model(X, F, z, y, seen, push=True, slopes="map"):
    """The hottest days `y` (station, year) under a level that knows the land, F: (station, feature), and moves with the warming z: (year,), centred.

    `slopes` says who warms how fast: "map" (a field), "one" (all alike) or "still" (nobody). With `push`, each summer is hot or cool in whole regions: a map for each year, drawn anew.
    """
    p = CONFIG["priors"]
    beta = numpyro.sample(
        "beta", dist.Normal(0, p["beta"]).expand([F.shape[1]]).to_event(1)
    )
    centre = numpyro.sample("centre", dist.Normal(*p["centre"]))
    level = field("level", X, p["level"], centre + F @ beta)
    pace = (
        0.0 if slopes == "still" else numpyro.sample("pace", dist.Normal(0, p["pace"]))
    )
    slope = (
        field("slope", X, p["slope"], pace)
        if slopes == "map"
        else jnp.full(len(X), pace)
    )
    numpyro.deterministic("slopes", slope)
    width = numpyro.sample("width", dist.Normal(*p["width"]))
    scale = jnp.exp(
        numpyro.deterministic("scales", field("scale", X, p["scale"], width))
    )
    shape = numpyro.sample("shape", dist.Normal(0, p["shape"]))
    where = level[:, None] + slope[:, None] * z
    if push:
        size = numpyro.sample("push_size", dist.HalfNormal(p["push"]))
        length = numpyro.sample("push_length", dist.LogNormal(*FIELDS["length"]))
        K = kl.Matern(nu=1.5, lengthscale=length, variance=1.0)(X, X)
        root = jnp.linalg.cholesky(K + FIELDS["jitter"] * jnp.eye(len(X)))
        raw = numpyro.sample("push_raw", dist.Normal(0, 1).expand(y.shape).to_event(2))
        where = where + numpyro.deterministic("pushes", size * root @ raw)
    # a year that is not there costs nothing, and leaves no nan in the gradient
    each = gev_log_prob(jnp.where(seen, y, where), where, scale[:, None], shape)
    numpyro.factor("y", jnp.where(seen, each, 0.0).sum())


def run(X, F, z, y, *, seed, **which):
    """The chains, from the law of each station that stands still. Returns the draws by name, and how the chains did."""
    y = np.asarray(y)
    seen = np.isfinite(y)
    first = {k: jnp.asarray(float(v)) for k, v in CONFIG["first"].items()}
    first |= dict(
        beta=jnp.asarray(CONFIG["first_beta"], float),
        level=jnp.asarray(np.nanmean(y, 1)),
        push_raw=jnp.zeros(y.shape),
    )
    # smaller steps than chapter 12's chains take: without the pushes a summer can come close to the ceiling of a law
    nuts = MCMC(
        NUTS(
            model,
            init_strategy=init_to_value(values=first),
            target_accept_prob=CONFIG["accept"],
        ),
        num_warmup=CONFIG["warm"],
        num_samples=CONFIG["draws"],
        num_chains=CONFIG["chains"],
        chain_method="parallel",
        progress_bar=False,
    )
    start = time.perf_counter()
    asked = (X, F, z, np.where(seen, y, 0.0), seen)
    nuts.run(jax.random.PRNGKey(seed), *(jnp.asarray(v) for v in asked), **which)
    each = jax.block_until_ready(nuts.get_samples(group_by_chain=True))
    seconds = time.perf_counter() - start
    told = {k: np.asarray(v) for k, v in each.items() if k != "push_raw"}
    # a number that never moves (the slope of "still") has no R-hat
    moves = {k: v for k, v in told.items() if k != "pushes" and np.ptp(v) > 0}
    rhat = {k: float(np.max(split_gelman_rubin(v))) for k, v in moves.items()}
    if max(rhat.values()) > CONFIG["rhat"]:
        raise ValueError(f"the chains don't agree: R-hat {rhat}")
    how = dict(seconds=seconds, failed=int(nuts.get_extra_fields()["diverging"].sum()), rhat=rhat)
    return {k: v.reshape(-1, *v.shape[2:]) for k, v in told.items()}, how


def features(where):
    """Height in km, and how near the sea is: 1 at the shore, fading away inland."""
    return np.stack([where.altitude / 1000, np.exp(-where.sea / CONFIG["fade"])], 1)


def places(where):
    return ball(where.lat, where.lon)
