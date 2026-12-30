"""The record of Seville airport, the GEV model, and two ways to fit it: NUTS, and a grid over the three parameters."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
import xarray as xr
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.extraction import temporal_block_maxima
from pyrox_xtreme.primitives import gev_log_prob
from scipy.special import logsumexp, softmax

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
PRIOR = CONFIG["prior"]


def yearly(months):
    """The largest value of each year, and the day it came, from a series of months (`highest`, `day`)."""
    series = xr.DataArray(
        months.highest.to_numpy(float),
        coords={"time": months.index.to_numpy()},
        dims="time",
    )
    top = temporal_block_maxima(series, "YS", keep_time=True)
    day = months.day.reindex(pd.to_datetime(top["time_of_max"].values)).to_numpy()
    return pd.DataFrame(
        dict(highest=top.values, day=day), index=top["time"].dt.year.values
    )


def load():
    """Three tables. The months: AEMET's, with those it leaves out filled from NOAA (`filled`). The yearly maxima: of the filled months, and of AEMET alone (`alone`). The later years, from NOAA."""
    months = pd.read_csv(
        HERE / "data/aemet.csv", index_col="month", parse_dates=["day"]
    )
    months.index = pd.to_datetime(months.index)
    days = (
        pd.read_csv(HERE / "data/noaa.csv", parse_dates=["day"])
        .set_index("day")
        .highest
    )
    grouped = days.groupby(days.index.to_period("M").to_timestamp())
    noaa = pd.DataFrame(
        dict(highest=grouped.max(), day=grouped.idxmax(), days=grouped.size())
    )
    alone = yearly(months).highest
    use = months.highest.isna() & (
        noaa.days.reindex(months.index) >= CONFIG["days_at_least"]
    )
    months["filled"] = use
    months.loc[use, ["highest", "day"]] = noaa.loc[
        months.index[use], ["highest", "day"]
    ]
    months["noaa"], months["noaa_days"] = (
        noaa.highest.reindex(months.index),
        noaa.days.reindex(months.index),
    )
    top = yearly(months)
    top["alone"] = alone
    later = noaa[
        (noaa.index.year > CONFIG["last"])
        & (noaa.index.month >= CONFIG["months"][0])
        & (noaa.index.month <= CONFIG["months"][1])
    ]
    return (
        months,
        top,
        yearly(later).assign(days=later.groupby(later.index.year).days.sum()),
    )


def model(y, slope_over=None):
    """Three priors and a GEV. With `slope_over` (decades), the location may drift."""
    location = numpyro.sample("location", dist.Normal(PRIOR["centre"], PRIOR["reach"]))
    scale = numpyro.sample("scale", dist.HalfNormal(PRIOR["spread"]))
    shape = numpyro.sample("shape", dist.Normal(0.0, PRIOR["shape"]))
    if slope_over is not None:
        location = (
            location
            + numpyro.sample("slope", dist.Normal(0.0, PRIOR["slope"])) * slope_over
        )
    numpyro.sample(
        "y", GeneralizedExtremeValueDistribution(location, scale, shape), obs=y
    )


def start_from(y, **more):
    """A start that allows every maximum: a normal shape, no end of the tail."""
    return init_to_value(
        values=dict(
            location=float(np.mean(y)), scale=float(np.std(y)), shape=0.0, **more
        )
    )


def nuts(
    y,
    slope_over=None,
    start=None,
    *,
    warmup=CONFIG["warmup"],
    draws=CONFIG["draws"],
    chains=CONFIG["chains"],
    accept=CONFIG["accept"],
    seed=CONFIG["seed"],
):
    """Draws, the chains first, and the number of divergences."""
    start = start or start_from(y, **({} if slope_over is None else {"slope": 0.0}))
    kernel = NUTS(model, target_accept_prob=accept, init_strategy=start)
    run = MCMC(
        kernel,
        num_warmup=warmup,
        num_samples=draws,
        num_chains=chains,
        chain_method="vectorized",
        progress_bar=False,
    )
    run.run(jax.random.PRNGKey(seed), jnp.asarray(y), slope_over)
    return {
        k: np.asarray(v) for k, v in run.get_samples(group_by_chain=True).items()
    }, int(run.get_extra_fields()["diverging"].sum())


class Grid:
    """The posterior on a grid of the three parameters: slow to extend, and with no chain that could get lost."""

    def __init__(self, location, scale, shape):
        axes = [np.linspace(*a[:2], int(a[2])) for a in (location, scale, shape)]
        self.cell = np.prod([a[1] - a[0] for a in axes])
        self.location, self.scale, self.shape = (
            g.ravel() for g in np.meshgrid(*axes, indexing="ij")
        )
        self.prior = (
            -0.5 * ((self.location - PRIOR["centre"]) / PRIOR["reach"]) ** 2
            - 0.5 * (self.scale / PRIOR["spread"]) ** 2
            - 0.5 * (self.shape / PRIOR["shape"]) ** 2
        )
        cells = tuple(jnp.asarray(a) for a in (self.location, self.scale, self.shape))
        self._add = jax.jit(lambda y: gev_log_prob(y, *cells))

    def each(self, y):
        """The log-density of one maximum in every cell."""
        return np.asarray(self._add(float(y)))

    def weights(self, total):
        """What each cell weighs, from the summed log-densities."""
        return softmax(total + self.prior)

    def mass(self, y, below=np.inf):
        """The logarithm of the posterior's integral over the cells whose shape is below a value, up to one constant for all grids."""
        total = sum(self.each(v) for v in y) + self.prior
        return logsumexp(total[self.shape < below]) + np.log(self.cell)


def quantiles(values, weights, at):
    """Quantiles of a weighted sample."""
    order = np.argsort(values)
    return np.interp(
        at, np.cumsum(weights[order]) - 0.5 * weights[order], values[order]
    )
