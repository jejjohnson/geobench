"""The rain of València, and two laws for its wettest days: a normal one and a GEV, each fitted with NUTS or on a grid."""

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
from pyrox_xtreme.primitives import (
    gev_icdf,
    gev_log_prob,
    gev_return_level,
    gev_survival,
)
from scipy.stats import norm

from geobench.tutorials.grids import GridPosterior
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
PRIOR = CONFIG["prior"]
NAMES = {"normal": ("location", "scale"), "gev": ("location", "scale", "shape")}


def load():
    """Two tables of the full years: the days (`rain`, mm), and the wettest day of each year (`rain`, `day`). The maxima come from AEMET's months, and one month that AEMET leaves out from NOAA's days."""
    days = pd.read_csv(HERE / "data/noaa.csv", index_col="day", parse_dates=True)
    days = days[
        (days.index.year >= CONFIG["first"]) & (days.index.year <= CONFIG["last"])
    ]
    months = pd.read_csv(
        HERE / "data/station.csv", index_col="month", parse_dates=["day"]
    )
    months.index = pd.to_datetime(months.index)
    months = months[
        (months.index.year >= CONFIG["first"]) & (months.index.year <= CONFIG["last"])
    ]
    grouped = days.rain.groupby(days.index.to_period("M").to_timestamp())
    months["noaa"], months["noaa_day"], months["noaa_total"] = (
        grouped.max(),
        grouped.idxmax(),
        grouped.sum(),
    )
    months["filled"] = months.wettest.isna()
    months.loc[months.filled, "wettest"] = months.noaa[months.filled]
    months.loc[months.filled, "day"] = months.noaa_day[months.filled]
    series = xr.DataArray(
        months.wettest.to_numpy(float),
        coords={"time": months.index.to_numpy()},
        dims="time",
    )
    found = temporal_block_maxima(series, "YS", min_periods=12, keep_time=True)
    top = pd.DataFrame(
        dict(
            rain=found.values,
            day=months.day.reindex(
                pd.to_datetime(found["time_of_max"].values)
            ).to_numpy(),
        ),
        index=found["time"].dt.year.values,
    )
    return days, months, top


def model(y, law, prior):
    """The same priors for the place and the width of both laws; the GEV has a shape besides."""
    location = numpyro.sample("location", dist.Normal(prior["centre"], prior["reach"]))
    scale = numpyro.sample("scale", dist.HalfNormal(prior["spread"]))
    if law == "normal":
        numpyro.sample("y", dist.Normal(location, scale), obs=y)
    else:
        shape = numpyro.sample("shape", dist.Normal(0.0, prior["shape"]))
        numpyro.sample(
            "y", GeneralizedExtremeValueDistribution(location, scale, shape), obs=y
        )


def nuts(y, law, prior=PRIOR):
    """Draws, the chains first, and the number of divergences. The chains start at the data."""
    start = dict(
        location=float(np.mean(y)),
        scale=float(np.std(y)),
        **({} if law == "normal" else {"shape": 0.0}),
    )
    kernel = NUTS(
        model,
        target_accept_prob=CONFIG["accept"],
        init_strategy=init_to_value(values=start),
    )
    run = MCMC(
        kernel,
        num_warmup=CONFIG["warmup"],
        num_samples=CONFIG["draws"],
        num_chains=CONFIG["chains"],
        chain_method="vectorized",
        progress_bar=False,
    )
    run.run(jax.random.PRNGKey(CONFIG["seed"]), jnp.asarray(y), law, prior)
    return {
        k: np.asarray(v) for k, v in run.get_samples(group_by_chain=True).items()
    }, int(run.get_extra_fields()["diverging"].sum())


def survival(law, v, *of):
    """The chance that a year passes v."""
    return (
        norm.sf(v, *of)
        if law == "normal"
        else np.asarray(gev_survival(v, *(jnp.asarray(a) for a in of)))
    )


def level(law, period, *of):
    """The amount that a year passes with a chance of 1 / period."""
    return (
        norm.isf(1 / period, *of)
        if law == "normal"
        else np.asarray(gev_return_level(float(period), *(jnp.asarray(a) for a in of)))
    )


def made(law, uniform, *of):
    """Wettest days from the law, one for each uniform number."""
    return (
        norm.ppf(uniform, *of)
        if law == "normal"
        else np.asarray(gev_icdf(jnp.asarray(uniform), *of))
    )


def log_density(law):
    """log p(y | θ), compiled."""
    return jax.jit(
        (lambda y, location, scale: dist.Normal(location, scale).log_prob(y))
        if law == "normal"
        else (lambda y, location, scale, shape: gev_log_prob(y, location, scale, shape))
    )


def on_grid(law, axes):
    """The posterior of a law on a grid, with the priors of `model`."""

    def log_prior(location, scale, shape=0.0):
        return -0.5 * (
            ((location - PRIOR["centre"]) / PRIOR["reach"]) ** 2
            + (scale / PRIOR["spread"]) ** 2
            + (shape / PRIOR["shape"]) ** 2
        )

    return GridPosterior(axes, log_prior, log_density(law))
