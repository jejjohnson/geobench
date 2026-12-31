"""Checks of the kept values and the fits against other ways to the same numbers. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from judge import climate_of, largest_of
from maxima import CONFIG, HERE, SEVILLE, largest, load, log_density, spells
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.primitives import gev_log_prob, gev_return_level
from scipy.integrate import quad


fit = json.loads((HERE / "fits/fit.json").read_text())
days = load()

# the yearly maxima are those of tutorial 1.1, which come from AEMET's months
months = pd.read_csv(SEVILLE / "data/aemet.csv", index_col="month")
months = months.groupby(months.index.str[:4]).highest.max()
top = np.array(fit["days"]["values"])[:, 0]
print(
    "years in which AEMET alone has another maximum:",
    months.index[~np.isclose(months, top)].tolist(),
)

# the peaks of the spells, against the search that the simulated records get. That one wants a
# peak to be strictly above its neighbours, so a tiny slope lets the first of two equal days win
others = 0
for row, (_, y) in zip(
    largest(spells(days)).values, days.groupby("time.year"), strict=True
):
    slope = 1e-6 * np.arange(y.size)
    others += not np.allclose(
        largest_of((y.values - slope)[None], 3, CONFIG["apart"])[0][0],
        row[:3],
        atol=0.01,
    )
print("years in which the two searches differ:", others)
assert others <= 2

# how much one day knows about another, once the usual temperature of the date is taken away
when = days.time.dt.dayofyear.values
hot = (when >= 152) & (when <= 243)
usual = np.polynomial.Polynomial.fit(when[hot], days.values[hot], 4)
left = pd.Series(days.values[hot] - usual(when[hot]), days.time.values[hot])
print(
    "correlation from June to August after 1, 5 and 10 days:",
    [round(left.corr(left.shift(k, freq="D")), 2) for k in (1, 5, 10)],
)

# the law: for one value the GEV, and for two a density whose integral over the second is the GEV again
at = [jnp.array([v]) for v in (42.0, 1.6, -0.25)]
assert np.allclose(log_density(jnp.array([44.0]), *at)[0], gev_log_prob(44.0, *at))
second = quad(
    lambda v: float(np.exp(log_density(jnp.array([44.0, v]), *at)[1, 0])), 20, 44
)[0]
assert np.isclose(second, float(np.exp(gev_log_prob(44.0, *at))[0]))
print("the law of the two largest gives the GEV when the second is integrated out")

PRIOR = CONFIG["prior"]


def model(top):
    location = numpyro.sample("location", dist.Normal(PRIOR["centre"], PRIOR["reach"]))
    scale = numpyro.sample("scale", dist.HalfNormal(PRIOR["spread"]))
    shape = numpyro.sample("shape", dist.Normal(0.0, PRIOR["shape"]))
    each = jax.vmap(
        lambda row: log_density(
            row, *(jnp.atleast_1d(v) for v in (location, scale, shape))
        )[-1, 0]
    )
    numpyro.factor("top", each(top).sum())


# NUTS against the grid
for name in ("days", "spells"):
    for r in (1, 3, 10):
        y = np.array(fit[name]["values"])[:, :r]
        start = init_to_value(
            values=dict(location=y[:, 0].mean(), scale=y[:, 0].std(), shape=0.0)
        )
        run = MCMC(
            NUTS(model, target_accept_prob=0.95, init_strategy=start),
            num_warmup=500,
            num_samples=1000,
            num_chains=4,
            chain_method="vectorized",
            progress_bar=False,
        )
        run.run(jax.random.PRNGKey(0), jnp.asarray(y))
        s = run.get_samples()
        level = np.quantile(
            gev_return_level(100.0, s["location"], s["scale"], s["shape"]),
            [0.5, 0.05, 0.95],
        )
        grid = fit[name]["fits"][r - 1]["level"]
        print(name, r, "NUTS", level.round(2), "grid", np.round(grid, 2))
        assert np.allclose(level, grid, atol=0.12)

# the simulated climate against the record
climate = climate_of(days)
print("simulated: the tail of the anomalies has a shape of", round(climate.shape, 2))
print("all good")
