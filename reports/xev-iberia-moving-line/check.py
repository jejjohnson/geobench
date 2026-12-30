"""Checks of the moving line against the library, and of the grid's level against NUTS. Run by hand."""

import json

import jax
import numpy as np
import numpyro
import numpyro.distributions as dist
import xarray as xr
from line import CONFIG, HERE, events, moving_line
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedParetoDistribution
from pyrox_xtreme.extraction.quantile_regression import XarrayQuantileRegressor
from pyrox_xtreme.primitives import gpd_return_level

from geobench.tutorials.settings import read_settings


PRIOR = read_settings(HERE / "fit.py")["prior"]
fit = json.loads((HERE / "fits/fit.json").read_text())
rows = np.load(HERE / "fits/slopes.npz")["summers"]
year = np.arange(fit["years"][0], fit["years"][1] + 1.0)
x, y = np.repeat(year, rows.shape[1]), rows.ravel()


# the library solves a linear program, and this report looks for the slope and takes a percentile
for share in (0.5, 0.95):
    a, b = moving_line(x, y, share)
    model = XarrayQuantileRegressor(quantile=share).fit(
        xr.DataArray(x[:, None] - year[0], dims=("day", "f")),
        xr.DataArray(y, dims="day"),
    )
    print(share, f"slope {10 * b:.3f} and {10 * model.coef_[0]:.3f} °C in ten years")
    assert abs(10 * (b - model.coef_[0])) < 0.005
    assert abs(a + b * year[0] - model.intercept_) < 0.03


def peaks_over(excess):
    scale = numpyro.sample("scale", dist.HalfNormal(PRIOR["spread"]))
    shape = numpyro.sample("shape", dist.Normal(0, PRIOR["shape"]))
    rate = numpyro.sample("rate", dist.Gamma(0.5, 1e-6))
    numpyro.sample("many", dist.Poisson(rate * len(year)), obs=len(excess))
    numpyro.sample("excess", GeneralizedParetoDistribution(scale, shape), obs=excess)


line = np.array(fit["lines"]["year"]["line"])
peaks = events(rows - line[:, None])
start = init_to_value(values=dict(scale=2.0, shape=-0.1, rate=2.0))
mcmc = MCMC(
    NUTS(peaks_over, init_strategy=start),
    num_warmup=1000,
    num_samples=8000,
    progress_bar=False,
)
mcmc.run(jax.random.key(0), peaks)
s = mcmc.get_samples()
level = gpd_return_level(CONFIG["period"] * s["rate"], s["scale"], s["shape"])
nuts, grid = (
    np.quantile(level, (0.5, 0.05, 0.95)),
    fit["lines"]["year"]["over"]["level"],
)
print("over the line: NUTS", nuts.round(2), "grid", np.round(grid, 2))
np.testing.assert_allclose(nuts, grid, atol=0.12)
print("all good")
