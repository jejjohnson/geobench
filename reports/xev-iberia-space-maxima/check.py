"""Checks of the fits against other ways to the same numbers. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import xarray as xr
from iberia import CONFIG, FIT, HERE, around, load, rarity, worth
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.extraction import spatial_block_maxima, temporal_block_maxima
from pyrox_xtreme.primitives import gev_log_prob, gev_return_level


fit = json.loads((HERE / "fits/fit.json").read_text())
yearly = temporal_block_maxima(load(), "YS")
PRIOR = CONFIG["prior"]

# θ: 1 for copies, D for independent cells, and in between for a law whose θ is known.
# In a max-stable (logistic) law with dependence a, θ = Dᵃ.
rng, many, years, a = np.random.default_rng(0), 25, 20000, 0.3
print("copies:", round(worth(np.repeat(rng.random((years, 1)), many, 1)), 2))
print("independent:", round(worth(rng.random((years, many))), 1), "of", many)
angle, wait = rng.uniform(0, np.pi, (years, 1)), rng.exponential(size=(years, 1))
stable = (np.sin(a * angle) / np.sin(angle) ** (1 / a)) * (
    np.sin((1 - a) * angle) / wait
) ** ((1 - a) / a)
found = worth((stable / rng.exponential(size=(years, many))) ** a)
print("logistic:", round(found, 2), "and in theory", round(many**a, 2))
assert np.isclose(found, many**a, rtol=0.03)

# pyrox's block round a place is the one that `around` takes
lat, lon = FIT["places"]["madrid"]
half = CONFIG["side"] // 2 * 0.25 + 0.01
part = yearly.sel(
    latitude=slice(lat - half, lat + half), longitude=slice(lon - half, lon + half)
)
tops = spatial_block_maxima(
    part, dict(latitude=CONFIG["side"], longitude=CONFIG["side"])
)
assert np.allclose(tops.values.ravel(), around(yearly, "madrid", CONFIG["side"]).max(1))
assert isinstance(tops, xr.DataArray) and np.isclose(
    rarity(around(yearly, "madrid", 5)).mean(), 1
)


def model(y, vote):
    location = numpyro.sample("location", dist.Normal(PRIOR["centre"], PRIOR["reach"]))
    scale = numpyro.sample("scale", dist.HalfNormal(PRIOR["spread"]))
    shape = numpyro.sample("shape", dist.Normal(0.0, PRIOR["shape"]))
    numpyro.factor("years", vote * gev_log_prob(y, location, scale, shape).sum())


# NUTS against the grid: one cell, and the block with the votes of a few places
own, block = (
    around(yearly, CONFIG["place"], 1),
    around(yearly, CONFIG["place"], CONFIG["side"]),
)
moved = block - block.mean(0) + own.mean()
for name, y, vote in (
    ("one", own, 1.0),
    ("places", moved, worth(block) / block.shape[1]),
    ("all", moved, 1.0),
):
    start = init_to_value(values=dict(location=y.mean(), scale=y.std(), shape=0.0))
    run = MCMC(
        NUTS(model, target_accept_prob=0.95, init_strategy=start),
        num_warmup=500,
        num_samples=2000,
        num_chains=4,
        chain_method="vectorized",
        progress_bar=False,
    )
    run.run(jax.random.PRNGKey(0), jnp.asarray(y.ravel()), vote)
    s = run.get_samples()
    level = np.quantile(
        gev_return_level(100.0, s["location"], s["scale"], s["shape"]),
        [0.5, 0.05, 0.95],
    )
    print(
        name, "NUTS", level.round(2), "grid", np.round(fit["pooled"][name]["level"], 2)
    )
    assert np.allclose(level, fit["pooled"][name]["level"], atol=0.1)
print("all good")
