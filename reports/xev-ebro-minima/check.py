"""Checks of the minima and the fits against other ways to the same numbers. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from minima import CONFIG, HERE, MONTHS, ceiling_of, level, nights, river, smallest
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.extraction import temporal_block_maxima
from pyrox_xtreme.primitives import gev_log_prob


fit = json.loads((HERE / "fits/fit.json").read_text())

# a minimum is minus the maximum of the flipped numbers, and pandas finds the same ones
for name, series in {"nights": nights()[0], "river": river()}.items():
    start = CONFIG["starts"][name]
    found = smallest(series, start)
    flipped = -temporal_block_maxima(-series, f"YS-{MONTHS[start - 1]}")
    table = series.to_series()
    by_hand = table.groupby(table.index.year - (table.index.month < start)).min()
    np.testing.assert_array_equal(found.values, flipped.values)
    np.testing.assert_array_equal(found.values, by_hand.to_numpy())
print("the minima are the same in three ways")


def model(y, prior, floor):
    location = numpyro.sample("location", dist.Normal(prior["centre"], prior["reach"]))
    scale = numpyro.sample("scale", dist.HalfNormal(prior["spread"]))
    shape = numpyro.sample("shape", dist.Normal(0.0, prior["shape"]))
    if floor:  # ξ < 0 and μ − σ/ξ ≤ 0
        numpyro.factor(
            "floor",
            jnp.where((shape < 0) & (location * shape >= scale), 0.0, -jnp.inf),
        )
    numpyro.factor("y", gev_log_prob(y, location, scale, shape).sum())


x = np.array(fit["river"]["means"][str(CONFIG["days"])]["values"])
laws = fit["river"]["means"][str(CONFIG["days"])]["laws"]
for name, y, prior, floor, says in (
    ("nights", -np.array(fit["nights"]["values"]), "nights", False, fit["nights"]),
    ("river, plain", -x, "river", False, laws["plain"]),
    ("river, floor", -x, "river", True, laws["floored"]),
    ("river, log", -np.log(x), "log", False, laws["log"]),
):
    shape = -0.5 if floor else -0.1
    start = dict(location=y.mean(), scale=y.std(), shape=shape)
    kernel = NUTS(
        model, target_accept_prob=0.95, init_strategy=init_to_value(values=start)
    )
    run = MCMC(
        kernel,
        num_warmup=1000,
        num_samples=2000,
        num_chains=4,
        chain_method="vectorized",
        progress_bar=False,
    )
    run.run(jax.random.PRNGKey(0), jnp.asarray(y), CONFIG["prior"][prior], floor)
    s = [np.asarray(run.get_samples()[k]) for k in ("location", "scale", "shape")]
    levels = level(CONFIG["period"], s)
    levels = np.exp(levels) if prior == "log" else levels
    chains = np.quantile(levels, [0.5, 0.05, 0.95])
    grid = np.array(says["levels"][str(CONFIG["period"])])
    print(f"{name}: NUTS {chains.round(2)}, grid {grid.round(2)}")
    if name == "river, plain":
        below = float((-ceiling_of(*s) < 0).mean())
        print(f"  floor below zero: NUTS {below:.2f}, grid {says['below']:.2f}")
    assert np.allclose(chains, grid, atol=0.06 * (grid[2] - grid[1]))
print("all good")
