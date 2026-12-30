"""Checks of the lines and the levels against other ways to the same numbers. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedParetoDistribution
from pyrox_xtreme.primitives import gpd_return_level
from thresholds import CONFIG, HERE, YEAR, lines, rain


fit = json.loads((HERE / "fits/fit.json").read_text())
days, share = rain(), CONFIG["share"]
found = lines(days)

# pandas finds the same lines
table = days.to_series()
month = table.groupby(table.index.month).transform(lambda v: v.quantile(share))
np.testing.assert_allclose(found["monthly"].values, month)
width = CONFIG["window"]
around = table.rolling(width, center=True, min_periods=int(CONFIG["fewest"] * width))
np.testing.assert_allclose(found["rolling"].values, around.quantile(share), atol=1e-9)

# the smooth line by hand, for the 291st day of the year
order, of_year = np.arange(len(table)), table.index.dayofyear.to_numpy()
that = np.flatnonzero(of_year == 291)
near = np.abs(order[:, None] - that).min(1) <= CONFIG["around"]
here = found["smooth"].values[that[0]]
np.testing.assert_allclose(here, np.nanquantile(table.to_numpy()[near], share))
print("the lines are the same in two ways")


def model(excess, days_seen):
    rate = numpyro.sample("rate", dist.Gamma(0.5, 1e-6))  # days a year
    scale = numpyro.sample("scale", dist.HalfNormal(CONFIG["prior"]["spread"]))
    shape = numpyro.sample("shape", dist.Normal(0.0, CONFIG["prior"]["shape"]))
    numpyro.sample("many", dist.Poisson(rate * days_seen / YEAR), obs=len(excess))
    numpyro.sample("excess", GeneralizedParetoDistribution(scale, shape), obs=excess)


x = table.dropna().to_numpy()
for name, u in {
    "constant": found["constant"].values[0],
    "10": 10.0,
    "60": 60.0,
}.items():
    excess = jnp.asarray(x[x > u] - u)
    start = dict(rate=3.0, scale=excess.mean(), shape=0.1)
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
    run.run(jax.random.PRNGKey(0), excess, len(x))
    s = run.get_samples()
    levels = u + gpd_return_level(CONFIG["period"] * s["rate"], s["scale"], s["shape"])
    chains = np.quantile(levels, [0.5, 0.05, 0.95])
    grid = np.array(fit["levels"][name][str(CONFIG["period"])])
    print(f"above {u:.1f} mm: NUTS {chains.round(0)}, grid {grid.round(0)}")
    assert np.allclose(chains, grid, atol=0.06 * (grid[2] - grid[1]))
print("all good")
