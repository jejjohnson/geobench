"""Checks of the events and of the 100-year storm against other ways to the same numbers. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedParetoDistribution
from pyrox_xtreme.extraction import decluster_runs
from pyrox_xtreme.primitives import gpd_return_level
from storms import CONFIG, HERE, line_of, read

from geobench.tutorials.settings import read_settings


FIT = read_settings(HERE / "fit.py")
fit = json.loads((HERE / "fits/fit.json").read_text())
YEARS = CONFIG["years"][1] - CONFIG["years"][0] + 1


def runs(x, u, r):
    """The number of events, one day after the other."""
    many, dry = 0, r
    for v in x:
        if v > u:
            many, dry = many + (dry >= r), 0
        else:
            dry += 1
    return many


def peaks(x, u, d):
    """The number of peaks: take the highest one, remove what is within d days, and go on."""
    pad = np.concatenate([[-np.inf], x, [-np.inf]])
    tops = {}
    i = 1
    while i <= len(x):
        e = i
        while pad[e + 1] == pad[i]:
            e += 1
        if pad[i] > u and pad[i - 1] < pad[i] > pad[e + 1]:
            tops[i] = pad[i]
        i = e + 1
    many = 0
    while tops:
        best = max(tops, key=lambda t: (tops[t], t))
        tops = {t: v for t, v in tops.items() if abs(t - best) >= d}
        many += 1
    return many


for name in ("rain", "nights"):
    days = read(name)
    x, u = days.fillna(0.0).values, line_of(days)
    every = range(1, max(FIT["quiet"]) + 1)
    assert fit[name]["runs"] == [runs(x, u, r) for r in every]
    ours = [peaks(x, u, d) for d in every]
    # two peaks of the same height are taken in either order, which can add or lose a few
    assert np.allclose(fit[name]["peaks"], ours, atol=3)
    print(name, "peaks:", fit[name]["peaks"], "by hand:", ours)
print("the events are the same in two ways")


def model(excess):
    rate = numpyro.sample("rate", dist.Gamma(0.5, 1e-6))  # events a year
    scale = numpyro.sample("scale", dist.HalfNormal(FIT["prior"]["spread"]))
    shape = numpyro.sample("shape", dist.Normal(0.0, FIT["prior"]["shape"]))
    numpyro.sample("many", dist.Poisson(rate * YEARS), obs=len(excess))
    numpyro.sample("excess", GeneralizedParetoDistribution(scale, shape), obs=excess)


rain = read("rain")
u, r = line_of(rain), FIT["storm"]
kept = decluster_runs(rain.fillna(0.0), u, min_separation=r).values
excess = jnp.asarray(kept[np.isfinite(kept)] - u)
start = dict(rate=3.0, scale=excess.mean(), shape=0.1)
kernel = NUTS(model, target_accept_prob=0.95, init_strategy=init_to_value(values=start))
run = MCMC(
    kernel,
    num_warmup=1000,
    num_samples=2000,
    num_chains=4,
    chain_method="vectorized",
    progress_bar=False,
)
run.run(jax.random.PRNGKey(0), excess)
s = run.get_samples()
levels = u + gpd_return_level(CONFIG["period"] * s["rate"], s["scale"], s["shape"])
chains = np.quantile(levels, [0.5, 0.05, 0.95])
grid = np.array(fit["levels"][f"runs {r}"]["level"])
print(f"{len(excess)} storms: NUTS {chains.round(0)}, grid {grid.round(0)}")
assert np.allclose(chains, grid, atol=0.06 * (grid[2] - grid[1]))
print("all good")
