"""Checks of the fits against other ways to the same numbers. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes.operators import HomogeneousPoissonProcess
from storms import CONFIG as KEPT
from storms import HERE, landfalls

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
fit = json.loads((HERE / "fits/fit.json").read_text())


def model(n, years):
    prior = KEPT["prior"]
    rate = numpyro.sample("rate", dist.Gamma(prior["shape"], prior["years"]))
    process = HomogeneousPoissonProcess(rate, years)
    numpyro.factor("events", process.log_prob(jnp.asarray(n)))


for kind in ("all", "major"):
    says = fit[kind]
    run = MCMC(
        NUTS(model),
        num_warmup=CONFIG["warmup"],
        num_samples=CONFIG["draws"],
        num_chains=CONFIG["chains"],
        chain_method="vectorized",
        progress_bar=False,
    )
    run.run(jax.random.PRNGKey(CONFIG["seed"]), says["events"], float(says["years"]))
    chains = np.quantile(run.get_samples()["rate"], [0.5, 0.05, 0.95])
    print(kind, "NUTS", chains.round(3), "closed form", np.round(says["rate"], 3))
    assert np.allclose(chains, says["rate"], atol=CONFIG["near"])

# the package's own sampler: how often a record has a wait as long as the longest one, without seasons
rate, years, wait = (
    fit["major"]["events"] / fit["major"]["years"],
    fit["major"]["years"],
    fit["major"]["longest"]["years"],
)
process = HomogeneousPoissonProcess(rate, float(years))


def longest(key):
    times, mask, _ = process.sample(key, CONFIG["most"])
    return jnp.where(mask[1:], jnp.diff(times), 0.0).max()


found = jax.vmap(longest)(
    jax.random.split(jax.random.PRNGKey(CONFIG["seed"] + 1), CONFIG["records"])
)
print("a wait that long, without seasons:", float((found >= wait).mean()))
print("with them:", fit["major"]["longest"]["some"])
table = landfalls()
print("marks and tracks:", table.source.value_counts().to_dict())
