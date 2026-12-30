"""Checks of the numbers of tutorial 7.5 against other ways to them. Run by hand."""

import json

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from fit_which import CONFIG, PRIOR, fish
from laws import HERE
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution


fit = json.loads((HERE / "fits/which.json").read_text())
y = np.array(fit["rain"]) / fit["unit"]
nao = np.array(fit["columns"][fit["names"].index("nao")])


def model(x):
    base = numpyro.sample("base", dist.Normal(PRIOR["centre"], PRIOR["reach"]))
    effect = numpyro.sample("effect", dist.Normal(0.0, PRIOR["effect"]))
    scale = numpyro.sample("scale", dist.HalfNormal(PRIOR["spread"]))
    shape = numpyro.sample("shape", dist.Normal(0.0, PRIOR["shape"]))
    law = GeneralizedExtremeValueDistribution(base + effect * x, scale, shape)
    numpyro.sample("rain", law, obs=y)


def loo(x):
    """LOO of ArviZ, from the draws of NUTS."""
    begin = init_to_value(values=dict(base=0.8, effect=0.0, scale=0.4, shape=0.05))
    run = MCMC(
        NUTS(model, init_strategy=begin),
        num_warmup=1000,
        num_samples=2000,
        num_chains=4,
        chain_method="vectorized",
        progress_bar=False,
    )
    run.run(jax.random.PRNGKey(1), x)
    return az.loo(az.from_numpyro(run, log_likelihood=True)).elpd


gain = loo(nao) - loo(jnp.zeros_like(nao))
ours = next(s["gain"] for s in fit["single"] if s["name"] == "nao")
print("the NAO by NUTS and ArviZ:", round(gain, 2), "ours:", round(ours, 2))
assert abs(gain - ours) < 0.3

# fishing in a table of noise instead of indices in random order, with half the columns
rng = np.random.default_rng(1)
tables = [rng.standard_normal((len(y), 120)) for _ in range(30)]
none = fish([y], [tables[0]], 0)[0]
found = fish([y] * 30, tables, 3) - none
print(
    "three columns of noise (fitted, picked before, picked inside):",
    np.median(found, 0).round(1),
)
i = CONFIG["picks"].index(3)
print("ours:", np.array(fit["fishing"]["made"][i]["ranges"])[:, 0].round(1))
assert np.median(found[:, 1]) > 0 > np.median(found[:, 2])
