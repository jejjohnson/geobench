"""Checks of the numbers of tutorial 5.1 against other ways to them. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from fit_gpd import CONFIG, PARENTS
from numpyro.infer import MCMC, NUTS, init_to_value
from peaks import CONFIG as SHARED
from peaks import HERE
from pyrox_xtreme.distributions import GeneralizedParetoDistribution
from scipy import stats


fit = json.loads((HERE / "fits/gpd.json").read_text())
excess = np.array(fit["peaks"]) - fit["line"]

# as many storms as tutorial 3.2 found, and the best law against SciPy
storms = json.loads((HERE.parent / "xev-valencia-storms/fits/fit.json").read_text())
assert len(excess) == storms["rain"]["runs"][SHARED["quiet"] - 1]
shape, _, scale = stats.genpareto.fit(excess, floc=0)
assert np.allclose([scale, shape], fit["best"][:2], rtol=1e-3)
assert np.isclose(stats.genpareto.logpdf(excess, shape, 0, scale).sum(), fit["best"][2])
assert np.isclose(
    stats.expon.logpdf(excess, 0, excess.mean()).sum(), fit["exponential"]
)


def model(excess):
    scale = numpyro.sample("scale", dist.HalfNormal(SHARED["prior"]["spread"]))
    shape = numpyro.sample("shape", dist.Normal(0.0, SHARED["prior"]["shape"]))
    numpyro.sample("excess", GeneralizedParetoDistribution(scale, shape), obs=excess)


kernel = NUTS(
    model,
    target_accept_prob=0.95,
    init_strategy=init_to_value(values=dict(scale=excess.mean(), shape=0.1)),
)
run = MCMC(
    kernel,
    num_warmup=1000,
    num_samples=2000,
    num_chains=4,
    chain_method="vectorized",
    progress_bar=False,
)
run.run(jax.random.PRNGKey(0), jnp.asarray(excess))
for name, off in (("scale", 0.25), ("shape", 0.015)):
    chains = np.quantile(run.get_samples()[name], [0.5, 0.05, 0.95])
    print(name, "chains", chains.round(3), "grid", np.round(fit["posterior"][name], 3))
    assert np.allclose(chains, fit["posterior"][name], atol=off)

# the closest law of a parent, from draws in place of quantiles
rng = np.random.default_rng(1)
share = 0.1
for name, (law, _) in PARENTS.items():
    drawn = law.isf(share * rng.uniform(size=200_000)) - law.isf(share)
    c = stats.genpareto.fit(drawn, floc=0)[0]
    row = next(r for r in fit["parents"]["laws"][name]["rows"] if r["share"] == share)
    print(name, "draws", round(c, 3), "quantiles", round(row["shape"], 3))
    assert abs(c - row["shape"]) < 0.02
assert CONFIG["lines"][0] <= fit["line"] + 1e-3
print("all good")
