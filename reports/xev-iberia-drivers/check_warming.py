"""Checks of the numbers of tutorial 7.1 against other ways to them, and a few numbers of the page. Run by hand."""

import json

import jax
import numpy as np
import numpyro
import numpyro.distributions as dist
from fit_warming import CONFIG, covariates
from laws import HERE, chance, three
from maps import warming
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from scipy.stats import genextreme


fit = json.loads((HERE / "fits/warming.json").read_text())
y, x = np.array(fit["maxima"]), warming()
prior = CONFIG["prior"]


def model():
    level = numpyro.sample("level", dist.Normal(prior["centre"], prior["reach"]))
    effect = numpyro.sample("effect", dist.Normal(0, prior["effect"]))
    scale = numpyro.sample("scale", dist.HalfNormal(prior["spread"]))
    shape = numpyro.sample("shape", dist.Normal(0, prior["shape"]))
    law = GeneralizedExtremeValueDistribution(level + effect * x, scale, shape)
    numpyro.sample("tops", law, obs=y)


# importance sampling against NUTS
begin = init_to_value(values=dict(level=36.0, effect=3.0, scale=1.5, shape=0.0))
run = MCMC(
    NUTS(model, init_strategy=begin),
    num_warmup=1000,
    num_samples=2000,
    num_chains=2,
    chain_method="vectorized",
    progress_bar=False,
)
run.run(jax.random.PRNGKey(1))
draws, mine = run.get_samples(), fit["fits"]["warming"]
for name in ("effect", "scale", "shape"):
    print(
        name, "NUTS", np.round(three(draws[name]), 3), "ours", np.round(mine[name], 3)
    )
    assert np.allclose(three(draws[name]), mine[name], atol=0.12)

# the most likely slope by SciPy, without a prior
grid = np.linspace(0, 7, 141)
score = [
    genextreme.logpdf(y - b * x, *genextreme.fit(y - b * x, 0.2)).sum() for b in grid
]
print("most likely slope", grid[int(np.argmax(score))])

v = np.array(mine["kept"])
for name, at in (("1950", x[0]), ("2025", x[-1]), ("2 degrees", 2.0)):
    print(name, "above 40 °C:", np.round(three(chance(40.0, v, [at])), 3))
still = np.array(fit["fits"]["still"]["kept"])
print("standing still, above 40 °C:", np.round(three(chance(40.0, still, [])), 3))
for at in (0.0, 1.0, 1.5, 2.0):
    i = int(np.argmin(np.abs(np.array(fit["grid"]) - at)))
    print(
        at,
        "typical",
        np.round(fit["curve"]["2"][i], 1),
        "100-year",
        np.round(fit["curve"]["100"][i], 1),
    )
print(
    "years by the calendar and by the globe go together:",
    np.corrcoef(covariates()["calendar"][:, 0], x)[0, 1],
)
print("maxima", " ".join(f"{t:.1f}" for t in y))
print("warming", " ".join(f"{t:.2f}" for t in x))
kept = np.load(HERE / "fits/warming.npz")
print(
    "least and most of the map", kept["effect"][:, 0].min(), kept["effect"][:, 0].max()
)
