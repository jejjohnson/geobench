"""Checks of the numbers of tutorial 7.4 against other ways to them. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from fit_harmonics import CONFIG, MONTHS, waves
from laws import HERE, three
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.primitives import design_matrix, gev_cdf, gev_log_prob
from scipy.stats import genextreme


fit = json.loads((HERE / "fits/harmonics.json").read_text())
many, low, prior = CONFIG["waves"], CONFIG["low"], CONFIG["prior"]
month, y = (np.array(fit["months"][k]) for k in ("month", "rain"))
X = design_matrix(waves(month, many))
D = X.shape[1]


def model():
    """The same law, with the harmonics as columns next to the ones."""
    size = lambda first, rest: jnp.full(D, rest).at[0].set(first)
    loc = numpyro.sample(
        "loc",
        dist.Normal(size(prior["centre"], 0.0), size(prior["reach"], prior["effect"])),
    )
    base = numpyro.sample("base", dist.HalfNormal(prior["spread"]))
    turn = numpyro.sample("turn", dist.Normal(0, prior["stretch"]).expand([D - 1]))
    shape = numpyro.sample("shape", dist.Normal(0, prior["shape"]))
    place, scale = X @ loc, base * jnp.exp(X[:, 1:] @ turn)
    wet = gev_log_prob(jnp.maximum(y, low), place, scale, shape)
    dry = jnp.log(gev_cdf(low, place, scale, shape))
    numpyro.factor("rain", jnp.where(y > low, wet, dry).sum())


begin = init_to_value(
    values=dict(
        loc=jnp.zeros(D).at[0].set(10.0),
        base=12.0,
        turn=jnp.zeros(D - 1),
        shape=0.1,
    )
)
run = MCMC(
    NUTS(model, init_strategy=begin),
    num_warmup=600,
    num_samples=800,
    num_chains=2,
    chain_method="vectorized",
    progress_bar=False,
)
run.run(jax.random.PRNGKey(1))
v = run.get_samples()
ours = fit["fits"][str(many)]
print("shape NUTS", np.round(three(v["shape"]), 3), "ours", np.round(ours["shape"], 3))
assert np.allclose(three(v["shape"]), ours["shape"], atol=0.03)
P = np.asarray(design_matrix(waves(MONTHS, many)))
place = np.asarray(v["loc"]) @ P.T
print("October NUTS", np.round(three(place[:, 9]), 2), "ours", ours["location"][9])

# the level of a year, from made years: twelve months each, for one draw after the other
rng, made = np.random.default_rng(2), []
kept = np.array(fit["kept"])[:200]
W = waves(MONTHS, many)
for u in kept:
    loc = u[0] + W @ u[1 : 1 + 2 * many]
    scale = np.exp(u[1 + 2 * many] + W @ u[2 + 2 * many : -1])
    year = genextreme.rvs(-u[-1], loc, scale, size=(40_000, 12), random_state=rng)
    made.append(np.quantile(year.max(1), 1 - 1 / CONFIG["period"]))
print(
    "level of a year, simulated:",
    np.round(three(made)),
    "solved:",
    np.round(ours["year"]),
)
at = fit["levels"].index(200.0)
print(
    "autumn at 100, 200, 300 mm:",
    [round(sum(fit["share"][i][8:11]), 2) for i in (16, at, -1)],
)
print("October there:", [round(fit["share"][i][9], 2) for i in (16, at, -1)])
print("levels", [fit["levels"][i] for i in (16, at, -1)])
print("scale", np.round(ours["scale"], 1)[:, 0])
for m in MONTHS:
    print(m, " ".join(f"{t:g}" for t in y[month == m]))
