"""Checks of the numbers of tutorial 7.2 against other ways to them. Run by hand."""

import json

import jax
import numpy as np
import numpyro
import numpyro.distributions as dist
from fit_nao import CONFIG
from laws import HERE, three
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import design_matrix
from scipy.stats import genextreme


fit = json.loads((HERE / "fits/nao.json").read_text())
y = np.array(fit["maxima"]) / fit["unit"]
drive = {k: np.array(v) for k, v in fit["drivers"].items()}
prior = CONFIG["prior"]


def model(X):
    """The effects of all columns at once, with the level as the first one."""
    middle = np.r_[prior["centre"], np.zeros(X.shape[1] - 1)]
    wide = np.r_[prior["reach"], np.full(X.shape[1] - 1, prior["effect"])]
    beta = numpyro.sample("beta", dist.Normal(middle, wide).to_event(1))
    scale = numpyro.sample("scale", dist.HalfNormal(prior["spread"]))
    shape = numpyro.sample("shape", dist.Normal(0, prior["shape"]))
    law = GeneralizedExtremeValueDistribution(X @ beta, scale, shape)
    numpyro.sample("tops", law, obs=y)


for name, chosen in (("nao", ["nao"]), ("nao_globe", ["nao", "globe"])):
    X = np.asarray(design_matrix(np.stack([drive[c] for c in chosen], 1)))
    begin = init_to_value(
        values=dict(beta=np.r_[0.8, np.zeros(len(chosen))], scale=0.5, shape=0.0)
    )
    run = MCMC(
        NUTS(model, init_strategy=begin),
        num_warmup=1000,
        num_samples=2000,
        num_chains=2,
        chain_method="vectorized",
        progress_bar=False,
    )
    run.run(jax.random.PRNGKey(1), X)
    draws, mine = run.get_samples(), fit["fits"][name]
    pairs = [(three(draws["beta"][:, 1 + j]), e) for j, e in enumerate(mine["effects"])]
    pairs += [(three(draws[k]), mine[k]) for k in ("scale", "shape")]
    for nuts, ours in pairs:
        print(name, "NUTS", np.round(nuts, 3), "ours", np.round(ours, 3))
        assert np.allclose(nuts, ours, atol=0.03)

# any winter: made winters with an index out of the record, for one draw after the other
rng, nao, v = (
    np.random.default_rng(1),
    drive["nao"],
    np.array(fit["fits"]["nao"]["kept"]),
)
made = [
    np.quantile(
        genextreme.rvs(
            -u[3],
            loc=u[0] + u[1] * rng.choice(nao, 100_000),
            scale=np.exp(u[2]),
            random_state=rng,
        ),
        0.99,
    )
    for u in v
]
at = fit["periods"].index(CONFIG["period"])
print("any winter, simulated:", np.round(np.multiply(three(made), fit["unit"]), 1))
print("any winter, solved:   ", np.round(fit["any"][at], 1))
assert np.allclose(three(made)[0] * fit["unit"], fit["any"][at][0], atol=2)
print("index: mean, spread:", nao.mean(), nao.std())
order = np.argsort(fit["maxima"])[::-1][:10]
print([(fit["years"][0] + int(i), fit["maxima"][i], round(nao[i], 1)) for i in order])
print("maxima", " ".join(f"{t:.1f}" for t in fit["maxima"]))
print("index", " ".join(f"{t:.2f}" for t in nao))
print("globe", " ".join(f"{t:.2f}" for t in drive["globe"]))
