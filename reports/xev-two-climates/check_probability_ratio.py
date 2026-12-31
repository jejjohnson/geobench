"""Checks of the numbers of tutorial 9.1 against NUTS and a count, and a few numbers of the page. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from climates import HERE, ends, ratio
from fit_probability_ratio import BEFORE, CONFIG, PRIOR
from laws import chance, posterior
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import nonstationary_return_period
from scipy.stats import genextreme


fit = json.loads((HERE / "fits/probability_ratio.json").read_text())
kept = np.load(HERE / "fits/probability_ratio.npz")
y, x = np.array(fit["maxima"]), np.array(fit["x"])


def model():
    level = numpyro.sample("level", dist.Normal(PRIOR["centre"], PRIOR["reach"]))
    effect = numpyro.sample("effect", dist.Normal(0, PRIOR["effect"]))
    scale = numpyro.sample("scale", dist.HalfNormal(PRIOR["spread"]))
    shape = numpyro.sample("shape", dist.Normal(0, PRIOR["shape"]))
    law = GeneralizedExtremeValueDistribution(level + effect * x, scale, shape)
    numpyro.sample("tops", law, obs=y)


begin = dict(level=36.0, effect=3.0, scale=1.5, shape=0.0)
begin = init_to_value(values={k: jnp.array(v) for k, v in begin.items()})
run = MCMC(
    NUTS(model, init_strategy=begin),
    num_warmup=1000,
    num_samples=2500,
    num_chains=4,
    chain_method="vectorized",
    progress_bar=False,
)
run.run(jax.random.PRNGKey(1))
s = run.get_samples()
for event in fit["page"]["events"]:
    period = [
        np.asarray(
            nonstationary_return_period(
                event["height"], s["level"] + s["effect"] * w, s["scale"], s["shape"]
            )
        )
        for w in (fit["warming"], BEFORE)
    ]
    theirs = ends(ratio(1 / period[0], 1 / period[1]))
    print(event["height"], "ratio", event["ratio"], "NUTS", theirs)
    assert abs(np.log(theirs[1] / event["ratio"][1])) < 0.35
    assert np.allclose(
        np.quantile(1 / period[0], [0.5, 0.05, 0.95]), event["now"], atol=0.03
    )

# what a study says just after a record, counted by hand for one law: how rare is the last year if it beat the others?
rng = np.random.default_rng(3)
v = np.median(np.array(fit["kept"]), 0)
loc = v[0] + 1.5 * x
z = genextreme.rvs(
    -v[3], loc=loc, scale=np.exp(v[2]), size=(40000, len(x)), random_state=rng
)
top = z[z[:, -1] > z[:, :-1].max(1), -1]
true = genextreme.sf(top, -v[3], loc=loc[-1], scale=np.exp(v[2]))
print(
    "picked", len(top) / 40000, "true period", np.median(1 / true), fit["made"]["1.5"]
)

print(
    "study in the week after:",
    {k: np.round(fit[k]["period"], 1) for k in ("then_in", "then_out", "then_stopped")},
)
print(
    "map",
    fit["map"],
    "test",
    {k: np.round(fit["test"][k], 3) for k in ("foreseen", "came")},
)
low = kept["ratio"][:, 1]
for k, (north, east) in dict(
    seville=(37.375, -5.875),
    lisbon=(38.875, -9.125),
    barcelona=(41.625, 2.125),
    bilbao=(43.125, -2.875),
).items():
    where = np.load(HERE.parent / "xev-iberia-space-maxima/fits/maxima.npz")
    c = int(
        ((where["latitude"] - north) ** 2 + (where["longitude"] - east) ** 2).argmin()
    )
    print(
        k,
        "level",
        kept["level"][c].round(1),
        "at least",
        low[c],
        "median",
        kept["ratio"][c, 0],
        "before",
        1 / kept["before"][c],
    )
by_year = np.array(fit["test"]["by_year"])
print(
    "later years below what was foreseen:",
    int((by_year[-25:] < np.array(fit["test"]["foreseen_by_year"])[-25:]).sum()),
)
rates = CONFIG["period"]
print(
    "ratio foreseen",
    fit["test"]["foreseen"][1] / fit["test"]["foreseen"][0],
    "came",
    fit["test"]["came"][1] / fit["test"]["came"][0],
    rates,
)

# how much the low end for the event moves with the random draws, and with maxima that are rounded to 0.1 degC
z = np.array(fit["height"]), np.array(fit["warming"])
for name, tops, globe, event in (
    ("as fitted", y, x, z),
    ("rounded", y.round(1), x.round(2), (z[0].round(1), z[1].round(2))),
):
    low = []
    for key in range(8):
        v, _ = posterior(
            jax.random.PRNGKey(key),
            tops,
            globe[:, None],
            prior=PRIOR,
            many=CONFIG["draws"],
        )
        p1, p0 = (chance(event[0], np.asarray(v), [w]) for w in (event[1], BEFORE))
        low.append(ends(ratio(p1, p0))[1])
    print(name, "low end", np.round(sorted(low)))
print(
    "ceilings",
    fit["ceiling"],
    "settles at",
    fit["settles"],
    "pieces",
    fit["test"]["pieces"],
)
