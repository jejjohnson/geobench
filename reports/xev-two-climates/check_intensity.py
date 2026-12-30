"""Checks of the numbers of tutorial 9.2: the short cut against the quantiles, a chain of NUTS, and other ways to see that the rain of the maps drifts. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from climates import HERE
from fit_intensity import BEFORE, CONFIG, factor, fits_of, moved, record
from laws import both, chance, level, shift, three
from maps import YEARS, warming
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from scipy.stats import theilslopes


fit = json.loads((HERE / "fits/intensity.json").read_text())
x = warming()
now = fit["madrid"]["warming"]

# F0^-1(F1(z)) by the quantiles themselves, where the event is below the ceiling of its own climate
for name, law in (("page", shift), ("both", both)):
    v = np.array(fit["madrid"][name]["kept"])
    z = 40.0
    p = chance(z, v, [now], law)
    inside = (p > 1e-6) & (p < 1 - 1e-9)
    there = np.array(
        [
            level(1 / q, u[None], [BEFORE], law)[0]
            for q, u in zip(p[inside], v[inside], strict=True)
        ]
    )
    assert np.allclose(there, moved(z, v, now, BEFORE, law)[inside], atol=1e-6)
    print(name, "short cut and quantiles agree in", int(inside.sum()), "draws")

# the rain of Valencia's station with NUTS
tops = pd.read_csv(HERE / "data/tops.csv", dtype=dict(station_id=str))
table = record(tops, "rain", 99)
y = table.loc[CONFIG["station"]].to_numpy()
seen = np.isfinite(y)
P = CONFIG["rain_prior"]


def model(z, w):
    start = numpyro.sample("start", dist.Normal(P["centre"], P["reach"]))
    effect = numpyro.sample("effect", dist.Normal(0, P["effect"]))
    scale = numpyro.sample("scale", dist.HalfNormal(P["spread"]))
    shape = numpyro.sample("shape", dist.Normal(0, P["shape"]))
    by = jnp.exp(effect * w)
    law = GeneralizedExtremeValueDistribution(start * by, scale * by, shape)
    numpyro.sample("tops", law, obs=z)


begin = {
    k: jnp.array(v)
    for k, v in dict(start=0.8, effect=0.0, scale=0.3, shape=0.1).items()
}
run = MCMC(
    NUTS(model, init_strategy=init_to_value(values=begin)),
    num_warmup=1000,
    num_samples=2000,
    num_chains=4,
    chain_method="vectorized",
    progress_bar=False,
)
run.run(jax.random.PRNGKey(1), y[seen] / y[seen].mean(), x[seen])
theirs = three(
    100 * np.expm1(np.asarray(run.get_samples()["effect"]) * (x[-1] - BEFORE))
)
print("Valencia, per cent", fit["one_station"]["change"], "NUTS", theirs)
assert np.allclose(theirs, fit["one_station"]["change"], atol=4)

# the drift: each station against its own cell, with a rank slope that no single year can bend
share = np.array(fit["rain"]["share"])
print(
    "cell over station, by ten years: rain",
    share.round(2),
    "heat",
    np.round(fit["heat"]["share"], 3),
)
for kind in ("rain", "heat"):
    for who in ("stations", "same"):
        t = fit[kind][who]["together"]
        s = theilslopes(t["by_year"], x)
        print(
            kind,
            who,
            "line",
            np.round(t["slope"], 1),
            "ranks",
            round(s.slope, 1),
            np.round([s.low_slope, s.high_slope], 1),
        )
one, _, _ = fits_of(table.to_numpy(), x, factor, P)
print(
    "shapes of the rain at the stations",
    np.quantile(np.median(one[:, :, 3], 1), [0.05, 0.5, 0.95]).round(2),
)
clear = [
    n
    for n, c in zip(
        fit["rain"]["names"],
        np.load(HERE / "fits/intensity.npz")["rain_stations"],
        strict=True,
    )
    if c[2] < 0
]
print("clearly down", clear)
cube = np.load(HERE / "fits/intensity.npz")
for kind in ("heat", "rain"):
    for who in ("cells", "stations", "same"):
        print(kind, who, {k: round(v, 2) for k, v in fit[kind][who]["test"].items()})
