"""Checks of tutorial 8.5: its levels against NUTS, and against years drawn from the law. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from fit_moving_levels import CONFIG, PERIOD, passed_once, passed_rarely
from iberia import CONFIG as IBERIA, PRIOR, cell_of, cells
from laws import ENDS
from moving import HERE
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import gev_icdf, gev_return_level
from trends import decades


fit = json.loads((HERE / "fits/moving_levels.json").read_text())["cell"]["place"]
where = cells()
middle, first = where.years.mean(), where.years[0]
y = jnp.asarray(where.maxima[cell_of(where, CONFIG["place"])])


def model():
    a = numpyro.sample("a", dist.Normal(PRIOR["centre"], PRIOR["reach"]))
    b = numpyro.sample("b", dist.Normal(0.0, IBERIA["trends"]["place"]))
    s = numpyro.sample("s", dist.HalfNormal(PRIOR["spread"]))
    k = numpyro.sample("k", dist.Normal(0.0, PRIOR["shape"]))
    place = a + b * jnp.asarray(decades(where.years, middle))
    numpyro.sample("y", GeneralizedExtremeValueDistribution(place, s, k), obs=y)


begin = {k: jnp.array(v) for k, v in dict(a=38.5, b=0.0, s=1.5, k=-0.1).items()}
kernel = NUTS(model, target_accept_prob=0.95, init_strategy=init_to_value(values=begin))
run = MCMC(
    kernel,
    num_warmup=1000,
    num_samples=2000,
    num_chains=4,
    chain_method="vectorized",
    progress_bar=False,
)
run.run(jax.random.key(1))
s = run.get_samples()
for year in (1950, 2025, 2075):
    place = s["a"] + s["b"] * float(decades(year, middle))
    a = np.array(fit["yearly"][int(year - first)])
    b = np.quantile(gev_return_level(PERIOD, place, s["s"], s["k"]), ENDS)
    print(year, a.round(2), "NUTS", b.round(2))
    assert np.allclose(a, b, atol=0.25)

# draw the years of the window many times, and count
rng = np.random.default_rng(1)
for row in fit["lives"][4::5]:
    x = decades(CONFIG["window"][0] + np.arange(row["years"]), middle)
    place = np.asarray(s["a"][:, None] + s["b"][:, None] * x)
    law = place, *(np.broadcast_to(s[k][:, None], place.shape) for k in ("s", "k"))
    u = rng.uniform(size=(20, *place.shape))
    came = np.asarray(gev_icdf(jnp.asarray(u), *map(jnp.asarray, law)))
    times = (came > row["once"]).sum(-1).mean()
    passed = (came > row["rarely"]).any(-1).mean()
    print(row["years"], "times", times.round(3), "chance", passed.round(3))
    assert abs(times - 1) < 0.06 and abs(passed - CONFIG["chance"]) < 0.01
    law = tuple(map(jnp.asarray, law))
    assert abs(float(passed_once(law)) - row["once"]) < 0.1
    assert abs(float(passed_rarely(law)) - row["rarely"]) < 0.1

# how fast the cells warmed until each split, with a line through the maxima: page 8.5 explains its test with it
for split in (*CONFIG["splits"], int(where.years[-1])):
    known = where.years <= split
    slope = np.polyfit(where.years[known] / 10, where.maxima[:, known].T, 1)[0]
    print("until", split, "the middle cell warmed by", np.median(slope).round(2))
known, after = where.years <= 1980, (where.years > 1980) & (where.years <= 2005)
line = np.polyfit(where.years[known], where.maxima[:, known].T, 1)
above = where.maxima[:, after] - (np.outer(line[0], where.years[after]) + line[1:].T)
slope = np.polyfit(where.years[after] / 10, where.maxima[:, after].T, 1)[0]
print("1981 to 2005: slope", np.median(slope).round(2), end=", ")
print("above the line until 1980 by", np.median(above.mean(1)).round(2))
print("all good")
