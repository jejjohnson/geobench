"""Checks of tutorial 8.2 against NUTS and against a direct fit. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from curves import Bumps
from fit_splines import CONFIG, LINE, PERIOD, SD, law_of
from laws import ENDS
from moving import HERE, numbers_of, posterior
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import gev_log_prob, gev_return_level
from trends import PRIOR, later_years, record


fit = json.loads((HERE / "fits/splines.json").read_text())
years, y = record()
bumps = Bumps(years[0], years[-1], CONFIG["spacing"], CONFIG["until"])
B, h, many = jnp.asarray(bumps(years)), CONFIG["spacing"] / 10, bumps.many
begin, middle, end = jnp.asarray(bumps([years[0], years.mean(), years[-1]]))
assert np.allclose(bumps(years).sum(1), 1)


def model():
    """The model as the page writes it: steps of variance one, summed twice."""
    height = numpyro.sample("height", dist.Normal(PRIOR["centre"], PRIOR["reach"]))
    slope = numpyro.sample("slope", dist.Normal(0.0, SD))
    rough = numpyro.sample("rough", dist.HalfNormal(CONFIG["reach"][2]))
    turns = numpyro.sample("turns", dist.Normal(0.0, 1.0).expand([many - 2]))
    walk = jnp.append(jnp.zeros(2), jnp.cumsum(jnp.cumsum(turns))) * rough * h**1.5
    lean = slope - (end - begin) @ walk / ((years[-1] - years[0]) / 10)
    walk = walk + lean * h * jnp.arange(many)
    theta = numpyro.deterministic("theta", walk + height - middle @ walk)
    scale = numpyro.sample("scale", dist.HalfNormal(PRIOR["spread"]))
    shape = numpyro.sample("shape", dist.Normal(0.0, PRIOR["shape"]))
    law = GeneralizedExtremeValueDistribution(B @ theta, scale, shape)
    numpyro.sample("y", law, obs=jnp.asarray(y))


begin_at = dict(height=y.mean(), slope=0.0, rough=0.1, turns=jnp.zeros(many - 2))
begin_at.update(scale=y.std(), shape=0.01)
kernel = NUTS(
    model, target_accept_prob=0.95, init_strategy=init_to_value(values=begin_at)
)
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
for year, near in ((1951, 0.1), (1975, 0.1), (2022, 0.1), (2072, 0.6)):
    place = s["theta"] @ jnp.asarray(bumps([year])[0])
    top = gev_return_level(PERIOD, place, s["scale"], s["shape"])
    for name, v in dict(location=place, level=top).items():
        mine = fit["curves"]["2"][name][year - 1951]
        print(year, name, np.round(mine, 2), "NUTS", np.round(np.quantile(v, ENDS), 2))
        assert np.allclose(mine, np.quantile(v, ENDS), atol=near)

# the number of bumps doesn't matter
for r in fit["knots"]:
    print(r["bumps"], "bumps, worth", int(r["worth"]))
    assert np.allclose(r["location"][:72], fit["knots"][0]["location"][:72], atol=0.15)
    assert r["worth"] > 2000

# the next year: many draws of someone who has only those years, no mask
more, tops = later_years(LINE["until"])
every, all_y = np.append(years, more), np.append(y, tops)
for i in (0, 45):
    n = int(np.searchsorted(every, fit["ahead"]["years"][i]))
    law = law_of(every, Bumps(every[0], every[-1], CONFIG["spacing"]))
    few = law._replace(place=law.place[:n], width=law.width[:n], bend=law.bend[:n])
    draws, w = posterior(jnp.asarray(all_y[:n]), few, 2000, jax.random.key(2))
    each = gev_log_prob(all_y[n], *numbers_of(law, draws, n))
    direct = float(jnp.log(w @ jnp.exp(each)))
    print(int(every[n]), round(direct, 3), round(fit["ahead"]["2"][i], 3))
    assert abs(direct - fit["ahead"]["2"][i]) < 0.06
print("all good")
