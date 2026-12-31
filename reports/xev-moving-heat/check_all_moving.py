"""Checks of tutorial 8.4 against NUTS, and of its small fits against large ones. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from fit_all_moving import CONFIG, PERIOD
from iberia import CONFIG as IBERIA, MODELS, PRIOR, cells, three_lines
from laws import ENDS
from moving import HERE, posterior, told
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import gev_return_level
from trends import decades


fit = json.loads((HERE / "fits/all_moving.json").read_text())
kept = np.load(HERE / "fits/all_moving.npz")
where = cells()
x = jnp.asarray(decades(where.years, where.years.mean()))
y = jnp.asarray(where.maxima[fit["here"]])


def model():
    """The model as the page writes it, with all three lines."""
    at = lambda name, law: numpyro.sample(name, law)
    a = at("a", dist.Normal(PRIOR["centre"], PRIOR["reach"]))
    b = at("b", dist.Normal(0.0, IBERIA["trends"]["place"]))
    s = at("s", dist.HalfNormal(PRIOR["spread"]))
    c = at("c", dist.Normal(0.0, IBERIA["trends"]["width"]))
    k = at("k", dist.Normal(0.0, PRIOR["shape"]))
    d = at("d", dist.Normal(0.0, IBERIA["trends"]["bend"]))
    law = GeneralizedExtremeValueDistribution(a + b * x, s * jnp.exp(c * x), k + d * x)
    numpyro.sample("y", law, obs=y)


begin = dict(a=38.5, b=0.0, s=1.5, c=0.0, k=-0.1, d=0.0)
begin = {k: jnp.array(v) for k, v in begin.items()}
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
mine = fit["cell"]["all"]
for name, k in dict(place="b", width="c", bend="d").items():
    a, b = np.array(mine["trend"][name]), np.quantile(s[k], ENDS)
    print(name, a.round(3), "NUTS", b.round(3))
    assert np.allclose(a, b, atol=0.02)
for year, near in ((1950, 0.4), (2025, 0.3), (2075, 0.7)):
    t = float(decades(year, where.years.mean()))
    top = gev_return_level(
        PERIOD, s["a"] + s["b"] * t, s["s"] * jnp.exp(s["c"] * t), s["k"] + s["d"] * t
    )
    a, b = np.array(mine["level"][str(year)]), np.quantile(top, ENDS)
    print(year, a.round(2), "NUTS", b.round(2))
    assert np.allclose(a, b, atol=near)

# the many small fits: the same cells with ten times the draws
law = three_lines(where.years, where.years.mean(), MODELS["all"])
for cell in range(0, len(where.maxima), 200):
    y = jnp.asarray(where.maxima[cell])
    draws, w = posterior(y, law, 10 * CONFIG["draws_map"], jax.random.key(3))
    for i, k in enumerate((1, 3, 5)):
        a, b = kept["all_trend"][cell, :, i], np.array(told(draws[:, k], w))
        assert np.allclose(a, b, atol=(0.05, 0.02, 0.01)[i]), (cell, k, a, b)
print("all good")
