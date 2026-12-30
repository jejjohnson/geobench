"""Checks of tutorial 8.3 against NUTS and against a direct fit. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from fit_gp_trend import CONFIG, LINE, PERIOD, SD, matern, rivals
from laws import ENDS
from moving import HERE, numbers_of, posterior
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import gev_log_prob, gev_return_level
from trends import PRIOR, decades, later_years, record


fit = json.loads((HERE / "fits/gp_trend.json").read_text())
years, y = record()
n, span = len(years), np.r_[years, 2032, 2052, 2072]
gap = jnp.asarray(abs(span[:, None] - span).astype(float))
x = jnp.asarray(decades(span, years.mean()))
assert np.allclose(matern(np.zeros(1), 20.0, 2.5), 1)


def model(lean):
    """The model as the page writes it: a dense kernel, whitened, with every lengthscale and size allowed."""
    height = numpyro.sample("height", dist.Normal(PRIOR["centre"], PRIOR["reach"]))
    slope = numpyro.sample("slope", dist.Normal(0.0, SD)) if lean else 0.0
    centre, spread = CONFIG["length_prior"]
    length = numpyro.sample("length", dist.LogNormal(jnp.log(centre), spread))
    size = numpyro.sample("size", dist.HalfNormal(CONFIG["size_reach"]))
    q = jnp.sqrt(5.0) * gap / length
    K = (1 + q + q**2 / 3) * jnp.exp(-q) + 1e-6 * jnp.eye(len(span))
    z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([len(span)]))
    place = height + slope * x + size * jnp.linalg.cholesky(K) @ z
    numpyro.deterministic("place", place)
    scale = numpyro.sample("scale", dist.HalfNormal(PRIOR["spread"]))
    shape = numpyro.sample("shape", dist.Normal(0.0, PRIOR["shape"]))
    law = GeneralizedExtremeValueDistribution(place[:n], scale, shape)
    numpyro.sample("y", law, obs=jnp.asarray(y))


begin = dict(height=y.mean(), slope=0.0, length=25.0, size=0.3)
begin.update(z=jnp.zeros(len(span)), scale=y.std(), shape=0.01)
for name, lean in dict(gp=False, both=True).items():
    kernel = NUTS(
        model, target_accept_prob=0.9, init_strategy=init_to_value(values=begin)
    )
    run = MCMC(
        kernel,
        num_warmup=500,
        num_samples=1000,
        num_chains=2,
        chain_method="vectorized",
        progress_bar=False,
    )
    run.run(jax.random.key(1), lean)
    s = run.get_samples()
    mine = fit["curves"][name]
    print(name, "length", np.round(mine["length"], 1), np.quantile(s["length"], ENDS))
    print("  size", np.round(mine["size"], 2), np.quantile(s["size"], ENDS))
    for year, near in ((1951, 0.15), (1986, 0.15), (2022, 0.2), (2072, 0.6)):
        place = s["place"][:, int(np.searchsorted(span, year))]
        top = gev_return_level(PERIOD, place, s["scale"], s["shape"])
        for what, v in dict(location=place, level=top).items():
            a, b = np.array(mine[what][year - 1951]), np.quantile(v, ENDS)
            print("  ", year, what, np.round(a, 2), "NUTS", np.round(b, 2))
            assert abs(a[0] - b[0]) < near
            assert np.allclose(a, b, atol=3 * near)

# the next year: many draws of someone who has only those years, no mask
more, tops = later_years(LINE["until"])
every, all_y = np.append(years, more), np.append(y, tops)
law = rivals(every)["both"]
for i in (0, 45):
    k = int(np.searchsorted(every, fit["ahead"]["years"][i]))
    few = law._replace(place=law.place[:, :k], width=law.width[:k], bend=law.bend[:k])
    draws, w = posterior(jnp.asarray(all_y[:k]), few, 2000, jax.random.key(2))
    each = gev_log_prob(all_y[k], *numbers_of(law, draws, k))
    direct = float(jnp.log(w @ jnp.exp(each)))
    print(int(every[k]), round(direct, 3), round(fit["ahead"]["both"][i], 3))
    assert abs(direct - fit["ahead"]["both"][i]) < 0.06
print("all good")
