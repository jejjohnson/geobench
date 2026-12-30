"""Checks of tutorial 10.1 against NUTS, which has no grid. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from laws import ENDS
from numpyro.diagnostics import effective_sample_size
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_lgm import RW1, PCPrecision
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import gev_return_level
from trends import PRIOR, record
from walk import CONFIG, HERE, PERIOD, rate


fit = json.loads((HERE / "fits/random_walk.json").read_text())
years, y = record()
n, later = len(years), 10
ahead = n + later


def law(place):
    """The GEV around a location, as the page writes it."""
    numpyro.deterministic("place", place)
    scale = numpyro.sample("scale", dist.HalfNormal(PRIOR["spread"]))
    shape = numpyro.sample("shape", dist.Normal(0.0, PRIOR["shape"]))
    seen = GeneralizedExtremeValueDistribution(place[:n], scale, shape)
    numpyro.sample("y", seen, obs=jnp.asarray(y))


def steps():
    """The walk through its steps, each one a standard normal number."""
    first = numpyro.sample("first", dist.Normal(PRIOR["centre"], PRIOR["reach"]))
    step = numpyro.sample("step", dist.Exponential(rate()))
    z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([ahead - 1]))
    law(first + step * jnp.append(0.0, jnp.cumsum(z)))


walk = RW1(
    ahead, name="walk", tau_prior=PCPrecision(*CONFIG["large"]), scale_model=False
)


def places():
    """The walk through its places, as pyrox-lgm samples it."""
    middle = numpyro.sample("middle", dist.Normal(PRIOR["centre"], PRIOR["reach"]))
    place = middle + walk.sample()
    law(place)


begin = dict(first=y.mean(), step=jnp.array(0.1), z=jnp.zeros(ahead - 1), scale=y.std())
begin.update(
    shape=jnp.array(0.01),
    middle=y.mean(),
    walk=jnp.zeros(ahead),
    walk_tau=jnp.array(50.0),
)
for model, near in ((steps, 0.12), (places, 0.25)):
    kernel = NUTS(
        model, target_accept_prob=0.95, init_strategy=init_to_value(values=begin)
    )
    run = MCMC(
        kernel,
        num_warmup=500,
        num_samples=1000,
        num_chains=2,
        chain_method="vectorized",
        progress_bar=False,
    )
    run.run(jax.random.key(1))
    s = run.get_samples()
    step = np.asarray(s["step"] if model is steps else s["walk_tau"] ** -0.5)
    worth = effective_sample_size(step.reshape(2, -1))
    print(
        model.__name__,
        "step",
        np.quantile(step, ENDS),
        fit["steps"]["said"][1],
        "worth",
        int(worth),
    )
    for name in ("scale", "shape"):
        print("  ", name, np.quantile(s[name], ENDS), fit[name])
    top = gev_return_level(PERIOD, s["place"], s["scale"][:, None], s["shape"][:, None])
    for t in (0, 35, 71, ahead - 1):
        for what, v in dict(location=s["place"], level=top).items():
            a, b = np.array(fit["walk"][what][t]), np.quantile(v[:, t], ENDS)
            print("  ", 1951 + t, what, np.round(a, 2), "NUTS", np.round(b, 2))
            assert np.allclose(a, b, atol=[near, 2.5 * near, 2.5 * near])
print("all good")
