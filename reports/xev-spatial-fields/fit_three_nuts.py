"""The same three fields as in `fit_three.py`, by NUTS on the exact law, as a check of the shortcut."""

import json
import time

import group
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import numpyro
import numpyro.distributions as dist
from fields import CONFIG as FIELDS, HERE, ball
from fit_location import told
from network import law
from numpyro.diagnostics import split_gelman_rubin
from pyrox_gp import GPPrior, gp_sample
from rain import stations

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
NUMBERS = ("location", "relative", "shape")


def model(X, y, seen):
    """The wettest days `y` (station, year) under a field for each number of the law."""
    prior = FIELDS["kinds"]["rain"]
    middle, wide = FIELDS["length"]
    v = []
    for i, name in enumerate(NUMBERS):
        mean = numpyro.sample(f"{name}_mean", dist.Normal(prior["centre"][i], prior["reach"][i]))
        size = numpyro.sample(f"{name}_size", dist.HalfNormal(prior["size"][i]))
        own = numpyro.sample(f"{name}_own", dist.HalfNormal(FIELDS["own"] * prior["size"][i]))
        length = numpyro.sample(f"{name}_length", dist.LogNormal(middle, wide))
        kernel = kl.Matern(nu=1.5, lengthscale=length, variance=size**2) + kl.White(own**2)
        # the records know the location well, so it is sampled as it is; the others as the root of their kernel times normal numbers
        hidden = i > 0
        flat = None if hidden else lambda X, mean=mean: jnp.full(len(X), mean)
        value = gp_sample(name, GPPrior(kernel, X, mean_fn=flat), whitened=hidden)
        v.append(value + mean if hidden else value)
    group.write(law(jnp.stack(v, 1)[:, None]), y, seen)


if __name__ == "__main__":
    where, _, y = stations()
    fill, seen = group.packed(y)
    X = jnp.asarray(ball(where.lat, where.lon))
    first = {k: jnp.asarray(float(v)) for k, v in CONFIG["first"].items()}
    first["location"] = jnp.asarray(np.log(np.nanmean(y, 1)) - CONFIG["below"])
    run = group.nuts(model, first, CONFIG["warm"], CONFIG["draws"])
    start = time.perf_counter()
    run.run(jax.random.PRNGKey(CONFIG["seed"]), X, jnp.asarray(fill), jnp.asarray(seen))
    each = jax.block_until_ready(run.get_samples(group_by_chain=True))
    seconds = time.perf_counter() - start
    kinds = ("mean", "size", "own", "length")
    out = dict(
        seconds=seconds,
        failed=int(run.get_extra_fields()["diverging"].sum()),
        rhat={k: [float(split_gelman_rubin(np.asarray(each[f"{n}_{k}"]))) for n in NUMBERS] for k in kinds},
        dials={k: [told(np.asarray(run.get_samples()[f"{n}_{k}"])).tolist() for n in NUMBERS] for k in kinds},
    )
    (HERE / "fits/three_nuts.json").write_text(json.dumps(out))
    print(json.dumps(out))
