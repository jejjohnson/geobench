"""The model of 20.3 and its sampler: every rate, wind, place and shape that fits."""

from functools import partial

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from inversion import BENDS, HOUR, NAMES, real, waves
from numpyro.infer import MCMC, NUTS

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
NOISES = ("normal", "heavy")


def model(reader, picture, told, error, k, noise):
    """A straight chain of puffs, a wind and the noise of a picture.

    Args:
        told: the wind at 10 m that we were told [m/s], its logarithm off by `error`.
        k: a and b of the effective wind, a U10 + b.
        noise: "normal", the ground's waves and an error of the plume in each cell;
            or "heavy", a Student-t of its own for each cell.
    """
    z = numpyro.sample("z", dist.Normal().expand([len(NAMES)]).to_event(1))
    z = jnp.concatenate([z, jnp.zeros(BENDS)])
    wind = numpyro.sample("wind", dist.LogNormal(jnp.log(told), error))
    speed = jnp.maximum(k[0] * wind + k[1], 0.1)
    numpyro.deterministic("rate", jnp.exp(real(z)[0]) * speed * HOUR)
    predicted = reader.picture(real(z))
    if noise == "normal":
        middle, spread = CONFIG["own"]
        own = numpyro.sample("own", dist.LogNormal(jnp.log(middle), spread))
        wave = jnp.sqrt(reader.variance(own))
        error = dist.Normal(waves(predicted), wave).to_event(2)
        numpyro.sample("picture", error, obs=waves(picture))
    else:
        middle, spread = CONFIG["scale"]
        scale = numpyro.sample("scale", dist.LogNormal(jnp.log(middle), spread))
        error = dist.StudentT(CONFIG["freedom"], predicted, scale).to_event(2)
        numpyro.sample("picture", error, obs=picture)


def sampler(noise):
    """A sampler that compiles once and then takes any picture."""
    return MCMC(
        NUTS(partial(model, noise=noise)),
        num_warmup=CONFIG["warmup"],
        num_samples=CONFIG["draws"],
        num_chains=CONFIG["chains"],
        chain_method="vectorized",
        progress_bar=False,
        jit_model_args=True,
    )


def begin(noise, z, told):
    """Where the chains start: each at some distance from the best fit `z` of 20.1, so
    that they can disagree, and at the wind that we were told. The logarithms are
    NumPyro's, for numbers that can't be negative."""
    size = "own" if noise == "normal" else "scale"
    start = {
        "z": jnp.asarray(z)[: len(NAMES)],
        "wind": jnp.log(told),
        size: jnp.log(CONFIG[size][0]),
    }
    rng = np.random.default_rng(CONFIG["seed"])
    away = CONFIG["apart"] * rng.normal(size=(CONFIG["chains"], len(NAMES)))
    start = {
        k: jnp.broadcast_to(v, (CONFIG["chains"], *v.shape)) for k, v in start.items()
    }
    return start | {"z": start["z"] + away}
