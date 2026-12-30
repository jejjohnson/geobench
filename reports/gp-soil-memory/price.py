"""What one gradient costs, in each form and for longer and longer records. Writes `fits/price.json`."""

import json

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro
import numpyro.distributions as dist
import pyrox_gp as px
from kernellib import Matern
from model import HERE, PRIOR, SETTINGS, model, soil
from numpyro.infer.util import initialize_model

from geobench.tutorials.runs import median_seconds
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DAYS, LONGEST = (
    CONFIG["days"],
    CONFIG["longest"],
)  # of the records, and the longest for the full covariance


def dense(way, y, seen):
    """The same model with the full covariance."""
    theta = {"mean": numpyro.sample("mean", dist.Normal(*PRIOR["mean"]))}
    theta |= {
        k: numpyro.sample(k, dist.LogNormal(np.log(PRIOR[k][0]), PRIOR[k][1]))
        for k in SETTINGS[1:]
    }
    days = jnp.arange(float(len(y)))[:, None]
    prior = px.GPPrior(
        Matern(variance=theta["size"] ** 2, lengthscale=theta["memory"], nu=0.5),
        days,
        mean_fn=lambda X: theta["mean"] * jnp.ones(len(X)),
        jitter=0.0,
    )
    px.gp_factor("y", prior, y, theta["noise"] ** 2)


if __name__ == "__main__":
    record, said = (
        soil()[0][10].ravel(),
        {},
    )  # seven seasons in a row, only for the clock
    record = np.where(np.isnan(record), np.nanmean(record), record)
    for way in ("dense", "walk", "marginal", "filter", "centred", "white"):
        for n in DAYS:
            if way == "dense" and n > LONGEST:
                continue
            args = (way, jnp.asarray(record[:n]), jnp.ones(n, bool))
            start = initialize_model(
                jr.key(CONFIG["seed"]),
                dense if way == "dense" else model,
                model_args=args,
            )
            value = jax.jit(jax.value_and_grad(start.potential_fn))
            z = start.param_info.z
            run = lambda value=value, z=z: jax.block_until_ready(value(z))
            seconds = median_seconds(run, fewest=CONFIG["runs"], at_least=0.0)
            said.setdefault(way, []).append(
                dict(days=n, ms=1000 * seconds, score=float(run()[0]))
            )
            print(way, n, said[way][-1], flush=True)
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/price.json").write_text(json.dumps(said, indent=1))
