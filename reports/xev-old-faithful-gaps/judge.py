"""How well the law of the gaps is found from a short record, with and without the last, open gap. Writes `fits/judged.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from gaps import ENDS, HERE
from jax.scipy.special import gammaincc, logsumexp
from pyrox_xtreme.point_processes.primitives import renewal_sample

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def axis(name):
    """An unknown on a grid that is even in its logarithm, and its log-prior."""
    low, high, many = CONFIG["cells"][name]
    prior, value = CONFIG["prior"][name], jnp.geomspace(low, high, int(many))
    return value, -0.5 * (jnp.log(value / prior["median"]) / prior["spread"]) ** 2


MEAN, MEAN_PRIOR = axis("mean")
SHAPE, SHAPE_PRIOR = axis("shape")


def posterior(times, mask, window, open_gap):
    """The posterior of the mean gap and of the shape of a gamma law, summed over the other one.

    It is `renewal_log_prob` of pyrox-xtreme for a gamma law, from three sums over the gaps: that way ten thousand cells are cheap.
    """
    gaps = jnp.where(mask, jnp.diff(times, prepend=0.0), 1.0)
    n, total, logs = mask.sum(), (gaps * mask).sum(), jnp.log(gaps).sum()
    m, k = jnp.meshgrid(MEAN, SHAPE, indexing="ij")
    rate = k / m
    like = n * (k * jnp.log(rate) - jax.scipy.special.gammaln(k))
    like += (k - 1) * logs - rate * total
    if open_gap:
        # nothing has happened since the last event: the gap is at least that long
        like += jnp.log(jnp.clip(gammaincc(k, rate * (window - total)), 1e-300))
    like += MEAN_PRIOR[:, None] + SHAPE_PRIOR
    like -= logsumexp(like)
    return jnp.exp(like).sum(1), jnp.exp(like).sum(0)


def read(weight, value):
    """The median and the range of an unknown, from its weights on the grid. Half of a cell lies below its value."""
    below = jnp.cumsum(weight) - weight / 2
    return jnp.interp(jnp.asarray(ENDS), below, jnp.log(value))


def one(key, window):
    """A made record from time 0 on, and what each way says about it."""
    law = dist.Gamma(CONFIG["shape"], CONFIG["shape"])
    times, mask, _ = renewal_sample(key, law, window, CONFIG["room"])
    out = []
    for open_gap in (True, False):
        mean, shape = posterior(times, mask, window, open_gap)
        out.append(jnp.stack([read(mean, MEAN), read(shape, SHAPE)]))
    return jnp.stack(out)


if __name__ == "__main__":
    out, truth = {}, np.log([1.0, CONFIG["shape"]])
    for i, window in enumerate(CONFIG["gaps"]):
        keys = jax.random.split(
            jax.random.PRNGKey(CONFIG["seed"] + i), CONFIG["records"]
        )
        found = jax.lax.map(
            lambda k, w=window: one(k, float(w)), keys, batch_size=CONFIG["batch"]
        )
        found = np.asarray(found)  # record, way, unknown, median and range
        out[window] = {
            way: {
                name: dict(
                    middle=float(np.exp(np.median(found[:, w, u, 0]))),
                    error=float(rms(found[:, w, u, 0] - truth[u])),
                    inside=float(
                        (
                            (found[:, w, u, 1] <= truth[u])
                            & (truth[u] <= found[:, w, u, 2])
                        ).mean()
                    ),
                    # the share of the records that tell the law from an exponential one
                    clear=float((found[:, w, u, 1] > 0).mean()),
                )
                for u, name in enumerate(("mean", "shape"))
            }
            for w, way in enumerate(("open", "dropped"))
        }
        print(window, json.dumps(out[window]))
    (HERE / "fits/judged.json").write_text(json.dumps(out, indent=1))
