"""The gaps between the eruptions of Old Faithful, and six laws for them."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
ENDS = (0.5, (1 - CONFIG["inside"]) / 2, (1 + CONFIG["inside"]) / 2)
MINUTES = jnp.arange(CONFIG["minutes"] + 1.0)
LAWS = ("exponential", "weibull", "gamma", "lognormal", "two", "last")


def eruptions():
    """Each eruption but the first: the gap before it, whether the eruption before it was long, whether it is long itself, and its time in days."""
    table = pd.read_csv(HERE / "data/eruptions.csv")
    long = table.duration >= CONFIG["long"]
    return pd.DataFrame(
        dict(
            gap=table.waiting.astype(float),
            before=long.shift(1, fill_value=False),
            long=long,
            day=table.waiting.cumsum() / (24 * 60),
        )
    ).iloc[1:]


def around(name, prior):
    """A number that is positive, with this median, and a normal law for its logarithm."""
    return numpyro.sample(
        name, dist.LogNormal(jnp.log(prior["median"]), prior["spread"])
    )


def law_of(name, p, before):
    """The law of a gap, given the parameters. `before`: whether the last eruption was long, which only `last` looks at."""
    if name == "exponential":
        return dist.Exponential(1 / p["gap"])
    if name == "weibull":
        return dist.Weibull(p["gap"], p["shape"])
    if name == "gamma":
        return dist.Gamma(p["shape"], p["shape"] / p["gap"])
    if name == "lognormal":
        return dist.LogNormal(jnp.log(p["gap"]), p["width"])
    centre = jnp.log(jnp.stack([p["short"], p["longer"]], -1))
    width = jnp.stack([p["width_short"], p["width_longer"]], -1)
    if name == "two":
        share = jnp.stack([p["share"], 1 - p["share"]], -1)
        return dist.MixtureSameFamily(
            dist.Categorical(probs=share), dist.LogNormal(centre, width)
        )
    which = jnp.asarray(before, int)
    return dist.LogNormal(centre[..., which], width[..., which])


def model(name, gap, before, weights):
    """The gaps are independent. `weights` has a row for each fit, with 0 for the hidden gaps: all the fits run at once."""
    prior, p = CONFIG["prior"], {}
    with numpyro.plate("fits", len(weights)):
        if name in ("two", "last"):
            for group in ("short", "longer"):
                p[group] = around(group, prior[group])
                p[f"width_{group}"] = numpyro.sample(
                    f"width_{group}", dist.HalfNormal(prior["width"])
                )
            if name == "two":
                p["share"] = numpyro.sample("share", dist.Beta(*prior["share"]))
        else:
            p["gap"] = around("gap", prior["gap"])
            if name in ("weibull", "gamma"):
                p["shape"] = around("shape", prior["shape"])
            if name == "lognormal":
                p["width"] = numpyro.sample("width", dist.HalfNormal(prior["width"]))
    logs = jax.vmap(lambda q: law_of(name, q, before).log_prob(gap))(p)
    numpyro.factor("gaps", (weights * logs).sum())


def survival(name, draws, before):
    """The chance that a gap is longer than each minute of the grid: a row for each draw of the parameters."""
    grid = MINUTES.at[0].set(1e-9)
    return jax.vmap(lambda p: 1 - law_of(name, p, before).cdf(grid))(draws)


def gap_quantiles(curve, levels):
    """The gaps that a survival curve crosses at these levels, in minutes."""
    return np.interp(np.asarray(levels), 1 - np.asarray(curve), np.asarray(MINUTES))
