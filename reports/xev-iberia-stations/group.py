"""The stations as members of a group, by NUTS."""

import os
from typing import NamedTuple

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
CORES = f"--xla_force_host_platform_device_count={CONFIG['chains']}"
os.environ.setdefault("XLA_FLAGS", CORES)

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from network import CENTRE, REACH, law
from numpyro.diagnostics import split_gelman_rubin
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution


# what a model lets differ from station to station: location, relative scale, shape
MODELS = {k: np.array(v, float) for k, v in CONFIG["models"].items()}


def model(y, seen, free):
    """The wettest days `y` (station, year) of a group. `free` is 1 for a number that may differ between stations and 0 for one that they share."""
    centre = numpyro.sample("centre", dist.Normal(CENTRE, REACH).to_event(1))
    spread = numpyro.sample("spread", dist.HalfNormal(REACH).to_event(1)) * free
    with numpyro.plate("stations", len(y)):
        # the records know the locations well, so they are sampled as they are; for the other two we sample the place within the group
        a = numpyro.sample("a", dist.Normal(centre[0], spread[0]))
        z = numpyro.sample("z", dist.Normal(0, 1).expand([2]).to_event(1))
    v = jnp.concatenate([a[:, None], centre[1:] + spread[1:] * z], 1)
    numpyro.deterministic("v", v)
    write(law(v[:, None]), y, seen)


def packed(y):
    """The years that a station has, moved to the front: the same record in fewer columns."""
    seen = np.isfinite(y)
    order = np.argsort(~seen, axis=1, kind="stable")[:, : seen.sum(1).max()]
    seen, y = (np.take_along_axis(q, order, 1) for q in (seen, y))
    return np.where(seen, y, np.nanmean(y, 1)[:, None]), seen


def write(law, y, seen):
    """The years that are there, seen by the GEV of their station."""
    each = GeneralizedExtremeValueDistribution(*law).log_prob(y)
    numpyro.factor("y", jnp.where(seen, each, 0.0).sum())


def nuts(model, first, warm=CONFIG["warm"], draws=CONFIG["draws"]):
    """The chains of a model that start at `first`."""
    kernel = NUTS(
        model,
        init_strategy=init_to_value(values=first),
        target_accept_prob=CONFIG["accept"],
    )
    return MCMC(
        kernel,
        num_warmup=warm,
        num_samples=draws,
        num_chains=CONFIG["chains"],
        chain_method="parallel",
        progress_bar=False,
    )


class Drawn(NamedTuple):
    """What the chains give, and how they did."""

    centre: np.ndarray  # (draw, 3)
    spread: np.ndarray  # (draw, 3)
    v: np.ndarray  # (draw, station, 3)
    failed: int  # steps that diverged
    rhat: float  # the worst of the numbers of the group, 1 if the chains agree


class Sampler:
    """NUTS for networks of the same size: what is compiled once is used again."""

    def __init__(self, stations, warm=CONFIG["warm"], draws=CONFIG["draws"]):
        first = dict(
            centre=jnp.asarray(CONFIG["first"]["centre"]),
            spread=jnp.asarray(CONFIG["first"]["spread"]),
            a=jnp.full(stations, CONFIG["first"]["centre"][0]),
            z=jnp.zeros((stations, 2)),
        )
        self.run = nuts(model, first, warm, draws)

    def __call__(self, y, name, seed):
        fill, seen = packed(y)
        free = MODELS[name]
        self.run.run(
            jax.random.PRNGKey(seed),
            jnp.asarray(fill),
            jnp.asarray(seen),
            jnp.asarray(free),
        )
        each = self.run.get_samples(group_by_chain=True)
        # a spread that the model doesn't use only follows its prior
        used = [each["centre"], each["spread"][..., free > 0]]
        rhat = max(float(np.max(split_gelman_rubin(np.asarray(q)))) for q in used)
        if rhat > CONFIG["rhat"]:
            raise ValueError(f"the chains of {name} don't agree: R-hat {rhat:.2f}")
        s = {k: np.asarray(v) for k, v in self.run.get_samples().items()}
        failed = int(self.run.get_extra_fields()["diverging"].sum())
        return Drawn(s["centre"], s["spread"] * free, s["v"], failed, rhat)


def in_two(samplers, y, near, seed):
    """The stations as two groups, those of `near` and the others, each with its sampler: the draws of all stations, and those of each group."""
    parts = [
        s(y[k], "pooled", seed) for s, k in zip(samplers, (near, ~near), strict=True)
    ]
    v = np.empty((len(parts[0].v), len(y), 3))
    v[:, near], v[:, ~near] = (q.v for q in parts)
    return v, parts
