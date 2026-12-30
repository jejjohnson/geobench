"""Checks of tutorial 11.3 against other ways to the same numbers. Run by hand, it takes two or three minutes."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from box import DELAYS, respond
from fit_shared_ode import _later
from node import curves
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import assemble_nonstationary_gev_fields
from rivals import CONFIG as RIVALS
from scipy.special import logsumexp
from scipy.stats import genextreme
from stations import CONFIG as MODEL, FORCE, RECORD, main_ways, records
from weigh import HERE, PRIOR


WAYS = main_ways()
# the few shapes have the spread of other networks than those they were made of
runs = np.asarray(curves(jax.random.key(1), 5000))[:, :RECORD]
runs = runs - runs.mean(1, keepdims=True)
theirs, ours = np.cov(runs.T), np.asarray(WAYS.T @ WAYS)
print(
    "shapes",
    len(WAYS),
    "covariance off by",
    np.abs(theirs - ours).max(),
    "of",
    theirs.max(),
)
assert np.abs(theirs - ours).max() < 0.1 * theirs.max()
print(
    "the last year of a network's curve: mean",
    runs[:, -1].mean(),
    "spread",
    runs[:, -1].std(),
)
assert abs(runs[:, -1].mean()) < 0.1 * runs[:, -1].std()

# the joint score, with random pushes instead of a grid
rng = np.random.default_rng(0)
y, where = np.array([[39.0, 41.0, 38.0]]), np.array([[[38.0, 39.0, 37.5]]])
said = float(
    _later(
        y,
        np.ones((1, 3), bool),
        where,
        np.full((1, 1, 1), 1.5),
        np.full((1, 1, 1), -0.2),
        np.ones(1),
    )[0][0]
)
push = rng.normal(0, 1, (400_000, 1))
each = genextreme.logpdf(y, 0.2, loc=where[0] + push, scale=1.5).sum(1)
other = logsumexp(each) - np.log(len(each))
print("joint score", said, "with random pushes", other)
assert abs(said - other) < 0.01

# the same law written as a NumPyro distribution, with loadings that are not centred, from another key
tops, _ = records()
seen = np.isfinite(tops)
many = tops.shape[1]


def model(tops, seen):
    delay = jnp.exp(numpyro.sample("log_delay", dist.Uniform(0.0, jnp.log(DELAYS[-1]))))
    rise = numpyro.sample("rise", dist.Normal(0, RIVALS["slope"] * (RECORD - 1) / 10))
    r = respond(FORCE, delay)[-RECORD:]
    z = rise * (r - r.mean()) / (r[-1] - r[0])
    apart = numpyro.sample("apart", dist.HalfNormal(MODEL["apart"]))
    width = numpyro.sample("width", dist.Normal(*MODEL["width"]))
    wide = numpyro.sample("wide", dist.HalfNormal(MODEL["wide"]))
    shape = numpyro.sample("shape", dist.Normal(0, PRIOR["shape"]))
    size = numpyro.sample("size", dist.HalfNormal(MODEL["size"]))
    with numpyro.plate("station", many):
        level = numpyro.sample("level", dist.Normal(*MODEL["level"]))
        off = numpyro.sample("off", dist.Normal())
        thick = numpyro.sample("thick", dist.Normal())
    with numpyro.plate("year", RECORD):
        push = numpyro.sample("push", dist.Normal(0, size))
    loc, scale, xi = assemble_nonstationary_gev_fields(
        level, 1 + apart * off, width + wide * thick, shape, z
    )
    law = GeneralizedExtremeValueDistribution(loc + push[:, None], scale, xi)
    numpyro.sample("y", law.mask(seen), obs=jnp.where(seen, tops, loc + push[:, None]))


start = dict(log_delay=jnp.array(1.0), rise=jnp.array(1.0), apart=jnp.array(0.3))
start |= dict(
    width=jnp.array(0.6),
    wide=jnp.array(0.2),
    shape=jnp.array(-0.05),
    size=jnp.array(0.5),
)
start |= dict(level=jnp.nanmean(jnp.asarray(tops), 0), off=jnp.zeros(many) + 0.01)
start |= dict(thick=jnp.zeros(many) + 0.01, push=jnp.zeros(RECORD) + 1e-3)
nuts = NUTS(
    model,
    init_strategy=init_to_value(values=start),
    target_accept_prob=0.9,
    max_tree_depth=8,
)
run = MCMC(nuts, num_warmup=700, num_samples=4000, progress_bar=False)
run.run(
    jax.random.PRNGKey(7), jnp.asarray(np.where(seen, tops, 0.0)), jnp.asarray(seen)
)
s = run.get_samples()
box = json.loads((HERE / "fits/shared_ode.json").read_text())["fits"][0]
for name, a, room in (
    ("rise", s["rise"], 0.25),
    ("apart", s["apart"], 0.05),
    ("size", s["size"], 0.05),
    ("shape", s["shape"], 0.02),
    ("log delay", s["log_delay"], 0.5),
):
    a = np.quantile(np.asarray(a), [0.5, 0.05, 0.95])
    b = np.log(box["delay"]) if name == "log delay" else np.array(box[name])
    print(name, "here", a.round(2), "saved", b.round(2))
    assert np.allclose(a, b, atol=room)
print("all good")
