"""Checks of tutorial 11.2 against other ways to the same numbers. Run by hand, it takes about a minute."""

import json

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from box import DELAYS, forcing, respond, shapes
from node import LEVEL
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import assemble_nonstationary_gev_fields
from rivals import CONFIG as RIVALS, record
from weigh import HERE, PRIOR


fit = json.loads((HERE / "fits/energy_balance.json").read_text())
table = forcing()
years, force = jnp.asarray(table.index.to_numpy(float)), jnp.asarray(table.total)
y = jnp.asarray(record("zaragoza"))


def solve(delay):
    """`box.respond` with diffrax, in small steps."""
    push = diffrax.LinearInterpolation(years, force)
    return diffrax.diffeqsolve(
        diffrax.ODETerm(lambda t, r, _: (push.evaluate(t) - r) / delay),
        diffrax.Tsit5(),
        years[0],
        years[-1],
        0.05,
        0.0,
        saveat=diffrax.SaveAt(ts=years),
        max_steps=20_000,
    ).ys


for delay in (1.0, 8.0, 50.0):
    off = float(abs(solve(delay) - respond(force, delay)).max())
    print("delay", delay, "formula against diffrax", off)
    assert off < 1e-3

# the delay as a number and not as one of 81, by NUTS
size = RIVALS["slope"] * (len(y) - 1) / 10


def model(y):
    log_delay = numpyro.sample("log_delay", dist.Uniform(0.0, jnp.log(DELAYS[-1])))
    r = respond(force, jnp.exp(log_delay))[-len(y) :]
    shape = (r - r.mean()) / (r[-1] - r[0])
    level = numpyro.sample("level", dist.Normal(LEVEL, RIVALS["reach"]))
    warming = numpyro.sample("warming", dist.Normal(0, size))
    scale = numpyro.sample("scale", dist.HalfNormal(PRIOR["spread"]))
    xi = numpyro.sample("shape", dist.Normal(0, PRIOR["shape"]))
    fields = assemble_nonstationary_gev_fields(
        level[None], warming[None], jnp.log(scale)[None], xi, shape
    )
    law = GeneralizedExtremeValueDistribution(*(v[:, 0] for v in fields))
    numpyro.sample("y", law, obs=y)


start = dict(log_delay=jnp.array(2.0), level=y.mean(), warming=jnp.array(0.0))
start |= dict(scale=y.std(), shape=jnp.array(0.01))
nuts = NUTS(model, init_strategy=init_to_value(values=start))
run = MCMC(nuts, num_warmup=1000, num_samples=6000, progress_bar=False)
run.run(jax.random.PRNGKey(0), y)
s = run.get_samples()
said = fit["place"]["even"]
for name, a in dict(
    delay=jnp.exp(s["log_delay"]), warming=s["warming"], scale=s["scale"], shape=s["shape"]
).items():
    a = np.quantile(np.asarray(a), [0.5, 0.05, 0.95])
    b = np.array(said[name])
    print(name, "NUTS", a.round(2), "weighed", b.round(2))
    assert np.allclose(a, b, rtol=0.2, atol=0.05)
# all shapes rise by one over the record, and are zero on average
shape = shapes(np.asarray(table.total), int(table.index[0]))[0]
assert np.allclose(shape[:, -1] - shape[:, 0], 1) and np.allclose(shape.mean(1), 0)
print("all good")
