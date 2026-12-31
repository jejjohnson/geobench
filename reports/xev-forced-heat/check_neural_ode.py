"""Checks of tutorial 11.1 against other ways to the same numbers. Run by hand, it takes about five minutes."""

import json
import timeit

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from fit_neural_ode import CONFIG as ASKED, truths
from node import LEVEL, SPAN, UNIT, Net, believed, clock, curves, follow, slope
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from rivals import record
from scipy.stats import genextreme
from weigh import HERE, PRIOR, posterior


fit = json.loads((HERE / "fits/neural_ode.json").read_text())
MADE = ASKED["made"]
y = jnp.asarray(record())
u = clock(SPAN)


def solve(net, keep=len(SPAN)):
    """`node.follow` with diffrax, as on the page."""
    path = diffrax.diffeqsolve(
        diffrax.ODETerm(lambda t, z, net: slope(net, z, t)),
        diffrax.Heun(),
        u[0],
        u[-1],
        u[1] - u[0],
        net.start,
        net,
        saveat=diffrax.SaveAt(ts=u),
        max_steps=len(SPAN),
        adjoint=diffrax.RecursiveCheckpointAdjoint(checkpoints=keep),
    )
    return LEVEL + UNIT * path.ys


# the loop of `node.follow` is what diffrax does, and a finer solver changes nothing that a figure shows
nets = jax.vmap(believed)(jax.random.split(jax.random.key(7), 200))
mine, theirs = jax.vmap(follow)(nets), jax.vmap(solve)(nets)
print("loop against diffrax", float(abs(mine - theirs).max()))
assert abs(mine - theirs).max() < 1e-3


def model(y):
    draw = lambda name, shape, by=1.0: (
        numpyro.sample(name, dist.Normal(0, 1).expand(shape).to_event(len(shape))) * by
    )
    many = len(fit["nets"][0][1])
    net = Net(
        draw("into", [many, 2]),
        draw("lean", [many]),
        draw("out", [many], many**-0.5),
        draw("push", []),
        draw("start", [], 2.0),
    )
    where = numpyro.deterministic("location", follow(net))
    s = numpyro.sample("scale", dist.HalfNormal(PRIOR["spread"]))
    xi = numpyro.sample("shape", dist.Normal(0, PRIOR["shape"]))
    law = GeneralizedExtremeValueDistribution(where[: len(y)], s, xi)
    numpyro.sample("y", law, obs=y)


many = len(fit["nets"][0][1])
zero = dict(into=jnp.zeros((many, 2)), lean=jnp.zeros(many), out=jnp.zeros(many))
zero |= dict(push=jnp.array(0.0), start=jnp.array(0.0), shape=jnp.array(0.01))


def chain(y):
    start = init_to_value(values=dict(zero, scale=y.std()))
    nuts = NUTS(model, init_strategy=start, target_accept_prob=0.95)
    run = MCMC(nuts, num_warmup=300, num_samples=900, progress_bar=False)
    run.run(jax.random.PRNGKey(0), y)
    return run.get_samples()


s = chain(y)
for year in (1950, 1985, 2025, 2050, 2075):
    i = year - int(SPAN[0])
    a = np.quantile(s["location"][:, i], [0.5, 0.05, 0.95])
    b = np.array(fit["fits"]["both"]["location"][i])
    print(year, "NUTS", a.round(2), "weighed", b.round(2))
    assert np.allclose(a, b, atol=0.15 if year <= 2025 else 0.6)
for name in ("scale", "shape"):
    a = np.quantile(s[name], [0.5, 0.05, 0.95])
    print(name, a.round(2), np.round(fit["fits"]["both"][name], 2))
    assert np.allclose(a, fit["fits"]["both"][name], atol=0.06)
# a network that only sees its state never turns round
runs = np.asarray(jax.vmap(lambda n: follow(n, "state"))(nets))
steps = np.diff(runs, axis=1)
assert not ((steps.max(1) > 1e-6) & (steps.min(1) < -1e-6)).any()
# the made-up records where the fewest curves carry the weight
_, spread, bend = MADE["law"]
pool = curves(jax.random.key(1), 2 ** MADE["log_curves"]["both"])
for name in ("wave", "bend"):
    where = truths(SPAN - float(SPAN[0]))[name]
    rng = np.random.default_rng(1)
    made = genextreme.rvs(-bend, loc=where[: len(y)], scale=spread, random_state=rng)
    said = posterior(jax.random.key(2), made, pool)
    drawn = chain(jnp.asarray(made))["location"]
    for year in (2025, 2050):
        i = year - int(SPAN[0])
        a = np.quantile(drawn[:, i], [0.5, 0.05, 0.95])
        b = np.quantile(np.asarray(pool[said.curve])[:, i], [0.5, 0.05, 0.95])
        print(
            name,
            year,
            "truth",
            where[i].round(2),
            "NUTS",
            a.round(2),
            "weighed",
            b.round(2),
            "worth",
            round(said.worth),
        )
        assert np.allclose(a, b, atol=0.5)
# what the gradient costs with diffrax's default, and with every step kept
for keep in (None, len(SPAN)):
    way = jax.jit(jax.grad(lambda n: solve(n, keep).sum()))
    one = jax.tree.map(lambda v: v[0], nets)
    jax.block_until_ready(way(one))
    clock_time = (
        min(timeit.repeat(lambda: jax.block_until_ready(way(one)), number=20, repeat=5))
        / 20
    )
    print("gradient, steps kept:", keep, round(1e3 * clock_time, 2), "ms")
print("all good")
