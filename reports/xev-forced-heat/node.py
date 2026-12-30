"""A neural ODE for the location of a GEV: the slope of a year is what a small network says, and the location is what you get when you follow it."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIRST, LAST = CONFIG["years"]
UNTIL = CONFIG["until"]
SPAN = np.arange(FIRST, UNTIL + 1)
LEVEL, UNIT = CONFIG["level"], CONFIG["unit"]
KINDS = ("both", "clock", "state")  # what the slope may depend on


class Net(NamedTuple):
    """Everything that is learned. The state is z = (μ − level) / unit, and the time u is −1 in the first year and 1 in the last one."""

    into: jax.Array  # W (hidden, 2): of the state, and of the time
    lean: jax.Array  # b (hidden,)
    out: jax.Array  # a (hidden,)
    push: jax.Array  # c: a slope that is always there
    start: jax.Array  # z in the first year


def clock(years):
    return (jnp.asarray(years, float) - (FIRST + LAST) / 2) / ((LAST - FIRST) / 2)


def slope(net, z, u, kind="both"):
    """dz/du, what the network says."""
    x = jnp.stack([z * (kind != "clock"), u * (kind != "state")])
    return net.out @ jnp.tanh(net.into @ x + net.lean) + net.push


def follow(net, kind="both", years=SPAN):
    """The location of every year, °C: Heun's method, one step a year."""
    u = clock(years)
    h = u[1] - u[0]

    def step(z, u):
        a = slope(net, z, u, kind)
        b = slope(net, z + h * a, u + h, kind)
        z = z + 0.5 * h * (a + b)
        return z, z

    path = jax.lax.scan(step, net.start, u[:-1])[1]
    return LEVEL + UNIT * jnp.append(net.start, path)


def believed(key, hidden=CONFIG["hidden"], push=CONFIG["push"]):
    """One network from the prior."""
    a, b, c, d, e = jax.random.split(key, 5)
    return Net(
        jax.random.normal(a, (hidden, 2)),
        jax.random.normal(b, (hidden,)),
        push * jax.random.normal(c, (hidden,)) / hidden**0.5,
        push * jax.random.normal(d),
        CONFIG["start"] / UNIT * jax.random.normal(e),
    )


@partial(jax.jit, static_argnames=("many", "kind", "hidden"))
def curves(key, many, kind="both", hidden=CONFIG["hidden"], push=CONFIG["push"]):
    """Locations of many networks from the prior, °C: (curve, year)."""
    one = lambda k: follow(believed(k, hidden, push), kind).astype(jnp.float32)
    return jax.lax.map(one, jax.random.split(key, many), batch_size=4096)


def network(key, many, number, hidden=CONFIG["hidden"], push=CONFIG["push"]):
    """The network that drew a curve of `curves`."""
    return believed(jax.random.split(key, many)[number], hidden, push)
