"""The numbers of tutorial 5.2 that need no measurement: air that is mixed must stay so."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from particles import save
from recipes import GROUND, move, recipe, release, stride
from tracerax.advect import Walls

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


@partial(jax.jit, static_argnames=("count", "walks", "drift"))
def stir(air, key, times, count, walks, drift):
    """Start with the same gas everywhere, and say where the particles are at some times.

    Every particle has steps of its own, short against the memory where it is, and waits
    at each time for the others."""
    keys = jax.random.split(key, 3)
    walls = Walls(bottom=GROUND, top=air.height)
    state = release(air, keys[0], count, 0.0)
    high = GROUND + (air.height - GROUND) * jax.random.uniform(keys[1], (count,))
    state = eqx.tree_at(lambda s: s.position, state, state.position.at[:, 2].set(high))
    state = eqx.tree_at(
        lambda s: s.velocity, state, air.at(high)[0] * jax.random.normal(keys[2], (count, 3))
    )
    calm = jnp.zeros((count, 3))

    def until(carry, end):
        def go(c):
            state, clock, k = c
            z = state.position[:, 2]
            step = jnp.clip(end - clock, 0.0, stride(air, z, walks))
            noise = jax.random.normal(jax.random.fold_in(keys[2], k + 1), (count, 3))
            return move(state, air, calm, step, noise, walks, drift, walls), clock + step, k + 1

        on = lambda c: (c[1] < end - 1e-3).any()
        carry = jax.lax.while_loop(on, go, carry)
        return carry, carry[0].position[:, 2]

    _, seen = jax.lax.scan(until, (state, jnp.zeros(count), 0), times)
    return seen


def shares(high, top):
    """The gas in each layer over what an even mixture has there."""
    edges = np.array(CONFIG["edges"])
    return np.array([np.histogram(z / top, edges)[0] for z in high]) / high.shape[1] / np.diff(edges)


PLANS = {
    "memory": ("law", False, True),
    "memory, blind": ("law", False, False),
    "walk": ("law", True, True),
    "walk, blind": ("law", True, False),
    "plumax": ("plumax", False, True),
    "flexpart": ("flexpart", False, True),
}


def plain(kind):
    rule = CONFIG["air"]
    schmidt = CONFIG["schmidt"] if kind == "law" else 1.0
    return recipe(kind, rule["star"], rule["inverse"], schmidt, rule["height"])


def one(name):
    """The shares of the layers at each time under one plan."""
    kind, walks, drift = PLANS[name]
    key = jax.random.PRNGKey(CONFIG["seed"] + list(PLANS).index(name))
    high = stir(plain(kind), key, jnp.asarray(CONFIG["times"][1:]), CONFIG["count"], walks, drift)
    return shares(np.asarray(high), CONFIG["air"]["height"])


if __name__ == "__main__":
    with ProcessPoolExecutor(CONFIG["workers"], mp_context=get_context("spawn")) as pool:
        runs = dict(zip(PLANS, pool.map(one, PLANS), strict=True))
    for name, seen in runs.items():
        print(name.ljust(16), np.round(seen[-1], 2))
    z = np.geomspace(GROUND, CONFIG["air"]["height"] * 0.99, 60)
    curves = {}
    for kind in ("plumax", "flexpart", "law"):
        size, memory = plain(kind).at(jnp.asarray(z))
        curves[kind] = dict(size=np.asarray(size)[:, 2], memory=np.asarray(memory)[:, 2])
    save("mixed", dict(z=z, curves=curves, edges=CONFIG["edges"], times=CONFIG["times"], runs=runs, count=CONFIG["count"]))
