"""Seconds for the exact answer and for each approximation, by number of readings. A measurement, run once.

    cd ../pyrox && PYTHONPATH=../geobench/src uv run --with pyyaml python ../geobench/reports/gp-three-approximations/time_ways.py

Needs an environment with JAX and gaussx. The places are drawn at random with the density of the real
tracks, so a longer list is a larger box. Writes `data/times.csv`; the best of three runs, compiled.
"""

import time
from pathlib import Path

import gaussx_infer as gi
import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pandas as pd

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).resolve().parent
SD, LENGTH, MEMORY, NOISE = (
    CONFIG["sd"],
    CONFIG["length"],
    CONFIG["memory"],
    CONFIG["noise"],
)
DENSITY = CONFIG["density"]  # readings per km² in ten days
SIZES = CONFIG["sizes"]
RANK, STEPS, NEAR, BUOYS = (
    CONFIG["rank"],
    CONFIG["steps"],
    CONFIG["near"],
    CONFIG["buoys"],
)


def kernel(one, two):
    a = (
        jnp.sqrt(((one[:, None, :2] - two[None, :, :2]) ** 2).sum(-1) + 1e-30)
        * 3**0.5
        / LENGTH
    )
    return (
        SD**2
        * (1 + a)
        * jnp.exp(-a - jnp.abs(one[:, None, 2] - two[None, :, 2]) / MEMORY)
    )


@jax.jit
def exact(x, y):
    """The score and the weights of the readings."""
    low = jnp.linalg.cholesky(kernel(x, x) + NOISE**2 * jnp.eye(len(y)))
    alpha = jax.scipy.linalg.cho_solve((low, True), y)
    return -0.5 * y @ alpha - jnp.log(jnp.diag(low)).sum(), alpha


@jax.jit
def solver(x, y):
    """The weights of the readings: prepare, then 28 steps. No score, and the table is never stored."""

    def product(v):
        return jax.lax.map(
            lambda place: kernel(place[None], x)[0] @ v, x, batch_size=256
        )

    k = lx.FunctionLinearOperator(
        product, jax.eval_shape(lambda: y), lx.positive_semidefinite_tag
    )
    ready = gl.PartialCholeskyPreconditioner.from_operator(
        k,
        rank=RANK,
        shift=NOISE**2,
        diagonal=jnp.full(len(y), SD**2),
        column=lambda i: kernel(x[i][None], x)[0],
    )

    def step(state, _):
        v, r, p, rz = state
        ap = product(p) + NOISE**2 * p
        a = rz / (p @ ap)
        v, r = v + a * p, r - a * ap
        z = ready(r)
        return (v, r, z + (r @ z) / rz * p, r @ z), None

    z = ready(y)
    return jax.lax.scan(step, (jnp.zeros_like(y), y, z, y @ z), length=STEPS)[0][0]


@jax.jit
def neighbours(x, y):
    """The score of the model in which a reading listens to 12 others, found by comparing all with all."""

    def one(i):
        related = jnp.where(jnp.arange(len(y)) < i, kernel(x[i][None], x)[0], -1.0)
        closest, near = jax.lax.top_k(related, NEAR)
        known = closest >= 0
        c = kernel(x[near], x[near]) * known[:, None] * known[None] + jnp.diag(
            jnp.where(known, NOISE**2, 1.0)
        )
        w = jnp.linalg.solve(c, closest * known)
        s = SD**2 - w @ (closest * known) + NOISE**2
        return -0.5 * ((y[i] - w @ y[near]) ** 2 / s + jnp.log(2 * jnp.pi * s))

    return jax.lax.map(one, jnp.arange(len(y)), batch_size=256).sum()


@jax.jit
def buoys(x, y):
    """The bound from 400 buoys, at readings already chosen."""
    z = x[:BUOYS]
    return gi.collapsed_elbo(
        y, jnp.full(len(y), SD**2), kernel(x, z), kernel(z, z), NOISE**2
    )


if __name__ == "__main__":
    rows = []
    for n in SIZES:
        side = (n / DENSITY) ** 0.5
        x = jr.uniform(jr.key(CONFIG["seed_places"]), (n, 3)) * jnp.array(
            [side, side, 9.9]
        )
        y = SD * jr.normal(jr.key(CONFIG["seed_readings"]), (n,))
        for way in (exact, solver, neighbours, buoys):
            jax.block_until_ready(way(x, y))
            spent = []
            for _ in range(3):
                start = time.perf_counter()
                jax.block_until_ready(way(x, y))
                spent.append(time.perf_counter() - start)
            rows.append((way.__name__, n, min(spent)))
            print(*rows[-1], flush=True)
    pd.DataFrame(rows, columns=["way", "readings", "seconds"]).to_csv(
        HERE / "data/times.csv", index=False, float_format="%.6f"
    )
