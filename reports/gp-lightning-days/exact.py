"""The evidence along the size of the weather: Laplace's, EP's, and the true one by a particle filter.

    pixi run dvc repro reports/gp-lightning-days/dvc.yaml:exact

A particle filter needs the season as known numbers. So at each size the memory and the season come from EP's own fit,
and all three numbers are for the weather alone, with that season as its mean.
"""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import pyrox_ssm as ps
import scipy.optimize as so
from model import HERE, LAPLACE, SEED, at_the_pads, ep, fit, record, season

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


y, seen = (jnp.asarray(v) for v in at_the_pads(record()))
times = jnp.arange(len(y), dtype=float)
SIZES = CONFIG["sizes"]
PARTICLES, RUNS = CONFIG["particles"], CONFIG["runs"]


@jax.jit
def particles(key, theta, mean):
    """log p(y | theta) with a bootstrap filter: 20,000 stories of the weather, thinned out by each day's yes or no."""
    sde = ps.MaternSDE(jnp.exp(2 * theta[0]), jnp.exp(theta[1]), order=1)
    A, Q = sde.discretise(jnp.asarray(1.0))
    L = jnp.linalg.cholesky(Q + 1e-12 * jnp.eye(2))
    a, b = jax.random.split(key)
    x = (
        jax.random.normal(a, (PARTICLES, 2))
        @ jnp.linalg.cholesky(sde.initial_covariance()).T
    )

    def one_day(x, today):
        k, mean, y, seen = today
        pick, move = jax.random.split(k)
        log_w = jnp.where(seen, jax.nn.log_sigmoid((2 * y - 1) * (mean + x[:, 0])), 0.0)
        top = log_w.max()
        w = jnp.exp(log_w - top)
        ladder = jnp.cumsum(w)
        steps = (
            (jnp.arange(PARTICLES) + jax.random.uniform(pick)) / PARTICLES * ladder[-1]
        )
        x = x[jnp.minimum(jnp.searchsorted(ladder, steps), PARTICLES - 1)]
        return x @ A.T + jax.random.normal(move, x.shape) @ L.T, top + jnp.log(w.mean())

    return jax.lax.scan(one_day, x, (jax.random.split(b, len(y)), mean, y, seen))[
        1
    ].sum()


if __name__ == "__main__":
    free = jax.jit(lambda theta: fit(theta, times, y, seen, ep()))
    free_laplace = jax.jit(lambda theta: fit(theta, times, y, seen, LAPLACE))
    fixed = {
        k: jax.jit(
            lambda theta, beta, how=how: (
                lambda r: (r.log_marginal_approx, r.converged)
            )(fit(theta, times, y, seen, how, beta))
        )
        for k, how in dict(ep=ep(), ep60=ep(order=60), laplace=LAPLACE).items()
    }
    rows, memory = [], 1.1
    for size in SIZES:

        def cost(q, size=size):
            r = free(jnp.array([np.log(size), q]))
            return -float(r.log_marginal_approx) if r.converged else 1e6

        memory = float(
            so.minimize_scalar(
                cost, bracket=(memory - 0.1, memory), options=dict(xtol=0.02)
            ).x
        )
        theta = jnp.array([np.log(size), memory])
        whole = free(theta)
        beta = jnp.linalg.lstsq(season(times), whole.q_mean)[0]
        t = time.perf_counter()
        runs = np.array(
            [
                float(particles(k, theta, season(times) @ beta))
                for k in jax.random.split(jax.random.key(SEED), RUNS)
            ]
        )
        row = dict(
            size=size,
            memory=float(np.exp(memory)),
            exact=float(np.logaddexp.reduce(runs) - np.log(RUNS)),
            error=float(runs.std(ddof=1) / np.sqrt(RUNS)),
            seconds=time.perf_counter() - t,
        )
        row |= dict(
            ep_season=float(whole.log_marginal_approx),
            laplace_season=float(free_laplace(theta).log_marginal_approx),
        )
        for k, go in fixed.items():
            value, settled = go(theta, beta)
            assert bool(settled), (size, k)
            row[k] = float(value)
        rows.append(row)
        print({k: round(v, 3) for k, v in row.items()}, flush=True)
    (HERE / "fits/exact.json").write_text(json.dumps(rows, indent=1) + "\n")
