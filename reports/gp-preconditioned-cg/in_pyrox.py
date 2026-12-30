"""The map, the score and its slopes with pyrox-gp and gaussx, as the page writes them. A measurement, run once.

    cd ../pyrox && PYTHONPATH=../geobench/src uv run --with pyyaml python ../geobench/reports/gp-preconditioned-cg/in_pyrox.py map 55456 4000

Needs an environment with pyrox-gp. The first argument is `map`, `score` or `slopes`, one a process, because the
memory is the peak of the process. Then the number of readings, and
how many of them prepare. Appends a row to `data/times.csv`; the seconds include the compilation.
"""

import json
import resource
import sys
import time

import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import pandas as pd
import pyrox_gp as px
from maps import DAYS, LAT, LON
from model import HERE, Settings, around, places, ships, trend

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)
TOLERANCE, PROBES, LANCZOS = CONFIG["tolerance"], CONFIG["probes"], CONFIG["lanczos"]


def passing(size, reach, memory):
    return kl.ActiveDims(kl.Matern(reach, size**2, nu=1.5), (0, 1, 2)) * kl.ActiveDims(
        kl.Matern(memory, nu=1.5), (3,)
    )


def covariance(size_s, far_s, size_w, far_w, long_w, size_d, far_d, long_d):
    rhythm = kl.ActiveDims(
        kl.Matern(far_s, size_s**2, nu=1.5), (0, 1, 2)
    ) * kl.ActiveDims(kl.Periodic(lengthscale=1.0, period=365.25), (3,))
    return rhythm + passing(size_w, far_w, long_w) + passing(size_d, far_d, long_d)


def prepare(kernel, noise, where, rank):
    """The preparation from the diagonal and `rank` columns of the kernel, without one full product."""
    table = kl.ImplicitKernelOperator(kernel, where)
    return gl.PartialCholeskyPreconditioner.from_operator(
        table,
        rank,
        shift=noise**2,
        diagonal=kernel.diag(where),
        column=lambda n: kernel(where, where[n][None])[:, 0],
    )


def score_of(settings, where, y, strategy):
    """The score. No slope goes through the preparation, because it sits in `strategy`, which comes from outside."""
    *shape, noise = settings
    return px.GPPrior(
        covariance(*shape), where, solver=strategy, matrix_free=True, jitter=0.0
    ).log_marginal(y, noise**2)


if __name__ == "__main__":
    what, count, rank = sys.argv[1], *(int(number) for number in sys.argv[2:4])
    s = Settings(
        **json.loads((HERE / "fits/settings.json").read_text())["both"]["settings"]
    )
    sea = ships()
    y, where = (
        jnp.asarray(around(sea, trend(sea))[:count]),
        jnp.asarray(sea.where[:count]),
    )
    atol = TOLERANCE * float(jnp.sqrt(jnp.mean(y**2)))
    start = time.perf_counter()
    solver = gl.CGSolver(rtol=0.0, atol=atol, max_steps=1000)
    ready = prepare(covariance(*s[:8]), s.noise, where, rank)
    strategy = gl.compose_solver(
        solver,
        preconditioner=ready,
        logdet=gl.SLQLogdet(
            num_probes=PROBES, lanczos_order=LANCZOS, seed=CONFIG["seed"]
        ),
    )
    print("prepared", round(time.perf_counter() - start, 1), flush=True)
    if what == "map":
        lon, lat = (part.ravel() for part in np.meshgrid(LON, LAT))
        grid = jnp.asarray(places(lon, lat, np.full(len(lon), DAYS["aug"])))
        prior = px.GPPrior(
            covariance(*s[:8]), where, solver=strategy, matrix_free=True, jitter=0.0
        )
        posterior = prior.condition(y, jnp.asarray(s.noise**2))
        jax.block_until_ready(posterior.cache.alpha)
        print("solved", round(time.perf_counter() - start, 1), flush=True)
        # in pieces, because the table between the map and the readings is large too
        out = jnp.concatenate(
            [
                posterior.predict_mean(grid[i : i + 500])
                for i in range(0, len(grid), 500)
            ]
        )
        value = float(out[(len(out) + len(LON)) // 2])  # one place of the map
    elif what == "score":
        value = float(score_of(jnp.array(s), where, y, strategy))
    else:
        value, slopes = jax.value_and_grad(score_of)(jnp.array(s), where, y, strategy)
        value = float(value)
        print("slopes", slopes)
    seconds = time.perf_counter() - start
    memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    row = pd.DataFrame(
        [
            dict(
                what=what,
                readings=len(y),
                rank=rank,
                seconds=round(seconds, 1),
                memory_gb=round(memory, 2),
                value=round(value, 3),
                threads=4,
            )
        ]
    )
    print(row.to_string(index=False))
    file = HERE / "data/times.csv"
    row.to_csv(file, mode="a", header=not file.exists(), index=False)
