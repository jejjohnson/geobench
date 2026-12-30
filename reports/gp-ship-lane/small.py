"""The descent against the factor, on the 10,000 readings that gave the settings. About five minutes.

    python reports/gp-ship-lane/small.py

Writes `fits/small.json`: how far the map and the spread of 64 samples are from the exact ones after some passes, the
same map for other numbers of rows in a step, and the largest and smallest eigenvalue of A.
"""

import json
import time

import gaussx_linalg as gl
import jax.numpy as jnp
import jax.random as jr
import model
import numpy as np
import solve
from scipy.linalg import cho_factor, cho_solve, eigvalsh

from geobench.tutorials.runs import rms


if __name__ == "__main__":
    out = {}
    for which in model.SETTINGS:
        theta = solve.settings(which)
        seen = model.some(model.load()[0])
        x, y = jnp.asarray(seen.x, jnp.float32), jnp.asarray(seen.y, jnp.float32)
        places = jnp.asarray(solve.grid(), jnp.float32)
        f0, y0 = solve.draws(theta, x, places, solve.SAMPLES, jr.key(solve.SEED_DRAWS))
        right = jnp.concatenate([y[None], y - y0])
        A = np.asarray(model.kernel(theta, x, x), float)
        A[np.diag_indices(len(y))] += theta["noise"] ** 2
        factor = cho_factor(A, lower=True)
        beside = np.asarray(model.month(theta, places, x), float)
        exact = beside @ cho_solve(factor, np.asarray(right, float).T)
        # the exact error bar of the map
        bar = np.sqrt(
            theta["size"] ** 2
            - np.einsum("pn,np->p", beside, cho_solve(factor, beside.T))
        )
        spread = (exact[:, 1:] + np.asarray(f0).T).std(1, ddof=1)
        ends = (
            [float(eigvalsh(A, subset_by_index=[i, i])[0]) for i in (0, len(y) - 1)]
            if which == "month"
            else None
        )

        def off(rows, passes, right, theta=theta, x=x, beside=beside):
            solver = gl.StochasticDualDescentSolver(
                jr.key(solve.SEED_ROWS), passes=passes, batch_size=rows, throw=False
            )
            begin = time.perf_counter()
            v = np.asarray(
                gl.solve_rows(model.system(theta, x), right, solver=solver), float
            )
            return beside @ v.T, time.perf_counter() - begin

        one = dict(
            bar=rms(bar), sampled_bar=rms(spread), eigenvalues=ends, passes={}, rows={}
        )
        for passes in (1, 5, 30):
            said, _ = off(solve.ROWS, passes, right)
            near = (said[:, 1:] + np.asarray(f0).T).std(1, ddof=1)
            one["passes"][passes] = dict(
                map=rms(said[:, 0] - exact[:, 0]), spread=rms(near - spread)
            )
            print(
                which,
                passes,
                one["passes"][passes],
                "bar",
                one["bar"],
                one["sampled_bar"],
                ends,
                flush=True,
            )
        if which == "month":
            for rows in (32, 128, 512, 2048):
                said, took = off(rows, 5, y[None])
                one["rows"][rows] = dict(
                    map=rms(said[:, 0] - exact[:, 0]), seconds=took
                )
                print(rows, one["rows"][rows], flush=True)
        out[which] = one
    (solve.FITS / "small.json").write_text(json.dumps(out, indent=1) + "\n")
