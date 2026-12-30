"""When does it help to prepare? The race on 10,000 readings, for fields with a shorter reach. About two minutes.

    python reports/gp-ship-lane/reach.py

The noise is divided by the square root of 13.9, since there are 13.9 times fewer readings than in the month, and a
step has 32 rows, so that a pass has about as many steps as there. The readings are the real ones: a short reach is the
wrong model for them, but the equations are as hard as those of a sea with small features. Writes `fits/reach.json`:
how far the map at the readings is from the exact one (µmol/m², root mean square) after some passes.
"""

import json

import gaussx_linalg as gl
import jax.numpy as jnp
import jax.random as jr
import model
import numpy as np
import solve
from scipy.linalg import cho_factor, cho_solve

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


REACHES, PASSES, ROWS = CONFIG["reaches"], CONFIG["passes"], CONFIG["rows"]  # km

if __name__ == "__main__":
    everything = model.load()[0]
    seen = model.some(everything)
    theta = solve.settings("month")
    noise = theta["noise"] / np.sqrt(len(everything.y) / len(seen.y))
    x, y = jnp.asarray(seen.x, jnp.float32), jnp.asarray(seen.y, jnp.float32)
    out = []
    for reach in REACHES:
        here = theta | dict(reach=float(reach), noise=float(noise))
        K = np.asarray(model.kernel(here, x, x), float)
        A = K + noise**2 * np.eye(len(y))
        exact = K @ cho_solve(cho_factor(A, lower=True), seen.y)
        off = {"descent": [], "prepared": [], "plain": []}
        for passes in PASSES:
            solver = gl.StochasticDualDescentSolver(
                jr.key(solve.SEED_ROWS), passes=passes, batch_size=ROWS, throw=False
            )
            v = np.asarray(
                gl.solve_rows(model.system(here, x), y[None], solver=solver), float
            )[0]
            off["descent"].append(K @ v - exact)

        def report(names, step, v, missing, took, off=off, K=K, exact=exact):
            if step in PASSES:
                for k, name in enumerate(names):
                    off[name].append(K @ v[:, k] - exact)

        ready = {"prepared": solve.prepare(here, x, noise), "plain": lambda r: r}
        solve.gradients(lambda V, A=A: A @ V, seen.y, ready, report, steps=max(PASSES))
        row = dict(reach=reach, size=float(np.sqrt(np.mean(exact**2))), passes=PASSES)
        out.append(
            row
            | {
                name: [float(np.sqrt(np.mean(e**2))) for e in errors]
                for name, errors in off.items()
            }
        )
        print({k: np.round(v, 3).tolist() for k, v in out[-1].items()}, flush=True)
    (solve.FITS / "reach.json").write_text(json.dumps(out, indent=1) + "\n")
