"""What a step costs: Newton's method against L-BFGS, for more and more transects of the fulmar. Run it on a quiet machine.

pixi run dvc repro reports/gp-winter-birds/dvc.yaml:cost
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize as so
from jax.scipy.linalg import cho_solve
from model import BIRD, BIRDS, HERE, Data, flat, height, one_step, prior, top

from geobench.tutorials.runs import median_seconds
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SIZES = CONFIG["sizes"]
CLOSE = CONFIG["close"]  # in f, the largest distance from the mode


def cruises(n):
    """The first `n` transects of the fulmar, one cruise after the other from January 1984 on."""
    with np.load(HERE / "data/transects.npz") as file:
        late = np.flatnonzero(file["cruise"] >= 8401)[:n]
        where = np.column_stack(
            [
                flat(file["lat"][late], file["lon"][late]),
                file["day"][late] - file["day"][late].min(),
            ]
        )
        return jax.tree.map(
            jnp.asarray, Data(where, file[BIRD][late].astype(float), file["area"][late])
        )


def clock(what, times=5):
    return median_seconds(what, fewest=times, at_least=0)


def quasi(down, onto, start, f, most=3000):
    """The gradients that L-BFGS needs until it is close to the mode, and stays there."""
    seen = []

    def both(v):
        value, slope = down(jnp.asarray(v))
        seen.append(float(abs(onto(jnp.asarray(v)) - f).max()))
        return float(value), np.asarray(slope)

    so.minimize(
        both,
        np.asarray(start),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=most, maxfun=most, ftol=0, gtol=1e-9, maxcor=10),
    )
    close = np.array(seen) < CLOSE
    return int(np.argmax(close)) + 1 if close.any() else 0


if __name__ == "__main__":
    p = jnp.asarray(
        next(
            r["p"]
            for r in json.loads((HERE / "fits/surveys.json").read_text())
            if r["cruise"] == 8401 and r["kind"] == BIRD
        )
    )
    rows = []
    for n in SIZES:
        data = cruises(n)
        K, mean, extra = prior(p, data.where), p[0], p[4]
        a, f, k, trials = top(BIRDS, K, mean, data, extra)
        L = jnp.linalg.cholesky(K)
        white = jax.jit(
            jax.value_and_grad(
                lambda v: (
                    -BIRDS.log(data.y, mean + L @ v, data.known, extra).sum()
                    + 0.5 * v @ v
                )
            )
        )
        plain = jax.jit(
            jax.value_and_grad(
                lambda u: (
                    -BIRDS.log(data.y, u, data.known, extra).sum()
                    + 0.5 * (u - mean) @ cho_solve((L, True), u - mean)
                )
            )
        )
        zero = jnp.zeros(n)
        one_height = jax.jit(lambda a, f: height(BIRDS, a, f, mean, data, extra))
        row = dict(
            n=n,
            newton=int(k),
            trials=int(trials),
            table=clock(lambda: prior(p, data.where).block_until_ready()),
            step=clock(
                lambda: one_step(BIRDS, K, mean, a, f, data, extra, 1.0, "true")[
                    1
                ].block_until_ready()
            ),
            trial=clock(lambda: one_height(a, f).block_until_ready(), 50),
            factor=clock(lambda: jnp.linalg.cholesky(K).block_until_ready()),
            gradient=clock(lambda: white(zero)[1].block_until_ready(), 20),
            white=quasi(white, lambda v: mean + L @ v, zero, f),
            plain=quasi(plain, lambda u: u, mean + zero, f) if n <= 1000 else None,
        )
        rows.append(row)
        print(row, flush=True)
    (HERE / "fits/cost.json").write_text(json.dumps(rows, indent=1))
