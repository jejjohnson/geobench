"""The evidence as a sum of predictions: each reading from the ones before it, averaged over many random orders."""

import json

import jax.numpy as jnp
import numpy as np
from clock import wave
from ice import HERE, readings
from model import covariance, fit
from scipy.linalg import solve_triangular

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
CLAIMED = read_settings(HERE / "clock.py")["claimed"]


def steps(A, y):
    """log p(y_n | y_1 … y_{n-1}) for each n, from one Cholesky factor."""
    L = np.linalg.cholesky(A)
    z = solve_triangular(L, y, lower=True)
    return -0.5 * z**2 - np.log(np.diag(L)) - 0.5 * np.log(2 * np.pi)


if __name__ == "__main__":
    t, y = readings()
    y = y - y.mean()
    settings = {k: fit("evidence", k, t, y)[0] for k in ("rough", "smooth")}
    rough, smooth = (
        np.asarray(covariance(k, s, jnp.asarray(t))) for k, s in settings.items()
    )
    H = wave(t, CLAIMED)
    models = {"smooth": smooth} | {
        f"clock {w:g}": rough + w**2 * H @ H.T for w in CONFIG["widths"]
    }
    rng, gains = (
        np.random.default_rng(CONFIG["seed"]),
        {k: np.zeros(len(t)) for k in models},
    )
    for _ in range(CONFIG["orders"]):
        o = rng.permutation(len(t))
        base = steps(rough[np.ix_(o, o)], y[o])
        for k, A in models.items():
            gains[k] += (steps(A[np.ix_(o, o)], y[o]) - base) / CONFIG["orders"]
    out = {k: np.cumsum(g).round(4).tolist() for k, g in gains.items()}
    print(
        {
            k: [round(v[n - 1], 2) for n in (10, 30, 100, 300, 1000)]
            for k, v in out.items()
        }
    )
    (HERE / "fits/chain.json").write_text(
        json.dumps(
            dict(
                gains=out,
                settings={
                    k: dict(
                        zip(("size", "reach", "noise"), np.exp(s).tolist(), strict=True)
                    )
                    for k, s in settings.items()
                },
            )
        )
    )
