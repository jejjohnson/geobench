"""Seconds on one core for error bars at every quarter degree of the map, from the factor, the Lanczos steps and the misses.

For the misses this is a lower bound: the pretend oceans on the map are not drawn here, since their cost depends on how.
"""

import json
from time import perf_counter

import numpy as np
from caches import RANK, preconditioner
from model import FIT_MONTH, HERE, covariance, kernel, lanczos, load, sea
from scipy.linalg import cho_solve, cholesky, solve_triangular

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


STEPS, MISSES, TOLERANCE, BATCH = (
    CONFIG["steps"],
    CONFIG["misses"],
    CONFIG["tolerance"],
    CONFIG["batch"],
)


def solve_all(A, B, ready):
    """Conjugate gradients for all columns of B at once, until every residual is below the tolerance."""
    X, R, Z = np.zeros_like(B), B.copy(), ready(B)
    Q, rz, steps = Z, (B * Z).sum(0), 0
    while (np.linalg.norm(R, axis=0) > TOLERANCE * np.linalg.norm(B, axis=0)).any():
        W = A @ Q
        a = rz / (Q * W).sum(0)
        X, R, steps = X + a * Q, R - a * W, steps + 1
        Z = ready(R)
        rz, old = (R * Z).sum(0), rz
        Q = Z + rz / old * Q
    return X, steps


def clock(f):
    start = perf_counter()
    out = f()
    return out, perf_counter() - start


if __name__ == "__main__":
    theta = json.loads((HERE / "fits/settings.json").read_text())["offset"]["settings"]
    data, (places, _) = load(FIT_MONTH), sea("fine")
    A, rng, size = (
        covariance(data, theta),
        np.random.default_rng(CONFIG["seed"]),
        theta["size"] ** 2,
    )
    parts = [places[i : i + BATCH] for i in range(0, len(places), BATCH)]

    L, factor_once = clock(lambda: cholesky(A, lower=True))

    def lanczos_cache():
        Q, T = lanczos(A, data["y"], STEPS)
        return solve_triangular(cholesky(T, lower=True), Q.T, lower=True).T

    W, lanczos_once = clock(lanczos_cache)
    pretend = L @ rng.normal(size=(len(A), MISSES))
    (V, steps), misses_once = clock(
        lambda: solve_all(
            A,
            pretend,
            preconditioner(
                A - theta["noise"] ** 2 * np.eye(len(A)), theta["noise"] ** 2, RANK
            ),
        )
    )
    v = cho_solve((L, True), data["y"])

    total = dict.fromkeys(
        ("covariances", "best guess", "factor", "lanczos", "misses"), 0.0
    )
    for part in parts:
        cross, seconds = clock(lambda part=part: kernel(data["where"], part, theta))
        total["covariances"] += seconds
        ways = {
            "best guess": lambda cross=cross: cross.T @ v,
            "factor": lambda cross=cross: (
                size - (solve_triangular(L, cross, lower=True) ** 2).sum(0)
            ),
            "lanczos": lambda cross=cross: size - ((W.T @ cross) ** 2).sum(0),
            "misses": lambda cross=cross: cross.T @ V,
        }
        for way, f in ways.items():
            total[way] += clock(f)[1]
    out = dict(
        places=len(places),
        once=dict(factor=factor_once, lanczos=lanczos_once, misses=misses_once),
        cg_steps=steps,
        every_place=total,
    )
    (HERE / "fits/times.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
