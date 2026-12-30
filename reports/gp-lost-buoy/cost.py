"""One factor against one solve per draw, for 100 seas and the best map, into `fits/cost.json`. Run it alone."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context

import numpy as np
from model import (
    HERE,
    by_factor,
    data,
    factor,
    height,
    matern,
    readings,
    squares,
    waves,
)
from scipy.linalg import solve_triangular

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DRAWS, F, RANK, SEED = CONFIG["draws"], CONFIG["f"], CONFIG["rank"], CONFIG["seed"]
TOLERANCES = CONFIG["tolerances"]  # of the residual, against the right side
BLOCK = CONFIG["block"]


def times(X, V, theta):
    """A V, with the kernel computed again and never stored."""
    out = theta["noise"] ** 2 * V

    def rows(a):
        out[a : a + BLOCK] += (
            matern(squares(X[a : a + BLOCK], X, theta), theta["size"]) @ V
        )

    with ThreadPoolExecutor() as pool:  # one block a core
        list(pool.map(rows, range(0, len(X), BLOCK)))
    return out


def preconditioner(X, theta, rank):
    """A partial Cholesky factor of K with the largest pivots, and the product with (L Lᵀ + σ_ε² I)⁻¹."""
    left, L = np.full(len(X), theta["size"] ** 2), np.zeros((len(X), rank))
    for r in range(rank):
        i = int(np.argmax(left))
        column = (
            matern(squares(X[i : i + 1], X, theta), theta["size"])[0]
            - L[:, :r] @ L[i, :r]
        )
        L[:, r] = column / np.sqrt(column[i])
        left = np.maximum(left - L[:, r] ** 2, 0)
    s2 = theta["noise"] ** 2
    small = np.linalg.cholesky(s2 * np.eye(rank) + L.T @ L)
    half = solve_triangular(small, L.T, lower=True)
    return lambda R: (R - half.T @ (half @ R)) / s2


def gradients(X, B, theta, solve):
    """Conjugate gradients for all right sides at once. For each tolerance: the products, the seconds, the weights."""
    start, found = time.perf_counter(), []
    V, R, size = np.zeros_like(B), B.copy(), np.linalg.norm(B, axis=0)
    Z = solve(R)
    S, rz, steps = Z.copy(), (R * Z).sum(axis=0), 0
    while len(found) < len(TOLERANCES):
        Q = times(X, S, theta)
        step = rz / (S * Q).sum(axis=0)
        V += step * S
        R -= step * Q
        Z = solve(R)
        new = (R * Z).sum(axis=0)
        S, rz, steps = Z + new / rz * S, new, steps + 1
        if (np.linalg.norm(R, axis=0) <= TOLERANCES[len(found)] * size).all():
            found.append(
                (
                    dict(
                        tolerance=TOLERANCES[len(found)],
                        products=steps,
                        seconds=time.perf_counter() - start,
                    ),
                    V.copy(),
                )
            )
            print(found[-1][0], flush=True)
    return found


def solver(X, B, theta, single):
    """The iterative way: the seconds, and the weights for each tolerance."""
    clock = time.perf_counter
    start = clock()
    solve = preconditioner(X, theta, RANK)
    out = dict(preconditioner=clock() - start)
    found = gradients(X, B, theta, solve)
    start = (
        clock()
    )  # every single reading: one product only, since a factor needs 16 GB
    times(single, np.ones((len(single), B.shape[1])), theta)
    return dict(out, single=dict(readings=len(single), product=clock() - start)), found


if __name__ == "__main__":
    theta = json.loads((HERE / "fits/settings.json").read_text())["settings"]
    X, y, _ = data(readings())
    rng, clock = np.random.default_rng(SEED), time.perf_counter
    start = clock()
    B = np.stack(
        [y]
        + [
            y
            - height(waves(theta, F, rng), X)
            - theta["noise"] * rng.normal(size=len(y))
            for _ in range(DRAWS)
        ],
        axis=1,
    )
    out = dict(
        readings=len(y),
        draws=DRAWS,
        cores=os.cpu_count(),
        rank=RANK,
        waves=clock() - start,
    )
    start = clock()
    L = factor(X, theta)
    out["factor"] = clock() - start
    exact = by_factor(L)(B)
    out["solves"] = clock() - start - out["factor"]
    del L
    # `times` gives a block of rows to each core, so there every core needs its own BLAS: a new process reads this
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    with get_context("spawn").Pool(1) as pool:
        more, found = pool.apply(solver, (X, B, theta, data(readings(in_a_row=1))[0]))
    out.update(more)
    P = np.random.default_rng(CONFIG["seed_main"]).uniform(
        [-650, -600, 0], [650, 600, 20], size=(500, 3)
    )
    K = matern(squares(P, X, theta), theta["size"])
    out["gradients"] = [
        dict(
            about,
            error_cm=float(np.abs(K @ (V - exact)).max()),
            typical_cm=float(np.sqrt(np.mean((K @ (V - exact)) ** 2))),
        )
        for about, V in found
    ]
    (HERE / "fits/cost.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
