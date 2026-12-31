"""The fits against answers without any sampling: dense algebra, and the posterior of the settings on a grid.

env PYTHONPATH=../../src uv run --project ../gp-ships-and-drifters --locked python check.py
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from model import HERE, KNOWN, PRIOR, evidence, field, soil, walk


def covariance(size, memory, n):
    t = np.arange(n)
    return size**2 * np.exp(-abs(t[:, None] - t) / memory)


if __name__ == "__main__":
    said = json.loads((HERE / "fits/ways.json").read_text())
    y = soil()[0][10][0]
    seen, n = ~np.isnan(y), len(y)
    y0 = jnp.asarray(np.where(seen, y, 0.0))
    theta = dict(mean=30.0, size=7.0, memory=15.0, noise=KNOWN)

    # 1. the two fast scores against the dense one, with the missing days left out
    K = (covariance(7.0, 15.0, n) + KNOWN**2 * np.eye(n))[np.ix_(seen, seen)]
    r = y[seen] - 30.0
    dense = -0.5 * (r @ np.linalg.solve(K, r) + np.linalg.slogdet(2 * np.pi * K)[1])
    for score in (walk, evidence):
        assert abs(float(score(theta, y0, jnp.asarray(seen))) - dense) < 1e-6
    # 2. the record from white noise has exactly the covariance of the chain, ends included
    A = np.asarray(jax.jacobian(lambda u: field(theta, u))(jnp.zeros(2 * n - 2)))
    assert abs(A @ A.T - covariance(7.0, 15.0, n)).max() < 1e-9
    # 3. the posterior of size and memory on a grid, with the mean integrated by hand
    sizes, memories = np.geomspace(3, 60, 70), np.geomspace(2, 400, 90)
    p = np.empty((70, 90))
    for i, size in enumerate(sizes):
        for j, memory in enumerate(memories):
            L = np.linalg.cholesky(
                (
                    covariance(size, memory, n)
                    + PRIOR["mean"][1] ** 2
                    + KNOWN**2 * np.eye(n)
                )[np.ix_(seen, seen)]
            )
            p[i, j] = (
                -0.5 * (np.linalg.solve(L, r) ** 2).sum() - np.log(np.diag(L)).sum()
            )
            p[i, j] -= (
                0.5 * (np.log(size / PRIOR["size"][0]) / PRIOR["size"][1]) ** 2
                + 0.5 * (np.log(memory / PRIOR["memory"][0]) / PRIOR["memory"][1]) ** 2
            )
    p = np.exp(p - p.max())
    for name, at, w in (("size", sizes, p.sum(1)), ("memory", memories, p.sum(0))):
        low, middle, high = np.exp(
            np.interp(
                (0.05, 0.5, 0.95),
                np.cumsum(w) / w.sum() - 0.5 * w / w.sum(),
                np.log(at),
            )
        )
        print(
            name,
            "grid",
            np.round([low, middle, high], 2),
            {
                way: np.round(said[f"{way}_known"]["middle"][name], 2).tolist()
                for way in ("walk", "centred", "white")
            },
        )
        for way in ("walk", "centred", "white"):
            assert abs(np.log(said[f"{way}_known"]["middle"][name][1] / middle)) < 0.12
    jump = np.diff(y)
    print(
        "largest rise and fall in a day",
        np.nanmax(jump),
        np.nanmin(jump),
        "days that rise",
        np.mean(jump[~np.isnan(jump)] > 0),
    )
    print("all good")
