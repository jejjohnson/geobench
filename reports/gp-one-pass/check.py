"""The grid against dense algebra, and NUTS against the grid.

env PYTHONPATH=../../src uv run --project ../gp-ships-and-drifters --locked python check.py
"""

import json

import numpy as np
from model import HERE, MEAN, NOISE, SIZE, WIDTH, passes, predict, scores

from geobench.tutorials.kernels import matern


if __name__ == "__main__":
    one = json.loads((HERE / "fits/one.json").read_text())
    _, x, y, n = next(p for p in passes() if p[0] == one["cycle"])
    i, j, k = 40, 30, 10
    cov = lambda a, b: SIZE[i] ** 2 * matern(abs(a[:, None] - b), WIDTH[j]) + MEAN**2
    K = cov(x, x) + NOISE[k] ** 2 * np.eye(len(x))
    dense = lambda m: (
        -0.5
        * (
            y[:m] @ np.linalg.solve(K[:m, :m], y[:m])
            + np.linalg.slogdet(2 * np.pi * K[:m, :m])[1]
        )
    )
    assert abs(scores(x[:n], y[:n])[i, j, k] - dense(n)) < 1e-6
    # the forecast of the first hidden reading is a ratio of two evidences
    m, v = predict(x[:n], y[:n], x[n : n + 1], SIZE[i], WIDTH[j], NOISE[k])
    assert (
        abs(
            -0.5 * ((y[n] - m[0]) ** 2 / v[0] + np.log(2 * np.pi * v[0]))
            - (dense(n + 1) - dense(n))
        )
        < 1e-6
    )
    for prior in ("ours", "wide"):
        for name in ("size", "width", "noise"):
            off = np.log(np.array(one[prior]["nuts"][name]) / one[prior]["grid"][name])
            print(prior, name, "NUTS against the grid, %:", np.round(100 * off, 1))
            assert abs(off[1]) < 0.03
            assert abs(off).max() < 0.08
    print("all good")
