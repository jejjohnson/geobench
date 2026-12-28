"""The scores against dense algebra, the group against a group that we made up, and the grid against NUTS.

env PYTHONPATH=../../src uv run --project ../gp-ships-and-drifters --locked python check.py
"""

import json

import numpy as np
from model import (
    AXES,
    HERE,
    MEAN,
    MEMORY,
    NOISE,
    SIZE,
    alone,
    buoys,
    group,
    predict,
    quantiles,
    record,
    scores,
    share,
)
from scipy.stats import multivariate_normal, norm

from geobench.tutorials.kernels import matern


def made_up(rng, centre, spread, members, t):
    """Records from the model itself, with settings from a known group."""
    out = []
    for size, memory, noise in np.exp(
        centre + spread * rng.standard_normal((members, 3))
    ):
        K = (
            size**2 * matern(abs(t[:, None] - t), memory)
            + MEAN[1] ** 2
            + noise**2 * np.eye(len(t))
        )
        out.append(MEAN[0] + np.linalg.cholesky(K) @ rng.standard_normal(len(t)))
    return out


if __name__ == "__main__":
    _, _, _, z = buoys()
    t, y = record(z[0], 0, 57)
    i, j, k = 15, 12, 10
    K = (
        SIZE[i] ** 2 * matern(abs(t[:, None] - t), MEMORY[j])
        + MEAN[1] ** 2
        + NOISE[k] ** 2 * np.eye(len(t))
    )
    dense = lambda n: multivariate_normal(np.full(n, MEAN[0]), K[:n, :n]).logpdf(y[:n])
    n = len(t) - 1
    assert abs(scores(t[:n], y[:n])[i, j, k] - dense(n)) < 1e-6
    # the forecast of one more reading is a ratio of two evidences
    m, v = predict(t[:n], y[:n], t[n:], SIZE[i], MEMORY[j], NOISE[k])
    assert abs(norm(m[0], np.sqrt(v[0])).logpdf(y[n]) - dense(n + 1) + dense(n)) < 1e-6
    # a group that we know: its centre comes back, and its spread roughly
    centre, spread = np.log([0.5, 14.0, 0.05]), np.array([0.3, 0.3, 0.3])
    t = 3.0 * np.arange(112)
    found = group(
        [scores(t, y) for y in made_up(np.random.default_rng(0), centre, spread, 24, t)]
    )
    print("centre, true and found:", np.exp(centre).round(3), np.exp(found[0]).round(3))
    print("spread, true and found:", spread, found[1].round(2))
    assert abs(found[0] - centre).max() < 3 * 0.3 / np.sqrt(24)
    assert abs(np.log(found[1] / spread)).max() < 0.5
    # the best group on the grid against NUTS, which averages over the group
    one = json.loads((HERE / "fits/one.json").read_text())
    for a, name in enumerate(AXES):
        grid, nuts = one["ways"]["group"][name], one["nuts"]["own"][0][name]
        print(name, "new buoy, grid and NUTS:", np.round(grid, 3), np.round(nuts, 3))
        assert max(grid[0], nuts[0]) < min(grid[2], nuts[2])
        assert abs(np.log(grid[1] / nuts[1])) < 0.15
        assert (
            one["nuts"]["centre"][a][0] < one["centre"][a] < one["nuts"]["centre"][a][2]
        )
    assert one["nuts"]["diverging"] == 0
    assert one["nuts"]["r_hat"] < 1.01
    # the prior alone gives back its own middle
    assert abs(np.log(quantiles(share(alone()))["memory"][1] / 36)) < 0.02
    print("all good")
