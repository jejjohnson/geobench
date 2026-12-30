"""Checks of `model.py`: the batch against one plain GP at a time, and the group's weights.

PYTHONPATH=../../src uv run --project ../gp-ships-and-drifters --locked python check.py
"""

import jax
import numpy as np
from model import (
    GRID,
    LEVEL,
    NOISE,
    evidence,
    evidence_table,
    group,
    kernel,
    looks,
    pack,
    predict,
)


day, index = looks()
index = index[:: len(index) // 50]
seen = pack(day, index)
theta, at = GRID[len(GRID) // 2], np.arange(0.0, 365.0, 20.0)
batch = [
    np.asarray(a) for a in jax.vmap(predict, (None, 0, 0, 0, None))(theta, *seen, at)
]
scores = np.asarray(jax.vmap(evidence, (None, 0, 0, 0))(theta, *seen))
for p, row in enumerate(index):
    clear = np.isfinite(row)
    t, r = day[clear], row[clear] - LEVEL
    A = np.asarray(kernel(t, t, theta)) + NOISE**2 * np.eye(len(t))
    k = np.asarray(kernel(at, t, theta))
    assert (
        abs(
            scores[p]
            + 0.5 * (r @ np.linalg.solve(A, r) + np.linalg.slogdet(2 * np.pi * A)[1])
        )
        < 1e-8
    )
    assert abs(batch[0][p] - LEVEL - k @ np.linalg.solve(A, r)).max() < 1e-8
    assert (
        abs(
            batch[1][p]
            - np.asarray(kernel(at, at, theta)).diagonal()
            + (k * np.linalg.solve(A, k.T).T).sum(1)
        ).max()
        < 1e-8
    )
print("the batch agrees with", len(index), "single GPs")

# the group: 300 pixels drawn from two kinds, one with a size of 0.15 and a memory of 7 days, the other with 0.43 and 83 days
table = evidence_table(seen, 64)
assert abs(table[:, len(GRID) // 2] - scores).max() < 1e-8
rng = np.random.default_rng(0)
kinds, truth = np.array([62, 113]), rng.random(300) < 0.75
days = np.arange(0.0, 365.0, 9.0)
both = [
    np.linalg.cholesky(
        np.asarray(kernel(days, days, GRID[g])) + NOISE**2 * np.eye(len(days))
    )
    for g in kinds
]
drawn = np.stack(
    [LEVEL + both[int(one)] @ rng.standard_normal(len(days)) for one in truth]
)
share, weight = group(evidence_table(pack(days, drawn), 100))
near = lambda g: share[np.abs(GRID - GRID[g]).max(1) < 1.0].sum()
print(
    "shares of the two kinds",
    near(62),
    near(113),
    "drawn",
    1 - truth.mean(),
    truth.mean(),
)
assert (
    abs(near(113) - truth.mean()) < 0.1
    and abs(near(62) - 1 + truth.mean()) < 0.1
    and abs(share.sum() - 1) < 1e-12
    and np.allclose(weight.sum(1), 1)
)
print("all good")
