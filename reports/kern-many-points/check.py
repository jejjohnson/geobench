"""The distances, the neighbours and the guess against their definitions. `python check.py`"""

import json

import numpy as np
from geobench.tutorials.kernels import matern
from points import (
    EARTH,
    HERE,
    by_angle,
    expanded,
    guess,
    in_batches,
    neighbours,
    readings,
    subtracted,
)
from oceans import great_circle


if __name__ == "__main__":
    places, X, y, satellite, _ = readings()
    said = json.loads((HERE / "fits/points.json").read_text())
    assert len(X) == said["readings"] and np.allclose(np.linalg.norm(X, axis=1), EARTH)
    a, b = X[:50], X[50:100]
    assert np.allclose(expanded(a, b), subtracted(a, b), rtol=1e-6)
    assert np.allclose(
        by_angle(a, b), np.diag(great_circle(places[:50], places[50:100])), rtol=1e-5
    )
    # the tree and the batches find the same neighbours as a full table
    some, new = X[::40], X[5::4000]
    d = np.sqrt(((new[:, None] - some[None]) ** 2).sum(-1))
    near, i = neighbours(some, new, 7)
    assert np.allclose(np.sort(d, 1)[:, :7], near) and np.array_equal(
        in_batches(some, new, 7), i
    )
    # with all readings as neighbours it is the full Gaussian process
    A, z = X[::700], y[::700]
    K = matern(np.sqrt(((A[:, None] - A[None]) ** 2).sum(-1)), 300) + 0.01 * np.eye(
        len(A)
    )
    full = matern(
        np.sqrt(((new[:, None] - A[None]) ** 2).sum(-1)), 300
    ) @ np.linalg.solve(K, z)
    assert np.allclose(guess(A, z, new, len(A), 300, 0.01), full)
    print("fine", len(X), "readings,", len(np.unique(satellite)), "satellites")
