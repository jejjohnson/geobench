"""The kernel and its numbers against their definitions. `python check.py`"""

import json

import numpy as np
from waves import (
    HERE,
    difference,
    evidence,
    guess,
    hidden,
    likeness,
    line,
    pairs,
    readings,
)

from geobench.tutorials.runs import rms


if __name__ == "__main__":
    said = json.loads((HERE / "fits/difference.json").read_text())
    X, y, seen = readings()
    longitude, days, sea = line()
    D = difference(X, X)
    assert D.shape == (280, 280, 2) and np.array_equal(D, -D.transpose(1, 0, 2))
    settings = said["difference"]["settings"]
    size, noise, across, along, speed = settings
    # the tilt is a matrix: the kernel is the plain RBF of A x
    A = np.array([[1 / across, -speed / across], [0, 1 / along]])
    Z = X @ A.T
    K = np.exp(-0.5 * ((Z[:, None] - Z[None]) ** 2).sum(-1))
    assert (
        np.allclose(K, likeness(D, across, along, speed))
        and np.linalg.eigvalsh(K).min() > -1e-10
    )
    # the evidence is the density of a normal distribution
    C = size**2 * K + noise**2 * np.eye(len(y))
    z = y - y.mean()
    assert np.isclose(
        evidence(settings, X, y),
        -0.5 * (z @ np.linalg.solve(C, z) + np.linalg.slogdet(2 * np.pi * C)[1]),
    )
    fit = guess(settings, X, y, pairs(longitude, days)).reshape(sea.shape)
    assert np.isclose(rms((fit - sea)[hidden()]), said["difference"]["error"])
    print("fine", hidden().sum(), "hidden cells")
