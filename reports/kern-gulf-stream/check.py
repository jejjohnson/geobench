"""The four ways against each other, against textbook formulas, and straight lines as a kernel. `python check.py`"""

import numpy as np
from model import (
    ELL,
    NOISE,
    SIZE,
    bumps,
    features,
    kernel,
    penalty,
    readings,
    record,
    similarity,
    spread,
)


if __name__ == "__main__":
    x, t = record()
    X, y = readings(x, t)
    assert len(x) == 2221 and len(X) == 19
    new = np.linspace(0, X[-1], 500)
    first, alpha = similarity(X, y, new)
    assert abs(features(X, y, new, 10) - first).max() < 1e-12
    curve, misfit, price = penalty(X, y, new)
    assert abs(curve - first).max() < 1e-12
    # the same smallest value: the price is αᵀKα, and what the readings miss is σ²α
    assert np.isclose(price, alpha @ kernel(X, X) @ alpha) and np.isclose(
        misfit, (NOISE**4 * alpha**2).mean()
    )
    P = bumps(X, 10, X[-1])
    assert np.allclose(P @ P.T, kernel(X, X), atol=1e-12)
    # conditioning a joint Gaussian by its precision gives the same mean and spread
    place = np.array([437.0])
    every = np.r_[place, X]
    L = np.linalg.inv(
        kernel(every, every) + np.diag(np.r_[0, np.full(len(X), NOISE**2)])
    )
    assert np.isclose(1 / np.sqrt(L[0, 0]), spread(X, place)[0]) and np.isclose(
        -L[0, 1:] @ (y - y.mean()) / L[0, 0], similarity(X, y, place)[0][0]
    )
    # straight lines between readings: the kernel min(x, x'), whose penalty is the squared slope
    far = 1e5
    brown = lambda a, b: np.minimum(np.asarray(a)[:, None], b) + far
    lines = brown(new, X) @ np.linalg.solve(brown(X, X), y)
    assert abs(lines - np.interp(new, X, y)).max() < 0.02
    assert ELL == 40 and SIZE == 4
    print("fine")
