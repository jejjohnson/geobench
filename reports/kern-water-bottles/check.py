"""The four verbs against slow, plain versions of themselves. `python check.py`"""

import numpy as np
from model import RIDGE, bottles, components, distance, kernel, slopes, solve


if __name__ == "__main__":
    d = bottles()
    assert (d["mine"].sum(), d["hidden"].sum(), d["later"].sum()) == (597, 610, 1054)
    X, y = d["X"][d["mine"]], d["nitrate"][d["mine"]]
    alpha = solve(X, y)
    # the slopes against small steps
    curve = lambda new: kernel(new, X) @ alpha
    some = X[::50]
    for k in (0, 1):
        step = 1e-5 * np.eye(2)[k]
        assert np.allclose(
            slopes(some, X, alpha)[:, k],
            (curve(some + step) - curve(some - step)) / 2e-5,
            atol=1e-4,
        )
    # the squared distance of two averages, from the definition
    A, B = d["X"][d["mine"]], d["X"][d["later"]]
    K = kernel(d["X"], d["X"])
    want = kernel(A, A).mean() + kernel(B, B).mean() - 2 * kernel(A, B).mean()
    use = d["mine"] | d["later"]
    assert np.isclose(
        distance(
            K[np.ix_(use, use)],
            d["station"][use] + 1e6 * d["later"][use],
            d["mine"][use],
        )[0],
        want,
    )
    # solving is decomposing, shrinking and putting together again (all three with the mean of the features taken out)
    values, U = components(X)
    H = np.eye(len(y)) - 1 / len(y)
    middle = H @ kernel(X, X) @ H
    fit = middle @ np.linalg.solve(
        middle + RIDGE * len(y) * np.eye(len(y)), y - y.mean()
    )
    assert np.allclose(
        fit,
        U @ (values / (values + RIDGE * len(y)) * (U.T @ (y - y.mean()))),
        atol=1e-6,
    )
    assert abs(U.mean(0)[:20]).max() < 1e-9
    print("fine")
