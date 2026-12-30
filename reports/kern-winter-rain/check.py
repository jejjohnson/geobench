"""The formulas against slow versions of themselves. `python check.py`"""

import numpy as np
from model import dual, forecast, left_out, middle, primal

from geobench.tutorials.runs import rms


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(30, 80)), rng.normal(5, 2, 30)
    mean, K = X.mean(0), X @ X.T
    assert np.allclose(middle(K), (X - mean) @ (X - mean).T)
    new = rng.normal(size=(4, 80))
    assert np.allclose(middle(K, new @ X.T), (new - mean) @ (X - mean).T)
    w, a = primal(X - mean, y - y.mean(), 3.0), dual(middle(K), y - y.mean(), 3.0)
    assert np.allclose(w, (X - mean).T @ a)
    assert np.allclose(a, (y - y.mean() - (X - mean) @ w) / 3.0)
    # each row really left out, with its own mean
    slow = []
    for n in range(30):
        q = np.delete(np.arange(30), n)
        m = X[q].mean(0)
        slow.append(
            y[n] - y[q].mean() - (X[n] - m) @ primal(X[q] - m, y[q] - y[q].mean(), 3.0)
        )
    assert np.allclose(left_out(K, y, [3.0])[0], slow)
    guess, ridge = forecast(K, y, new @ X.T)
    assert np.allclose(
        guess, y.mean() + (new - mean) @ primal(X - mean, y - y.mean(), ridge)
    )
    print("fine", rms(slow))
