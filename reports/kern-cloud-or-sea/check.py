"""The formulas against slow versions of themselves. `python check.py`"""

import numpy as np
from sky import hinge, labels, line, pixels, rbf, scores


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X, y, new = rng.normal(size=(80, 3)), rng.integers(0, 3, 80), rng.normal(size=(9, 3))
    K, Y = rbf(X, X, 1.0), labels(y)
    assert (Y.sum(1) == -1).all() and (Y.argmax(1) == y).all()
    a, _ = hinge(K, Y, 0.5)

    def cost(a, t):
        return np.sum(np.maximum(0, 1 - t * (K @ a)) ** 2) + 0.5 * a @ K @ a

    # nothing near the answer is cheaper, and a row that is right by more than one has no weight
    for c in range(3):
        best = cost(a[:, c], Y[:, c])
        assert all(cost(a[:, c] + size * rng.normal(size=80), Y[:, c]) > best for size in (1e-1, 1e-2, 1e-3) for _ in range(50))
        lead = Y[:, c] * (K @ a[:, c])
        assert (a[lead > 1 + 1e-9, c] == 0).all() and (a[lead < 1 - 1e-9, c] != 0).all()
    # least squares is one regression for each class
    m, s = X.mean(0), X.std(0)
    A, B = (X - m) / s, (new - m) / s
    f, _ = scores(X, y, new, line, 0.7, "squares")
    assert np.allclose(f[:, 1], line(B, A) @ np.linalg.inv(line(A, A) + 0.7 * np.eye(80)) @ np.where(y == 1, 1, -1))
    d = pixels()
    assert np.isfinite(d["X"]).all() and (np.bincount(d["y"]) > 1000).all() and len(set(d["day"])) == 12
    print("fine")
