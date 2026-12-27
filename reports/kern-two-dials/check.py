"""The formulas against slow versions of themselves. `python check.py`"""

import numpy as np
from ridge import bell, both, guess, left_days, line, on_itself, rbf, rms


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, 4)), rng.normal(5, 2, 60)
    K = rbf(X, X, 1.5)
    table, _, _ = on_itself(K, y, [0.3])
    # each row really left out, with its own mean and the mean of the kernel taken out over the others
    miss = []
    for n in range(60):
        q = np.delete(np.arange(60), n)
        A, b = np.block([[K[np.ix_(q, q)] + 0.3 * np.eye(59), np.ones((59, 1))], [np.ones((1, 59)), np.zeros((1, 1))]]), np.r_[y[q], 0]
        s = np.linalg.solve(A, b)
        miss.append(y[n] - K[n, q] @ s[:-1] - s[-1])
    assert np.isclose(table[0, 1], rms(miss))
    H = np.eye(60) - 1 / 60
    assert np.isclose(table[0, 2], np.trace(H @ K @ H @ np.linalg.inv(H @ K @ H + 0.3 * np.eye(60))))
    # far away from everything the RBF says the mean, and the line goes on
    d = dict(X=np.r_[X, 100 * np.ones((1, 4))], y=np.r_[3 * X[:, 0], 300], day=np.r_[np.arange(60) % 3, 9])
    old, new = d["day"] < 9, d["day"] == 9
    assert np.isclose(guess(d, old, new, bell(2.0), 0.1)[0], d["y"][old].mean())
    assert abs(guess(d, old, new, line, 1e-6)[0] - 300) < 1 and abs(guess(d, old, new, both(2.0), 1e-6)[0] - 300) < 30
    # a day never sees its own readings
    d = dict(X=X, y=y.copy(), day=np.arange(60) % 4)
    first = left_days(d, bell(1.0), 0.1)
    d["y"][d["day"] == 0] += 100
    assert np.allclose(first[d["day"] == 0], left_days(d, bell(1.0), 0.1)[d["day"] == 0])
    # and only the known rows are learned from
    known = rng.random(60) < 0.5
    first = left_days(d, bell(1.0), 0.1, known)
    d["y"][~known] += 100
    assert np.allclose(first, left_days(d, bell(1.0), 0.1, known))
    print("fine")
