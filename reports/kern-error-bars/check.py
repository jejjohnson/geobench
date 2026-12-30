"""The formulas against slow versions of themselves. `python check.py`"""

import numpy as np
from bars import bell, evidences, line, process
from scipy.stats import multivariate_normal


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    A, B, z = rng.normal(size=(40, 4)), rng.normal(size=(7, 4)), rng.normal(size=40)
    for kernel in (bell(1.5), line):
        f, unknown, size, evidence = process(A, z, B, kernel, 0.3)
        K = size * kernel(A, A) + 0.3 * size * np.eye(40)
        k = size * kernel(B, A)
        assert np.allclose(f, k @ np.linalg.inv(K) @ z)
        assert np.allclose(
            unknown, np.diag(size * kernel(B, B) - k @ np.linalg.inv(K) @ k.T)
        )
        assert np.isclose(evidence, multivariate_normal.logpdf(z, np.zeros(40), K))
        # the best size has more evidence than its neighbours, and the table says the same
        assert all(
            process(A, z, B, kernel, 0.3, size * q)[3] < evidence for q in (0.9, 1.1)
        )
        table = evidences(kernel(A, A), z, [0.3])[0]
        assert np.allclose(table[:2], [evidence, size])
        fits = -20 * np.log(2 * np.pi * 0.3 * size) - 20
        assert np.isclose(fits - table[2], evidence)
    # the variance is a variance: draw functions, and see how far the guess is off
    X = np.r_[A[:15], B]
    K = bell(1.5)(X, X)
    F = np.linalg.cholesky(K + 1e-10 * np.eye(22)) @ rng.normal(size=(22, 20000))
    Y = F[:15] + 0.3**0.5 * rng.normal(size=(15, 20000))
    off = K[15:, :15] @ np.linalg.solve(K[:15, :15] + 0.3 * np.eye(15), Y) - F[15:]
    assert np.allclose(
        off.var(1), process(A[:15], Y[:, 0], B, bell(1.5), 0.3, 1.0)[1], rtol=0.05
    )
    print("fine")
