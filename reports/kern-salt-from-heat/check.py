"""The kernel for two outputs against what it should be. `python check.py`"""

import numpy as np
from output import MODELS, ZERO, kernel, stack

from geobench.tutorials.kernels import KERNELS


if __name__ == "__main__":
    X, o, y, hidden, _ = stack(600, 3)
    # every model is valid, and with one output it is the kernel in time
    for name, (start, build) in MODELS.items():
        K = kernel(build(**start), X, o, X, o)
        assert np.allclose(K, K.T) and np.linalg.eigvalsh(K).min() > -1e-9, name
    # both outputs at the same times: the matrix is a Kronecker product
    t = np.unique(X)[:20]
    B, C = np.array([[1.0, 0.9], [0.9, 1.2]]), np.zeros((2, 2))
    both, which = np.tile(t, 2), np.repeat([0, 1], len(t))
    inside = KERNELS["matern12"](t, t, 1.0)
    K = kernel((B, 1.0, ZERO, 1.0, C), both, which, both, which)
    assert np.allclose(K, np.kron(B, inside))
    # and then, without noise, the other output says nothing new
    rng = np.random.default_rng(0)
    values, new = rng.normal(size=2 * len(t)), np.array([0.123, 4.56])
    across = kernel((B, 1.0, ZERO, 1.0, C), new, np.ones(2, int), both, which)
    alone = KERNELS["matern12"](new, t, 1.0) @ np.linalg.solve(inside, values[len(t) :])
    assert np.allclose(across @ np.linalg.solve(K, values), alone)
    # coarse and fine: with the temperature of the same cruise the guess is rho times the temperature plus a fit of what is left
    q = dict(
        ell=1.2, noise_T=0.3, noise_S=0.05, size=1.0, a_rho=0.9, rest=0.2, ell_rest=0.5
    )
    parts, h = MODELS["fine"][1](**q), hidden
    times, T, seen = X[: len(h)], y[: len(h)], ~h
    guess = kernel(parts, times[h], np.ones(h.sum(), int), X, o) @ np.linalg.solve(
        kernel(parts, X, o, X, o), y
    )
    left = y[len(h) :] - 0.9 * T[seen]
    A = 0.2**2 * KERNELS["matern12"](times[seen], times[seen], 0.5) + 0.05**2 * np.eye(
        seen.sum()
    )
    two_steps = 0.9 * T[h] + 0.2**2 * KERNELS["matern12"](
        times[h], times[seen], 0.5
    ) @ np.linalg.solve(A, left)
    assert np.allclose(guess, two_steps)
    print("fine")
