"""The rules for building kernels, and the predictions, against slower ways to compute them. `python check.py`"""

import numpy as np
from combine import CENTRE, MODELS, cruises, season, slow, swing, weather

from geobench.tutorials.kernels import GaussianProcess


if __name__ == "__main__":
    year, value, mine = cruises()
    x, y = year[mine] - CENTRE, value[mine]
    # functions drawn from two kernels: their sum, their product and a stretched one have the covariances of the rules
    t, rng = np.linspace(0, 1, 6), np.random.default_rng(0)
    A, B = season(t, t, 1.0, 0.8), slow(t, t, 1.0, 0.7) + weather(t, t, 0.5)
    f, g = (rng.multivariate_normal(np.zeros(6), K, 400_000) for K in (A, B))
    a = swing(t, 0.5)
    for draws, K in ((f + g, A + B), (f * g, A * B), (a * f, np.outer(a, a) * A)):
        assert abs(draws.T @ draws / len(draws) - K).max() < 0.03
    # a difference of two kernels is not a kernel
    assert np.linalg.eigvalsh(A - B).min() < -0.1
    # each model gives a valid matrix, and leaves each reading out as if it had never seen it
    for k, start in MODELS.values():
        kernel = lambda a, b, k=k, start=start: k(a, b, *start)
        assert np.linalg.eigvalsh(kernel(x, x)).min() > -1e-9
        fit = GaussianProcess(kernel, x, y, 0.5)
        for n in (0, 20, 42):
            guess, spread = GaussianProcess(
                kernel, np.delete(x, n), np.delete(y, n), 0.5
            )(x[[n]])
            assert np.isclose(y[n] - guess[0], fit.left_out[0][n]) and np.isclose(
                spread[0], fit.left_out[1][n]
            )
    print("fine")
