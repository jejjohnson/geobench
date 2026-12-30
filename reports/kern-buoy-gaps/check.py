"""Kernels from frequencies against the kernels that they should be. `python check.py`"""

import numpy as np
from spectrum import LONG, MODELS, clock, rough, windows


if __name__ == "__main__":
    t = np.arange(LONG) / 24
    # the integral of weight times cosine gives the kernel: a bump at 1 for an RBF times a cosine, a Cauchy law for a Matérn 1/2
    f = np.linspace(-400, 400, 400_001)
    df, m = f[1] - f[0], 0.5
    normal = np.exp(-0.5 * ((f - 1) * 2 * np.pi * m) ** 2) * np.sqrt(2 * np.pi) * m
    cauchy = 2 * m / (1 + (2 * np.pi * f * m) ** 2)
    for lag in (0.0, 0.3, 1.1):
        wave = np.cos(2 * np.pi * f * lag)
        assert np.isclose(
            (normal * wave).sum() * df,
            np.exp(-0.5 * (lag / m) ** 2) * np.cos(2 * np.pi * lag),
        )
        assert np.isclose((cauchy * wave).sum() * df, np.exp(-lag / m), atol=1e-3)
    # every kernel is valid, and moving all readings by six hours changes only the one that knows the hour
    for name, (k, start, *_) in MODELS.items():
        K = k(t, t, *start)
        assert np.allclose(K, K.T) and np.linalg.eigvalsh(K).min() > -1e-9
        assert np.allclose(K, k(t + 0.25, t + 0.25, *start)) == (name != "clock")
    # with the same size for both waves the hour is forgotten
    assert np.allclose(
        clock(t, t, 0.3, 0.3, 5.0, 16),
        rough(t, t, 0.3, 5.0) * np.cos(2 * np.pi * (t[:, None] - t)),
    )
    # no window is in both halves, and each starts at midnight
    learn, test = windows(range(2007, 2013)), windows(range(2013, 2017))
    assert max(h for h, _ in learn) + LONG <= min(h for h, _ in test) and all(
        h % 24 == 0 for h, _ in learn + test
    )
    print("fine")
