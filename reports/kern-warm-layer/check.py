"""The maps of the input against slower ways to say the same. `python check.py`"""

import numpy as np
from maps import FITTED, HIDDEN, MAPS, YEAR, doublings, fading, kernel, readings

from geobench.tutorials.kernels import KERNELS


if __name__ == "__main__":
    x, y, mine = readings(FITTED)
    new, there, _ = readings(HIDDEN)
    assert (
        not set(FITTED) & set(HIDDEN)
        and len(x) == len(y)
        and x[mine, 0].max() < 2 <= x[~mine, 0].min()
    )
    P = np.concatenate([x[::9], new[::9]])
    rbf = lambda d, ell: np.exp(-0.5 * (d / ell) ** 2)
    lag, z = P[:, None, 0] - P[:, 0], P[:, 1]
    down, twice = z[:, None] - z, doublings(z)[:, None] - doublings(z)
    # one length is one radius, a length for each column is a product of two RBFs, and a circle is the periodic kernel
    assert np.allclose(
        kernel("one", 2.0, 60.0)(P, P), 4 * rbf(np.hypot(lag * YEAR, down), 60)
    )
    assert np.allclose(
        kernel("columns", 1.0, 0.2, 7.0)(P, P), rbf(lag, 0.2) * rbf(down, 7)
    )
    assert np.allclose(
        kernel("circle", 1.0, 1.6, 1.5)(P, P),
        KERNELS["periodic"](P[:, 0], P[:, 0], 1.6) * rbf(twice, 1.5),
    )
    # a tilt: the lag in time is counted from the day on which the same water should be warm at the other depth
    assert np.allclose(
        kernel("tilt", 1.0, 1.9, 2.0, 0.08)(P, P),
        np.exp(-2 * (np.sin(np.pi * (lag - 0.08 * twice)) / 1.9) ** 2) * rbf(twice, 2),
    )
    # no map can break a kernel
    for name, (_, start) in MAPS.items():
        assert np.linalg.eigvalsh(kernel(name, 1.0, *start)(P, P)).min() > -1e-10
    assert np.linalg.eigvalsh(fading(20, 4.5, 1.7, 0.08, 0.7, 1.8)(P, P)).min() > -1e-9
    print("fine")
