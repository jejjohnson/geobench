"""Kernels from features against the kernels that they should be. `python check.py`"""

import numpy as np
from basis import (
    SPLIT,
    Patterns,
    box_sines,
    fill,
    from_features,
    legendre,
    profiles,
    projection,
    rbf_spectrum,
    year_weights,
)

from geobench.tutorials.kernels import KERNELS, yearly_waves


if __name__ == "__main__":
    t, x = np.linspace(-2, 3, 60), np.linspace(-1, 1, 60)
    rbf = lambda a, b: KERNELS["rbf"](a, b, 0.2)
    # enough waves, sines or polynomials give the kernel that we want
    assert np.allclose(
        from_features(lambda s: yearly_waves(s, 20), year_weights(0.5, 20))(t, t),
        KERNELS["periodic"](t, t, 0.5),
    )
    assert np.allclose(
        from_features(
            lambda s: box_sines(s, 80, 2.0)[0],
            rbf_spectrum(box_sines(x, 80, 2.0)[1], 0.2),
        )(x, x),
        rbf(x, x),
    )
    assert np.allclose(
        from_features(lambda s: legendre(s, 40), projection(rbf, 40))(x, x), rbf(x, x)
    )
    # the polynomials have length one and right angles
    nodes, w = np.polynomial.legendre.leggauss(60)
    assert np.allclose(legendre(nodes, 20).T * w @ legendre(nodes, 20), np.eye(20))
    # turned features: the same kernel
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(rng.normal(size=(7, 7)))[0]
    F = yearly_waves(t, 3)
    assert np.allclose(F @ F.T, (F @ Q) @ (F @ Q).T)
    # all patterns and their noise give back the covariance of the profiles, and a profile that is seen whole is not changed
    z, year, value = profiles()
    old = value[year < SPLIT]
    P = Patterns(old)
    for R in range(1, 9):
        K, noise = P.kernel(R)
        assert (
            np.isclose(np.trace(K) + len(z) * noise**2, old.var(0).sum())
            and np.linalg.matrix_rank(K) == R
        )
    K = P.shape.T * P.variance @ P.shape
    assert np.allclose(K, np.cov(old.T, bias=True)) and np.allclose(
        fill(K, 1e-7, P.mean, range(10), old), old, atol=1e-3
    )
    print("fine")
