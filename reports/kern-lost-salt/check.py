"""The one-class model against what its optimum must fulfil, and cases with a known answer. `python check.py`"""

import numpy as np
from salt import found, loglikelihood, one_class, readings, scores, split

from geobench.tutorials.kernels import rbf


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(300, 2))
    K = rbf(Z, Z, 0.7)
    for share in (0.05, 0.1, 0.33):
        a, threshold = one_class(K, share)
        top, g = 1 / (share * 300), K @ a
        # the constraints, and the conditions of the optimum: outside at the limit, inside at zero
        assert np.isclose(a.sum(), 1) and a.min() >= 0 and a.max() <= top * (1 + 1e-9)
        assert (a[g < threshold - 1e-5] > top * (1 - 1e-9)).all() and (
            a[g > threshold + 1e-5] == 0
        ).all()
        # the planned share lies between the share outside and the share that holds the boundary
        assert (g < threshold - 1e-5).mean() <= share <= (a > 0).mean() + 1e-12
        # no other weights that keep the constraints do better
        for _ in range(50):
            b = np.minimum(rng.dirichlet(np.ones(300) * 5), top)
            b /= b.sum()
            assert b.max() > top or b @ K @ b >= a @ g - 1e-9
    # with every weight at its limit, the model is the density
    a, _ = one_class(K, 1.0)
    assert np.allclose(a, 1 / 300)
    # two samples at the same place get the same score, and a far one the highest one
    new = np.array([[0.0, 0.0], [0.0, 0.0], [9.0, 9.0]])
    for score in scores(Z, new, (0.7,), 0.05, 0.01).values():
        assert np.isclose(score[0], score[1]) and score[2] > score[0]
    # the density integrates to one
    s = np.linspace(-8, 8, 161)
    grid = np.stack(np.meshgrid(s, s), -1).reshape(-1, 2)
    assert np.isclose(
        (rbf(grid, Z, 0.7).mean(1) / (2 * np.pi * 0.49)).sum() * 0.01, 1, atol=1e-3
    )
    assert np.isclose(loglikelihood(Z[:1], Z[:1], 1.0), -np.log(2 * np.pi))
    assert (
        found(np.array([1.0, 2, 3, 4, 10, 0]), np.array([0, 0, 0, 0, 1, 1], bool), 0.25)
        == 0.5
    )
    # no float is in two parts, and we learn from good samples only
    d = readings("pacific_ocean")
    parts = split(d, rng)
    floats = [set(d["float"][rows]) for rows in parts]
    assert not (floats[0] & floats[1] or floats[0] & floats[2] or floats[1] & floats[2])
    assert not d["bad"][parts[0]].any() and not d["bad"][parts[1]].any()
    print("fine")
