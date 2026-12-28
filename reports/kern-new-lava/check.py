"""The scores against cases with a known answer. `python check.py`"""

import numpy as np
from change import (
    choose,
    island,
    pair_score,
    predicted,
    ranked,
    real_or_shuffled,
    shuffled,
    simple,
    unexplained,
    whiten,
)

from geobench.tutorials.kernels import rbf


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # a shuffle leaves nothing in its place, and keeps the values
    order = shuffled(np.arange(1001))
    table = np.arange(1002)[:, None] * np.ones(5)
    assert np.ptp(shuffled(table), axis=1).max() == 0
    assert (order != np.arange(1001)).all() and np.array_equal(
        np.sort(order), np.arange(1001)
    )
    assert (
        ranked(np.array([3.0, 4, 1, 2]), np.array([1, 1, 0, 0], bool)) == 1
        and ranked(np.array([1.0, 4, 2, 3]), np.array([1, 1, 0, 0], bool)) == 0.5
    )
    # every y is the square of x, on both sides of zero: no line sees it, a kernel does
    x = rng.uniform(-2, 2, (1500, 1))
    y = x**2 + 0.05 * rng.normal(size=x.shape)
    learn, held, test = np.split(np.arange(1500), 3)
    X, Y = np.r_[x[test], x[test]], np.r_[y[test], y[shuffled(test)]]
    bad = np.arange(1000) >= 500
    plain = simple(x[learn], y[learn], X, Y)
    print({k: round(ranked(v, bad), 2) for k, v in plain.items()})
    assert (
        ranked(plain["line"], bad) < 0.7
        and abs(ranked(plain["after alone"], bad) - 0.5) < 0.01
    )
    for method in (predicted, pair_score, real_or_shuffled):
        chosen = choose(method, x[learn], y[learn], x[held], y[held])
        assert ranked(method(x[learn], y[learn], X, Y, *chosen), bad) > 0.9, method
    # the normal score of a pair is the log of a ratio of densities, up to a constant
    C = np.array([[2.0, 1.2], [1.2, 1.5]])
    z = rng.multivariate_normal([0, 0], C, 200_000)
    q = np.array([[1.0, -1.0], [0.5, 2.0]])
    ratio = (q @ np.linalg.inv(C) * q).sum(1) - q[:, 0] ** 2 / 2 - q[:, 1] ** 2 / 1.5
    assert np.allclose(
        simple(z[:, :1], z[:, 1:], q[:, :1], q[:, 1:])["normal pair"], ratio, atol=0.05
    )
    # what the data don't explain is nothing at a sample, and everything far away
    a = rng.normal(size=(50, 2))
    far = np.r_[a[:1], [[50.0, 50.0]]]
    assert np.allclose(
        unexplained(rbf(a, a, 1.0), rbf(far, a, 1.0), 1e-8), [0, 1], atol=1e-3
    )
    # whitened samples have mean 0, and no direction with more than variance 1
    w = whiten(z[:1000], z[:1000])
    assert np.allclose(w.mean(0), 0) and np.linalg.eigvalsh(np.cov(w.T)).max() < 1
    before, after, land, lava = island()
    assert (
        before.shape == after.shape == (*land.shape, 5)
        and (lava <= land).all()
        and 5 < lava.sum() * 0.04**2 < 12.5
    )
    # what "real or shuffled" says of the lava when it has learned without it (the page quotes these three numbers)
    x, y, new = before[land], after[land], lava[land]
    rng = np.random.default_rng(0)
    away = np.flatnonzero(~new)
    learn, real = (rng.choice(away, many, replace=False) for many in (1000, 4000))
    say = lambda X, Y: float(
        np.median(real_or_shuffled(x[learn], y[learn], X, Y, 1.5, 1.0))
    )
    print(
        "real",
        round(say(x[real], y[real]), 2),
        "shuffled",
        round(say(x[real], y[shuffled(real)]), 2),
        "lava",
        round(say(x[new], y[new]), 2),
    )
    print("fine")
