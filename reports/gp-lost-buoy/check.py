"""Compare `model.py` with other ways to compute the same thing. Prints the largest differences.

pixi run python reports/gp-lost-buoy/check.py
"""

import numpy as np
from fit import score
from model import (
    NAMES,
    STEP,
    Seas,
    by_factor,
    covariance,
    draw,
    factor,
    forgetful,
    height,
    matern,
    squares,
    to_current,
    waves,
)


THETA = dict(size=15.0, reach=85.0, memory=6.4, noise=1.6)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.uniform([-300, -300, -5], [300, 300, 25], size=(200, 3))
    y = 15 * rng.normal(size=len(X))
    A, t = covariance(X, THETA), np.log([THETA[k] for k in NAMES])
    value, slope = score(t, X, y)
    dense = -0.5 * (
        y @ np.linalg.solve(A, y) + np.linalg.slogdet(A)[1] + len(y) * np.log(2 * np.pi)
    )
    by_hand = [
        (score(t + h, X, y)[0] - score(t - h, X, y)[0]) / 2e-4 for h in 1e-4 * np.eye(4)
    ]
    print(
        "score", abs(value / dense - 1), "its slopes", np.abs(slope / by_hand - 1).max()
    )
    assert abs(value / dense - 1) < 1e-9 and np.abs(slope / by_hand - 1).max() < 1e-5

    # the current of a sample, against differences of its height
    seas = draw(X, y, THETA, by_factor(factor(X, THETA)), 4, 256, 0)
    weights = seas.V * THETA["reach"] / (THETA["size"] ** 2 * 5 / 3)
    place, day, h = np.array([[30.0, -80.0]]), 4.3, 0.05

    def full(s, p):
        x = np.array([[*p, day]])
        return (
            height([part[s] for part in seas.seas], x)
            + matern(squares(x, X, THETA), THETA["size"]) @ weights[s]
        )[0]

    for s in range(4):
        slopes = [
            (full(s, place[0] + e) - full(s, place[0] - e)) / (2 * h)
            for e in h * np.eye(2)
        ]
        ours, other = (
            seas.current(place, day, np.array([s]))[0],
            to_current(np.array([slopes]), place[:, 1])[0],
        )
        print("current of a sample, km a day", ours.round(3), other.round(3))
        assert np.abs(ours - other).max() < 0.05

    # the spread of the waves, and of the current that forgets
    two = np.array([[0.0, 0.0, 0.0], [60.0, 20.0, 2.0]])
    many = np.stack([height(waves(THETA, 32, rng), two) for _ in range(20000)])
    print(
        "covariance of the waves over the kernel",
        (np.cov(many.T) / matern(squares(two, two, THETA), THETA["size"]))
        .round(3)
        .tolist(),
    )
    assert (
        np.abs(
            np.cov(many.T) / matern(squares(two, two, THETA), THETA["size"]) - 1
        ).max()
        < 0.06
    )
    rest = forgetful(12.0, 0.9, 2, 20000, rng)[..., 0]
    lag = round(0.5 / (STEP / 2))
    print(
        "the second current: size",
        rest[5].std().round(2),
        "correlation at half a day",
        np.corrcoef(rest[0], rest[lag])[0, 1].round(3),
        "should be",
        np.exp(-0.5 / 0.9).round(3),
    )
    assert (
        abs(rest[5].std() / 12 - 1) < 0.02
        and abs(np.corrcoef(rest[0], rest[lag])[0, 1] - np.exp(-0.5 / 0.9)) < 0.02
    )

    # a sea that is one slope: the buoy goes straight, at the speed of the balance
    still = Seas(THETA, X, np.zeros((1, len(X))))
    route = still.drift(
        [0.0, 0.0], 5, np.array([0]), np.ones((2 * round(5 / STEP) + 1, 1, 2))
    )
    assert np.allclose(route[0, -1], 5)
    # 1 cm per km to the east at 34° S: g / f = 1.203e5 s·m/s², so 1.2 m/s to the south
    assert np.allclose(
        to_current(np.array([[1.0, 0.0]]), np.array([0.0])), [[0, -103.9]], atol=0.1
    )
    print("all good")
