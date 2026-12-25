"""The formulas of `model.py`, `months.py` and `caches.py` against the dense ones, on 240 made-up readings of 80 floats."""

import numpy as np
from caches import cg_steps, preconditioner
from model import cached_variance, covariance, kernel, lanczos, on_sphere, score
from months import without_floats


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    theta = dict(size=30.0, reach=1500.0, noise=5.0, own=12.0)
    lat, lon = rng.uniform(-40, 60, 80), rng.uniform(150, 250, 80)
    name = np.repeat(np.arange(80), 3)
    where = on_sphere(
        lat[name] + rng.normal(size=240), lon[name] + rng.normal(size=240)
    )
    data = dict(name=name, where=where)
    A = covariance(data, theta)
    y = data["y"] = np.linalg.cholesky(A) @ rng.normal(size=240)

    value, slope = score(data, theta)
    dense = -0.5 * (
        y @ np.linalg.solve(A, y) + np.linalg.slogdet(A)[1] + 240 * np.log(2 * np.pi)
    )
    assert abs(value - dense) < 1e-9 * abs(dense)
    for i, setting in enumerate(theta):
        up, down = (
            score(data, theta | {setting: theta[setting] * np.exp(h)})[0]
            for h in (1e-4, -1e-4)
        )
        assert abs((up - down) / 2e-4 / slope[i] - 1) < 1e-5, setting

    # a float left out, by the block of the inverse and by really leaving it out
    miss, var = without_floats(
        np.linalg.inv(A), np.linalg.solve(A, y), name, theta["own"]
    )
    for i in range(0, 80, 9):
        S, R = name == i, name != i
        G = np.linalg.solve(A[np.ix_(R, R)], A[np.ix_(R, S)]).T
        assert abs((y[S] - G @ y[R]).mean() - miss[i]) < 1e-9
        assert (
            abs(
                (A[np.ix_(S, S)] - G @ A[np.ix_(R, S)]).mean()
                - theta["own"] ** 2
                - var[i]
            )
            < 1e-8
        )

    # the cached variance only goes down, never below the exact one, and all steps give the exact one
    cross = kernel(
        where, on_sphere(rng.uniform(-40, 60, 50), rng.uniform(150, 250, 50)), theta
    )
    exact = theta["size"] ** 2 - (cross * np.linalg.solve(A, cross)).sum(0)
    Q, T = lanczos(A, y, 200)
    assert np.abs(Q.T @ A @ Q - T).max() < 1e-9 * T.max()
    before = np.inf
    for J in (5, 20, 80, 200):
        variance, weights = cached_variance(Q[:, :J], T[:J, :J], cross, theta["size"])
        rest = A @ weights - cross
        assert (variance <= before + 1e-9).all() and (variance >= exact - 1e-9).all()
        assert np.allclose(
            variance - exact, (rest * np.linalg.solve(A, rest)).sum(0), atol=1e-8
        )
        assert (variance - exact <= (rest**2).sum(0) / theta["noise"] ** 2 + 1e-9).all()
        before = variance

    ready = preconditioner(
        A - theta["noise"] ** 2 * np.eye(240), theta["noise"] ** 2, 60
    )
    with_it, without_it = (
        cg_steps(A, y, ready)["1e-08"],
        cg_steps(A, y, lambda r: r)["1e-08"],
    )
    assert with_it < without_it
    print(
        "all good; steps of conjugate gradients with and without the preconditioner:",
        with_it,
        without_it,
    )
