"""The families of q against dense algebra, on 600 readings and 40 inducing variables.

pixi run python reports/gp-sky-river/check.py
"""

import numpy as np
from model import (
    GUESS,
    SEED,
    Summary,
    averages,
    exact,
    inverse,
    kernel,
    lattice,
    places,
    read_week,
)
from scipy.spatial import cKDTree
from scipy.stats import multivariate_normal


if __name__ == "__main__":
    s, week = GUESS, read_week()
    # two readings of the same satellite are never at the same place: a copy would stay behind when a pass is hidden
    here = np.c_[week.where[:, :2], 60 * week.where[:, 2], 1e6 * week.satellite]
    assert cKDTree(here).query(here, 2)[0][:, 1].min() > 10
    rows = np.random.default_rng(SEED).choice(len(week.vapour), 600, replace=False)
    x, y = week.where[rows], week.vapour[rows] - week.vapour.mean()
    K = kernel(x, x, s)
    score = exact(x, y, s)[2]
    assert np.isclose(
        score, multivariate_normal(cov=K + s.noise**2 * np.eye(600)).logpdf(y)
    )
    centres, width = lattice([-3300, -2100, 0], [3300, 2100, 120], [1300, 1000, 60])
    # the mean over a box is what many places in it say on average
    fine = averages(centres, width, nodes=6)
    assert (
        np.abs(averages(centres, width, nodes=3).table(s) - fine.table(s)).max()
        < 0.02 * s.size**2
    )
    for name, look in (
        ("places", places(centres)),
        ("averages", averages(centres, width)),
    ):
        q = Summary(look, s)
        sums = q.add(x, y)
        m, L = q.best(*sums[:2])
        S = inverse(L)
        U = q.at(x)
        Q = U @ U.T
        # the best full q has the collapsed bound of 10.1
        collapsed = (
            multivariate_normal(cov=Q + s.noise**2 * np.eye(600)).logpdf(y)
            - 0.5 * np.trace(K - Q) / s.noise**2
        )
        assert np.isclose(q.bound(m, S, sums, 600, y @ y), collapsed, rtol=1e-9)
        # a diagonal costs ½ (∑ log of the diagonal of the precision − log of its determinant), for u and for w
        T = np.linalg.inv(q.root)
        for precision, spread in (
            (T.T @ q.precision(sums[0]) @ T, q.one_bar_each(sums[0])),
            (q.precision(sums[0]), q.one_bar_each_white(sums[0])),
        ):
            fine_paid = 0.5 * (
                np.log(np.diag(precision)).sum() - np.linalg.slogdet(precision)[1]
            )
            assert np.isclose(
                collapsed - q.bound(m, spread, sums, 600, y @ y), fine_paid, rtol=1e-6
            )
        S_u = q.root @ q.one_bar_each(sums[0]) @ q.root.T
        assert np.abs(S_u - np.diag(np.diag(S_u))).max() < 1e-8
        print(name, len(look), "gap", round(score - collapsed, 2))
