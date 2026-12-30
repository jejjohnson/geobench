"""The summary and the samples against dense algebra, on 12 visits.

pixi run python reports/gp-warm-layer/check.py
"""

import numpy as np
from model import (
    GUESS,
    Places,
    Samples,
    Visits,
    Waves,
    Weights,
    bound,
    choose,
    covariance,
    exact_score,
    gram,
    inputs,
    kernel,
    ripples,
    whitened,
)
from scipy.linalg import cholesky, solve_triangular
from scipy.stats import multivariate_normal


if __name__ == "__main__":
    visits, rng = Visits(), np.random.default_rng(0)
    rows, z = rng.choice(len(visits.g), 12, replace=False), visits.z[::5]
    place, g = visits.place[rows], visits.g[rows][:, ::5]
    x, new = (
        inputs(place, z),
        np.c_[
            rng.uniform(-900, 900, (40, 2)),
            rng.uniform(0, 730, 40),
            rng.uniform(100, 700, 40),
        ],
    )
    A = covariance(GUESS, place, z)
    score = multivariate_normal(cov=A).logpdf(g.ravel())
    assert np.isclose(exact_score(GUESS, place, z, g), score)

    # with a place at every reading the summary loses nothing
    places = Places(GUESS, choose(GUESS, x, len(x)), jitter=1e-10)
    U = whitened(GUESS, places.features, place, z).reshape(len(x), -1)
    white = solve_triangular(
        cholesky(ripples(GUESS, z), lower=True), g.T, lower=True
    ).T.ravel()
    assert np.isclose(bound(GUESS, U, white, z, len(g))[0], score, rtol=1e-3)
    solved = Weights(gram(U), U.T @ white)
    mean, seen = solved.map(places.features(new))
    cross = kernel(GUESS, new, x)
    sd = np.sqrt(
        GUESS["size"] ** 2 - np.einsum("ij,ji->i", cross, np.linalg.solve(A, cross.T))
    )
    assert np.allclose(mean, cross @ np.linalg.solve(A, g.ravel()), atol=2e-3)

    # the samples have this mean and spread, with 32 waves in each
    draws = Samples(GUESS, 32, 40_000, rng, places, solved)(new)
    assert np.allclose(draws.mean(axis=0), mean, atol=0.04)
    assert np.allclose(draws.std(axis=0), sd, rtol=0.05)

    # many shared waves are the kernel
    waves = Waves(GUESS, 200_000, 0).features(new)
    assert np.allclose(waves @ waves.T, kernel(GUESS, new, new), atol=0.03)
    print(
        "exact score",
        round(score, 3),
        "and largest error of the spread",
        round(float(np.abs(draws.std(axis=0) / sd - 1).max()), 3),
    )
