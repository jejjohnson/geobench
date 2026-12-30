"""The sums of the low rank priors against dense algebra, on 700 readings.

pixi run python reports/gp-ozone-hole/check.py
"""

import numpy as np
from model import (
    GUESS,
    Kiss,
    Nystrom,
    Waves,
    add_orbits,
    crowd,
    map_places,
    read_day,
    solve,
    total,
)
from scipy.stats import multivariate_normal


if __name__ == "__main__":
    day = read_day()
    rows = np.sort(np.random.default_rng(0).choice(len(day.ozone), 700, replace=False))
    day = type(day)(*(part[rows] for part in day))
    y, new = day.ozone - day.ozone.mean(), map_places(700.0)
    errors = GUESS.noise**2 * crowd(day.where, day.orbit, 550.0)
    for patterns in (Waves(3, GUESS), Nystrom(100, GUESS), Kiss(400.0, GUESS)):
        U, u = patterns.at(day.where), patterns.at(new)
        A = U @ U.T + np.diag(errors)
        parts = add_orbits(patterns, day, y, 1 / errors)
        after = solve(patterns, total(parts))
        mean, var, lost = after.predict(new)
        assert np.isclose(after.score, multivariate_normal(cov=A).logpdf(y), rtol=1e-9)
        assert np.allclose(mean, u @ U.T @ np.linalg.solve(A, y), atol=1e-6)
        assert np.allclose(
            var,
            (u**2).sum(1) - np.einsum("ij,ji->i", u @ U.T, np.linalg.solve(A, U @ u.T)),
            atol=1e-5,
        )
        assert np.allclose(lost, GUESS.size**2 - (u**2).sum(1))
        # an orbit less is its sums less
        others = day.orbit != 5
        without = solve(
            patterns, total([part for k, part in enumerate(parts) if k != 5])
        ).score
        B = U[others] @ U[others].T + np.diag(errors[others])
        assert np.isclose(
            without, multivariate_normal(cov=B).logpdf(y[others]), rtol=1e-9
        )
        # the samples have the covariance u B⁻¹ uᵀ
        drawn = after.draw(new, 20_000, np.random.default_rng(1))
        assert np.allclose(drawn.std(1), np.sqrt(var), rtol=0.05, atol=1e-3)
        print(type(patterns).__name__, U.shape[1], "patterns:", round(after.score, 3))
