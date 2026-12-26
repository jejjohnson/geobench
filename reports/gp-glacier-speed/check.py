"""The sums, the bound and the map of `model.py` against dense algebra, on 400 readings: `python check.py`."""

import numpy as np
from model import (
    START,
    exact,
    factors,
    features,
    grid,
    k_t,
    k_x,
    load,
    noise,
    predict,
    prior_var,
    rows,
    solve,
    summarise,
)
from scipy.stats import multivariate_normal


if __name__ == "__main__":
    data, _ = load()
    data = data.take(
        np.sort(np.random.default_rng(0).choice(len(data.y), 400, replace=False))
    )
    Z = grid(12.0, 200.0)
    z_x, z_t = (part.ravel() for part in np.meshgrid(*Z, indexing="ij"))
    D = noise(START, data)
    K_XZ = k_x(START, data.x, z_x) * k_t(START, data.t, z_t)
    K_ZZ = k_x(START, z_x, z_x) * k_t(START, z_t, z_t)
    Q = K_XZ @ np.linalg.solve(K_ZZ, K_XZ.T)
    lost = prior_var(START, data.x) - np.diag(Q)
    bound = (
        multivariate_normal.logpdf(data.y, cov=Q + np.diag(D)) - 0.5 * (lost / D).sum()
    )
    L_B, m_w, mine = solve(summarise(START, Z, data))
    U = rows(features(START, Z, factors(START, Z), data.x, data.t))
    np.testing.assert_allclose(U @ U.T, Q, atol=1e-5)
    np.testing.assert_allclose(mine, bound, rtol=1e-8)
    C = K_ZZ + K_XZ.T @ (K_XZ / D[:, None])
    mean = K_XZ @ np.linalg.solve(C, K_XZ.T @ (data.y / D))
    np.testing.assert_allclose(
        predict(START, Z, L_B, m_w, data.x, data.t)[0], mean, atol=1e-5
    )
    score = exact(START, data, data.x[:1], data.t[:1])[0]
    assert score > mine
    print(f"bound {mine:.3f}, exact score {score:.3f}")
