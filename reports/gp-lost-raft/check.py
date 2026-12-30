"""The closed forms against a fine grid of places, the slope against differences, and the evidence against SciPy.

python check.py, in the default environment
"""

import numpy as np
from model import Field, Raft, sigma_points, spread
from scipy.stats import multivariate_normal


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.uniform(-100, 100, (60, 2))
    y = np.column_stack(
        [np.sin(x[:, 0] / 30), np.cos(x[:, 1] / 40)]
    ) + 0.1 * rng.standard_normal((60, 2))
    field = Field(x, y, 1.2, 40.0, 0.1)
    K = 1.44 * np.exp(-((x[:, None] - x) ** 2).sum(-1) / 3200) + 0.01 * np.eye(60)
    assert (
        abs(
            field.evidence
            - sum(
                multivariate_normal(np.zeros(60), K).logpdf(c - c.mean()) for c in y.T
            )
        )
        < 1e-6
    )
    # the average over places, on a grid of 201 × 201 steps up to seven error bars
    m, S = np.array([12.0, -7.0]), np.array([[500.0, 180.0], [180.0, 300.0]])
    u = np.linspace(-7, 7, 201)
    z = np.stack(np.meshgrid(u, u), -1).reshape(-1, 2)
    w = np.exp(-0.5 * (z**2).sum(1))
    w /= w.sum()
    places = m + z @ np.linalg.cholesky(S).T
    f, v = field.at(places)
    mean, moved, error, across = field.under(m, S)
    assert np.allclose(w @ f, mean, atol=1e-6)
    assert np.allclose((w[:, None] * (f - w @ f)).T @ (f - w @ f), moved, atol=1e-6)
    assert np.isclose(w @ v, error, atol=1e-6)
    assert np.allclose((w[:, None] * (places - m)).T @ f, across, atol=1e-4)
    # the slope
    step = 1e-4 * np.eye(2)
    slope = np.column_stack(
        [
            (field.at((m + s)[None])[0] - field.at((m - s)[None])[0])[0] / 2e-4
            for s in step
        ]
    )
    assert np.allclose(field.slope(m), slope, atol=1e-6)
    # eight places have the mean and the covariance that they stand for
    big = np.block([[S, 0.1 * S], [0.1 * S, 0.5 * S]])
    a, b = spread(sigma_points(np.r_[m, m], big))
    assert np.allclose(a, np.r_[m, m]) and np.allclose(b, big, atol=1e-6)
    # one step of the exact way against very many rafts
    raft = Raft(0.5, 15.0, 2)
    cloud = raft.particles(
        field, rng.multivariate_normal(np.r_[m, 1, 2], big, 400_000), rng
    )
    a, b = spread(cloud)
    mean, cov = raft.exact(field, np.r_[m, 1, 2], big)
    print("one step, exact and rafts:", mean.round(2), a.round(2))
    assert np.allclose(mean, a, atol=0.15) and np.allclose(cov, b, rtol=0.02, atol=3)
    print("all good")
