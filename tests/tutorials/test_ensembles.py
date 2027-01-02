"""The ensemble update against the exact Kalman formulas."""

import numpy as np

from geobench.tutorials.ensembles import member_weights


def test_mean_and_covariance_are_those_of_the_kalman_filter() -> None:
    rng = np.random.default_rng(0)
    state = rng.normal(size=(12, 4))
    state -= state.mean(0)
    h, r = rng.normal(size=(6, 4)), rng.uniform(0.5, 2, 6)
    gap = rng.normal(size=(2, 6))
    b = state.T @ state / 11
    gain = b @ h.T @ np.linalg.inv(h @ b @ h.T + np.diag(r))

    mix, turn = member_weights(state @ h.T, gap, 1 / r)
    new = turn @ state

    np.testing.assert_allclose(mix.T @ state, gap @ gain.T, atol=1e-12)
    np.testing.assert_allclose(new.T @ new / 11, b - gain @ h @ b, atol=1e-12)
    np.testing.assert_allclose(new.mean(0), 0, atol=1e-12)


def test_readings_without_trust_change_nothing() -> None:
    members = np.array([[1.0, 0.0], [-1.0, 2.0], [0.0, -2.0]])
    mix, turn = member_weights(members, np.ones((1, 2)), np.zeros(2))
    np.testing.assert_allclose(mix, 0)
    np.testing.assert_allclose(turn, np.eye(3), atol=1e-12)
