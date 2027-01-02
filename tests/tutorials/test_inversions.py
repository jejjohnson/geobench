"""The closed answer of a linear inversion against known answers."""

import numpy as np

from geobench.tutorials.inversions import closed_answer


def test_one_unknown_is_the_weighted_mean() -> None:
    mean, covariance = closed_answer(
        np.ones((2, 1)), np.array([1.0, 4.0]), np.array([1.0, 2.0]), np.array([[2.0]])
    )
    # precisions 1, 1/2 and 1/2 for the prior's zero
    np.testing.assert_allclose(covariance, [[0.5]])
    np.testing.assert_allclose(mean, [1.5])


def test_it_is_the_answer_in_the_space_of_the_readings() -> None:
    rng = np.random.default_rng(0)
    h, y, r = rng.normal(size=(5, 3)), rng.normal(size=5), rng.uniform(0.5, 2, 5)
    root = rng.normal(size=(3, 3))
    b = root @ root.T + np.eye(3)
    gain = b @ h.T @ np.linalg.inv(h @ b @ h.T + np.diag(r))
    mean, covariance = closed_answer(h, y, r, b)
    np.testing.assert_allclose(mean, gain @ y)
    np.testing.assert_allclose(covariance, b - gain @ h @ b)


def test_a_reading_without_trust_changes_nothing() -> None:
    b = np.array([[1.0, 0.5], [0.5, 1.0]])
    mean, covariance = closed_answer(
        np.array([[1.0, 0.0]]), np.array([100.0]), np.array([1e14]), b
    )
    np.testing.assert_allclose(mean, 0, atol=1e-10)
    np.testing.assert_allclose(covariance, b)
