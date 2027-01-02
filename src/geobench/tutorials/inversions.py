"""The closed answer of a linear inversion: unknowns with a Gaussian prior, seen through
a matrix with errors that don't depend on one another."""

import numpy as np


def closed_answer(
    h: np.ndarray, y: np.ndarray, r: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance of q | y for y = H q + ε, q ~ N(0, B) and ε ~ N(0, diag(r)).

        P = (Hᵀ R⁻¹ H + B⁻¹)⁻¹,   q̂ = P Hᵀ R⁻¹ y

    It solves in the space of the unknowns, so it suits many readings of few unknowns.

    Args:
        h: what one unit of each unknown does to each reading, shape (N, D).
        y: the readings, less what the prior mean explains, shape (N,).
        r: the variances of the readings' errors, shape (N,).
        b: the covariance of the prior, shape (D, D), which has to be invertible.

    Returns:
        The mean and the covariance of the unknowns.
    """
    weighted = h.T / r
    covariance = np.linalg.inv(weighted @ h + np.linalg.inv(b))
    covariance = (covariance + covariance.T) / 2
    return covariance @ (weighted @ y), covariance


__all__ = ["closed_answer"]
