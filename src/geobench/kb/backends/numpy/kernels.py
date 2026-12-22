"""Regression on features by a Gaussian process, with the settings that make its targets
most likely, written in NumPy as the knowledge base's notation states it."""

from __future__ import annotations

import dataclasses

import numpy as np
from jaxtyping import Float
from scipy import linalg
from scipy.spatial import distance

from geobench.kb.backends.numpy.search import Search, least_in_logs


@dataclasses.dataclass(frozen=True)
class SquaredExponential:
    """k(x, x′) = s² exp(−‖x − x′‖² / (2ℓ²)), its targets read with white noise.

    Args:
        amplitude: s²   [value²].
        length_scale: ℓ, in the units of the features.
        noise: σ², the variance of the targets' noise   [value²].
    """

    amplitude: float
    length_scale: float
    noise: float

    def between(
        self, first: Float[np.ndarray, "row feature"], second: np.ndarray
    ) -> Float[np.ndarray, "row col"]:
        """K, the kernel between two sets of features   [value²]."""
        squared = distance.cdist(first, second, "sqeuclidean")
        return self.amplitude * np.exp(-squared / (2.0 * self.length_scale**2))

    def factor(
        self, features: Float[np.ndarray, "sample feature"]
    ) -> Float[np.ndarray, "sample sample"]:
        """L, with L Lᵀ = K_XX + σ² I."""
        covariance = self.between(features, features)
        return np.linalg.cholesky(covariance + self.noise * np.eye(len(features)))


def gaussian_process_regression(
    features: Float[np.ndarray, "sample feature"],
    targets: Float[np.ndarray, " sample"],
    queries: Float[np.ndarray, "query feature"],
    kernel: SquaredExponential,
) -> tuple[Float[np.ndarray, " query"], Float[np.ndarray, " query"]]:
    """μ_* = K_*X (K_XX + σ² I)⁻¹ y,  σ²_* = s² − diag(K_*X (K_XX + σ² I)⁻¹ K_X*).

    Args:
        features: X.
        targets: y, of mean zero   [value].
        queries: X_*.
        kernel: k and σ².

    Returns:
        μ_*   [value], and σ²_*, the variance of the function without the targets'
        noise   [value²].

    Examples:
        One target of variance 1 read with noise 1 is believed half:

        >>> x = np.zeros((1, 1))
        >>> kernel = SquaredExponential(1.0, 1.0, 1.0)
        >>> mean, variance = gaussian_process_regression(x, np.array([2.0]), x, kernel)
        >>> mean.round(6).tolist(), variance.round(6).tolist()
        ([1.0], [0.5])
    """
    factor = kernel.factor(features)
    cross = kernel.between(features, queries)
    # L⁻¹ K_X* and L⁻¹ y
    whitened = linalg.solve_triangular(factor, cross, lower=True)
    mean = whitened.T @ linalg.solve_triangular(factor, targets, lower=True)
    return mean, kernel.amplitude - np.sum(whitened**2, axis=0)


def likeliest_kernel(
    features: Float[np.ndarray, "sample feature"],
    targets: Float[np.ndarray, " sample"],
    *,
    amplitude: Search,
    length_scale: Search,
    noise: Search,
) -> SquaredExponential:
    """argmin ½ yᵀ (K_XX + σ² I)⁻¹ y + ½ log|K_XX + σ² I|, over s², ℓ and σ².

    Args:
        features: X.
        targets: y, of mean zero   [value].
        amplitude: Where the search for s² starts, and its limits, as shares of the
            variance of the targets.
        length_scale: The same for ℓ, in the units of the features.
        noise: The same for σ², as shares of the variance of the targets.

    Raises:
        RuntimeError: If the search does not converge.
    """
    spread = float(np.var(targets))

    def kernel(settings: np.ndarray) -> SquaredExponential:
        share, scale, noise_share = settings.tolist()
        return SquaredExponential(share * spread, scale, noise_share * spread)

    squared = distance.cdist(features, features, "sqeuclidean")

    def cost(settings: np.ndarray) -> tuple[float, np.ndarray]:
        tried = kernel(settings)
        factor = tried.factor(features)
        inverse = linalg.cho_solve((factor, True), np.eye(len(targets)))
        # α = K⁻¹ y
        weights = inverse @ targets
        value = targets @ weights / 2.0 + np.sum(np.log(np.diag(factor)))
        # ∂/∂log θ = ½ tr((K⁻¹ − α αᵀ) ∂K/∂log θ), for s², ℓ and σ²
        sensitivity = (inverse - np.outer(weights, weights)) / 2.0
        by_amplitude = tried.between(features, features)
        by_scale = by_amplitude * squared / tried.length_scale**2
        slopes = [
            np.sum(sensitivity * by_amplitude),
            np.sum(sensitivity * by_scale),
            tried.noise * np.trace(sensitivity),
        ]
        return float(value), np.array(slopes)

    return kernel(
        least_in_logs(cost, [amplitude, length_scale, noise], gradient_too=True)
    )
