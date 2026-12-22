"""A stationary covariance as a product of features, by three rules, written in NumPy as
the knowledge base's notation states them; the spectrum may be any density, not only the
squared exponential's.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from jaxtyping import Float
from scipy.special import erf


# p(u), the spectral density over the variance, u the frequency times the length scale.
type Spectrum = Callable[[Float[np.ndarray, " node"]], Float[np.ndarray, " node"]]


def _waves(
    positions: Float[np.ndarray, " element"],
    nodes: Float[np.ndarray, " node"],
    weights: Float[np.ndarray, " node"],
) -> Float[np.ndarray, "element feature"]:
    # √w_m (cos(u_m x), sin(u_m x))
    phases = np.outer(positions, nodes)
    waves = np.hstack([np.cos(phases), np.sin(phases)])
    return waves * np.sqrt(np.tile(weights, 2))


def midpoint_fourier_features(
    positions: Float[np.ndarray, " element"],
    spectrum: Spectrum,
    count: int,
    half_width: float,
) -> Float[np.ndarray, "element feature"]:
    """Cosines and sines at evenly spaced frequencies.

    u_m = (m − ½) B / M, w_m = 2 (B / M) p(u_m);  φ = √w_m (cos(u_m x), sin(u_m x))

    Args:
        positions: x, over the length scale.
        spectrum: p, the spectral density of a covariance of unit variance.
        count: P = 2M, the number of features.
        half_width: B, the largest frequency.

    Returns:
        Φ, with Φ Φᵀ close to the covariance between the positions.

    Examples:
        >>> normal = lambda u: np.exp(-(u**2) / 2) / np.sqrt(2 * np.pi)
        >>> features = midpoint_fourier_features(np.zeros(1), normal, 32, 6.0)
        >>> float((features @ features.T).round(6).item())
        1.0
    """
    frequencies = count // 2
    spacing = half_width / frequencies
    nodes = (np.arange(frequencies) + 0.5) * spacing
    return _waves(positions, nodes, 2.0 * spacing * spectrum(nodes))


def hilbert_space_features(
    positions: Float[np.ndarray, " element"],
    spectrum: Spectrum,
    count: int,
    box: float,
) -> Float[np.ndarray, "element feature"]:
    """Sine waves that vanish at the ends of a box around the positions.

    ω_j = πj / (2L), φ_j = √(2π p(ω_j) / L) sin(ω_j (x − x̄ + L))

    Args:
        positions: x, over the length scale.
        spectrum: p, the spectral density of a covariance of unit variance.
        count: P, the number of features.
        box: L, the half-width of the box, over the length scale.

    Returns:
        Φ, with Φ Φᵀ close to the covariance between the positions.
    """
    frequencies = np.pi * np.arange(1, count + 1) / (2.0 * box)
    middle = 0.5 * (positions.min() + positions.max())
    # S(ω) = 2π p(ω)
    scale = np.sqrt(2.0 * np.pi * spectrum(frequencies) / box)
    return np.sin(np.outer(positions - middle + box, frequencies)) * scale


def quadrature_weights(
    nodes: Float[np.ndarray, " node"],
    half_width: float,
    scale: float,
    jitter: float,
) -> tuple[Float[np.ndarray, " node"], float]:
    """Bayesian quadrature of a function over (−B, B), from its values at the nodes.

    b = (K_Q + ε I)⁻¹ z and v = ∬ k_Q − zᵀ b, with z_i = ∫ k_Q(u, u_i) du and
    k_Q(u, u′) = exp(−(u − u′)² / (2 ℓ_Q²))

    Args:
        nodes: u, where the function is known.
        half_width: B.
        scale: ℓ_Q, the length scale of the prior on the function.
        jitter: ε.

    Returns:
        b, the weight of each value, and v, the variance stated for a function of unit
        variance: it never sees the values.

    Examples:
        >>> nodes = np.linspace(-1.0, 1.0, 9)
        >>> weights, variance = quadrature_weights(nodes, 1.0, 1.0, 1e-10)
        >>> bool(np.isclose(weights @ nodes**2, 2 / 3, atol=1e-5))
        True
    """
    gram = np.exp(-(np.subtract.outer(nodes, nodes) ** 2) / (2.0 * scale**2))
    reach = np.sqrt(2.0) * scale
    ends = erf((half_width - nodes) / reach) + erf((half_width + nodes) / reach)
    means = scale * np.sqrt(np.pi / 2.0) * ends
    weights = np.linalg.solve(gram + jitter * np.eye(nodes.size), means)
    # ∬ k_Q = 2 [√(π/2) ℓ_Q 2B erf(2B / (√2 ℓ_Q)) − ℓ_Q² (1 − exp(−2B² / ℓ_Q²))]
    width = 2.0 * half_width
    initial = np.sqrt(np.pi / 2.0) * scale * width * erf(width / reach)
    initial += scale**2 * np.expm1(-(width**2) / (2.0 * scale**2))
    return weights, float(2.0 * initial - means @ weights)


def bayesian_fourier_features(
    positions: Float[np.ndarray, " element"],
    spectrum: Spectrum,
    count: int,
    half_width: float,
    scale: float,
    jitter: float,
) -> Float[np.ndarray, "element feature"]:
    """Cosines and sines at Chebyshev frequencies, weighed by Bayesian quadrature.

    u_i = B cos(π (2i − 1) / (4M)), w_m = 2 max(b_m, 0) p(u_m) for the M nodes above
    zero, b from `quadrature_weights`

    Args:
        positions: x, over the length scale.
        spectrum: p, the spectral density of a covariance of unit variance.
        count: P = 2M, the number of features.
        half_width: B, the largest frequency.
        scale: ℓ_Q, the length scale of the quadrature's own kernel.
        jitter: ε, added to that kernel's diagonal.

    Returns:
        Φ, with Φ Φᵀ close to the covariance between the positions.
    """
    nodes = chebyshev_nodes(count, half_width)
    weights, _ = quadrature_weights(nodes, half_width, scale, jitter)
    kept = nodes[: count // 2]
    positive = np.maximum(weights[: count // 2], 0.0)
    return _waves(positions, kept, 2.0 * positive * spectrum(kept))


def chebyshev_nodes(count: int, half_width: float) -> Float[np.ndarray, " node"]:
    """u_i = B cos(π (2i − 1) / (2n)), i = 1 … n, from the largest down.

    Examples:
        >>> chebyshev_nodes(2, 1.0).round(3).tolist()
        [0.707, -0.707]
    """
    return half_width * np.cos(np.pi * (2 * np.arange(count) + 1) / (2 * count))
