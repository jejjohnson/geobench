"""Matérn fields drawn by random Fourier features, with their exact derivatives: the
truth of the scenarios that score a slope or need many smooth fields cheaply."""

from __future__ import annotations

import dataclasses

import einx
import numpy as np
from jaxtyping import Float


@dataclasses.dataclass(frozen=True)
class FieldDraw:
    """One draw of a field, with its exact first and second derivatives.

    Args:
        values: η at each point   [value].
        gradient: ∇η at each point   [value m⁻¹].
        hessian: ∇∇ᵀη at each point   [value m⁻²].
    """

    values: Float[np.ndarray, " point"]
    gradient: Float[np.ndarray, "point coord"]
    hessian: Float[np.ndarray, "point row col"]


def matern_fourier_draw(
    points: Float[np.ndarray, "point coord"],
    length_scale: float,
    variance: float,
    smoothness: float,
    features: int,
    rng: np.random.Generator,
) -> FieldDraw:
    """One draw of a Matérn field and its exact derivatives, by random Fourier features.

    η(s) = σ √(2/K) Σ_k cos(ω_k · s + b_k),
    ∇η(s) = −σ √(2/K) Σ_k ω_k sin(ω_k · s + b_k),
    ∇∇ᵀη(s) = −σ √(2/K) Σ_k ω_k ω_kᵀ cos(ω_k · s + b_k),
    with ω_k = z_k / (ℓ √(u_k / (2ν))), z_k ~ 𝒩(0, I), u_k ~ χ²_{2ν} (the
    Matérn spectral density, a Student-t of 2ν degrees of freedom) and b_k ~ U(0, 2π).
    As K grows the draws tend to a Gaussian field of Matérn covariance; the derivatives
    are those of this very draw, so a method's derivative can be scored exactly.

    Args:
        points: Positions s   [m].
        length_scale: ℓ   [m].
        variance: σ²   [value²].
        smoothness: ν, 3/2 or 5/2 for the usual Matérn fields; the gradient has a
            finite variance for ν > 1, the second derivatives for ν > 2.
        features: K, the number of Fourier features.
        rng: The random generator.

    Returns:
        η   [value], ∇η   [value m⁻¹] and ∇∇ᵀη   [value m⁻²] at the points.

    References:
        rahimi2007random: Rahimi and Recht (2007), Random features for large-scale
        kernel machines.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> points = np.zeros((1, 2))
        >>> draws = [matern_fourier_draw(points, 1.0, 4.0, 2.5, 500, rng).values[0]
        ...          for _ in range(2000)]
        >>> bool(abs(np.var(draws) - 4.0) < 0.5)
        True
    """
    frequencies, angles = _fourier_angles(
        points, length_scale, smoothness, features, rng
    )
    amplitude = np.sqrt(variance) * np.sqrt(2.0 / features)
    # η = σ √(2/K) Σ_k cos(ω_k · s + b_k)
    values = amplitude * einx.sum("point [feature]", np.cos(angles))
    # ∇η = −σ √(2/K) Σ_k ω_k sin(ω_k · s + b_k)
    gradient = -amplitude * einx.dot(
        "point feature, feature coord -> point coord", np.sin(angles), frequencies
    )
    # ∇∇ᵀη = −σ √(2/K) Σ_k ω_k ω_kᵀ cos(ω_k · s + b_k)
    outer = einx.multiply(
        "feature row, feature col -> feature row col", frequencies, frequencies
    )
    hessian = -amplitude * einx.dot(
        "point feature, feature row col -> point row col", np.cos(angles), outer
    )
    return FieldDraw(values, gradient, hessian)


def _fourier_angles(
    points: Float[np.ndarray, "point coord"],
    length_scale: float,
    smoothness: float,
    features: int,
    rng: np.random.Generator,
) -> tuple[Float[np.ndarray, "feature coord"], Float[np.ndarray, "point feature"]]:
    # the frequencies ω_k of a Matérn spectrum, and the angles ω_k · s + b_k
    dimensions = points.shape[1]
    degrees = 2.0 * smoothness
    normal = rng.standard_normal((features, dimensions))
    chi_square = rng.chisquare(degrees, features)
    # ω = z / (ℓ √(u / (2ν))): a Student-t of 2ν degrees of freedom and scale 1 / ℓ,
    # whose density ∝ (2ν / ℓ² + ‖ω‖²)^−(ν + d/2) is the Matérn spectrum of
    # k(r) ∝ (√(2ν) r / ℓ)^ν K_ν(√(2ν) r / ℓ)
    scale = 1.0 / (length_scale * np.sqrt(chi_square / degrees))
    frequencies = einx.multiply(
        "feature coord, feature -> feature coord", normal, scale
    )
    phases = rng.uniform(0.0, 2.0 * np.pi, features)
    # ω · s + b
    angles = einx.dot(
        "point coord, feature coord -> point feature", points, frequencies
    )
    angles = einx.add("point feature, feature -> point feature", angles, phases)
    return frequencies, angles


def matern_fourier_values(
    points: Float[np.ndarray, "point coord"],
    length_scale: float,
    variance: float,
    smoothness: float,
    features: int,
    rng: np.random.Generator,
) -> Float[np.ndarray, " point"]:
    """One draw of a Matérn field by random Fourier features, without its derivatives.

    η(s) = σ √(2/K) Σ_k cos(ω_k · s + b_k), as in ``matern_fourier_draw``, for fields
    whose derivatives nothing scores (clouds, the patterns of a field's modes).

    Args:
        points: Positions s   [m].
        length_scale: ℓ   [m].
        variance: σ²   [value²].
        smoothness: ν.
        features: K, the number of Fourier features.
        rng: The random generator.

    Returns:
        η at the points   [value].

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> matern_fourier_values(np.zeros((3, 2)), 1.0, 1.0, 1.5, 10, rng).shape
        (3,)
    """
    _, angles = _fourier_angles(points, length_scale, smoothness, features, rng)
    amplitude = np.sqrt(variance) * np.sqrt(2.0 / features)
    # η = σ √(2/K) Σ_k cos(ω_k · s + b_k)
    return amplitude * einx.sum("point [feature]", np.cos(angles))
