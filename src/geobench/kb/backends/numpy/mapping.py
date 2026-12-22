"""Optimal interpolation and its local form, written in NumPy."""

from __future__ import annotations

import einx
import numpy as np
from jaxtyping import Float
from scipy import spatial

from geobench.worlds.referees.random_field import matern32_covariance


def optimal_interpolation(
    obs_values: Float[np.ndarray, " obs"],
    obs_locations: Float[np.ndarray, "obs coord"],
    grid_locations: Float[np.ndarray, "cell coord"],
    length_scale: float,
    prior_variance: float,
    noise_variance: float,
) -> tuple[Float[np.ndarray, " cell"], Float[np.ndarray, " cell"]]:
    """Best linear unbiased estimate of a zero-mean field, with its error variance.

    x̂ = K_gX (K_XX + σ_ε² I)⁻¹ y,  v = σ² − diag(K_gX (K_XX + σ_ε² I)⁻¹ K_Xg)

    Algorithm:
        1. Build K_XX between observations and K_gX from cells to observations.
        2. Solve (K_XX + σ_ε² I) W = K_Xg once for all cells.
        3. x̂ = Wᵀ y and v = σ² − Σ_obs K_gX ⊙ Wᵀ.

    Args:
        obs_values: y   [value].
        obs_locations: Positions of the observations   [m].
        grid_locations: Positions of the cells   [m].
        length_scale: ℓ of the assumed Matérn-3/2 covariance   [m].
        prior_variance: σ²   [value²].
        noise_variance: σ_ε²   [value²].

    Returns:
        x̂   [value] and v   [value²] for every cell.

    Examples:
        With no noise the estimate returns the observation at its own location:

        >>> import numpy as np
        >>> where = np.array([[0.0, 0.0], [50.0, 0.0]])
        >>> values = np.array([1.0, -2.0])
        >>> mean, variance = optimal_interpolation(values, where, where, 30.0, 4.0, 0.0)
        >>> bool(np.allclose(mean, values))
        True
        >>> bool(np.allclose(variance, 0.0))
        True
    """
    obs_count = obs_values.shape[0]
    # K_XX + σ_ε² I
    obs_covariance = matern32_covariance(
        obs_locations, obs_locations, length_scale, prior_variance
    )
    noisy_covariance = obs_covariance + noise_variance * np.eye(obs_count)
    # K_Xg
    cross_covariance = matern32_covariance(
        obs_locations, grid_locations, length_scale, prior_variance
    )
    # W = (K_XX + σ_ε² I)⁻¹ K_Xg
    weights = np.linalg.solve(noisy_covariance, cross_covariance)
    # x̂ = Wᵀ y
    mean = einx.dot("obs cell, obs -> cell", weights, obs_values)
    # v = σ² − Σ_obs K_Xg ⊙ W
    explained = einx.sum("[obs] cell", cross_covariance * weights)
    variance = prior_variance - explained
    return mean, variance


def local_optimal_interpolation(
    obs_values: Float[np.ndarray, " obs"],
    obs_locations: Float[np.ndarray, "obs coord"],
    grid_locations: Float[np.ndarray, "cell coord"],
    length_scale: float,
    prior_variance: float,
    noise_variance: float,
    neighbours: int,
) -> tuple[Float[np.ndarray, " cell"], Float[np.ndarray, " cell"]]:
    """Optimal interpolation of each cell from its nearest observations only.

    For each cell g: x̂_g and v_g from ``optimal_interpolation`` on X′, the m
    observations nearest to g.

    The dense solve costs M³; this costs N m³, which is what makes a map with
    tens of thousands of observations affordable.

    Args:
        obs_values: y   [value].
        obs_locations: Positions of the observations   [m].
        grid_locations: Positions of the cells   [m].
        length_scale: ℓ   [m].
        prior_variance: σ²   [value²].
        noise_variance: σ_ε²   [value²].
        neighbours: m, the number of observations used per cell.

    Returns:
        x̂   [value] and v   [value²] for every cell.
    """
    tree = spatial.cKDTree(obs_locations)
    used = min(neighbours, obs_values.shape[0])
    _, nearest = tree.query(grid_locations, k=used)
    cell_count = grid_locations.shape[0]
    mean = np.zeros(cell_count)
    variance = np.zeros(cell_count)
    for cell in range(cell_count):
        chosen = nearest[cell]
        cell_location = grid_locations[cell : cell + 1]
        cell_mean, cell_variance = optimal_interpolation(
            obs_values[chosen],
            obs_locations[chosen],
            cell_location,
            length_scale,
            prior_variance,
            noise_variance,
        )
        mean[cell] = cell_mean[0]
        variance[cell] = cell_variance[0]
    return mean, variance
