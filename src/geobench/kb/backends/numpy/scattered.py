"""What to make of scattered readings: weights by inverse distance, their semivariance,
and a covariance fitted to it or to the readings themselves, written in NumPy."""

from __future__ import annotations

import dataclasses

import numpy as np
from jaxtyping import Float
from scipy import spatial

from geobench.kb.backends.numpy.search import Search, least_in_logs


def inverse_distance_weighting(
    obs_values: Float[np.ndarray, " obs"],
    obs_locations: Float[np.ndarray, "obs coord"],
    grid_locations: Float[np.ndarray, "cell coord"],
    power: float,
    neighbours: int | None = None,
) -> Float[np.ndarray, " cell"]:
    """x̂_c = Σ_i d_ci^(−p) y_i / Σ_i d_ci^(−p), or y_i itself at distance zero.

    Args:
        obs_values: y   [value].
        obs_locations: Positions of the observations   [length].
        grid_locations: Positions of the cells   [length].
        power: p, how fast a weight falls with distance.
        neighbours: Use the nearest observations alone, this many; all when not given.

    Returns:
        x̂ for every cell   [value].

    Examples:
        >>> where = np.array([[0.0], [3.0]])
        >>> cells = np.array([[0.0], [1.0]])
        >>> inverse_distance_weighting(np.array([0.0, 5.0]), where, cells, 2.0).tolist()
        [0.0, 1.0]
    """
    distance = spatial.distance.cdist(grid_locations, obs_locations)
    if neighbours is not None:
        farthest = np.partition(distance, neighbours - 1, axis=1)[:, neighbours - 1]
        distance = np.where(distance <= farthest[:, None], distance, np.inf)
    # over the nearest distance, so that no weight overflows
    nearest = np.min(distance, axis=1, keepdims=True)
    with np.errstate(invalid="ignore"):
        ratio = np.where(distance == nearest, 1.0, nearest / distance)
    weights = ratio**power
    return weights @ obs_values / np.sum(weights, axis=1)


@dataclasses.dataclass(frozen=True)
class MaternCovariance:
    """k(d) = s² (1 + √3 d / ℓ) exp(−√3 d / ℓ), read with white noise.

    Args:
        variance: s²   [value²].
        length_scale: ℓ   [length].
        noise_variance: σ_ε²   [value²].
    """

    variance: float
    length_scale: float
    noise_variance: float


def _correlation(
    distance: Float[np.ndarray, "*shape"], length_scale: float
) -> Float[np.ndarray, "*shape"]:
    # ρ(d) = (1 + √3 d / ℓ) exp(−√3 d / ℓ), as in `matern32_covariance`, but from
    # distances worked out once: a search asks for it hundreds of times. A test holds
    # the two equal
    scaled = np.sqrt(3.0) * distance / length_scale
    return (1.0 + scaled) * np.exp(-scaled)


def empirical_variogram(
    positions: Float[np.ndarray, "element coord"],
    values: Float[np.ndarray, " element"],
    largest_distance: float,
    lags: int,
) -> tuple[
    Float[np.ndarray, " lag"], Float[np.ndarray, " lag"], Float[np.ndarray, " lag"]
]:
    """γ_k = 1 / (2 |N_k|) Σ_{(i,j) ∈ N_k} (z_i − z_j)², N_k the pairs in lag bin k.

    Args:
        positions: s   [length].
        values: z   [value].
        largest_distance: h_max, the largest distance kept   [length].
        lags: K, the number of bins of equal width.

    Returns:
        The mean distance of each bin's pairs, γ and |N_k|, for the bins with a pair.

    Examples:
        >>> where = np.array([[0.0], [1.0], [2.0]])
        >>> values = np.array([0.0, 2.0, 0.0])
        >>> distance, gamma, pairs = empirical_variogram(where, values, 3.0, 3)
        >>> distance.tolist(), gamma.tolist(), pairs.tolist()
        ([1.0, 2.0], [2.0, 0.0], [2.0, 1.0])
    """
    distance = spatial.distance.pdist(positions)
    half_square = spatial.distance.pdist(values[:, None], "sqeuclidean") / 2.0
    kept = distance < largest_distance
    lag = np.floor(distance[kept] / largest_distance * lags).astype(int)
    pairs = np.bincount(lag, minlength=lags).astype(float)
    some = pairs > 0
    mean_distance = np.bincount(lag, distance[kept], lags)[some] / pairs[some]
    gamma = np.bincount(lag, half_square[kept], lags)[some] / pairs[some]
    return mean_distance, gamma, pairs[some]


def fit_variogram(
    distance: Float[np.ndarray, " lag"],
    semivariance: Float[np.ndarray, " lag"],
    pairs: Float[np.ndarray, " lag"],
    *,
    variance: Search,
    length_scale: Search,
    noise_variance: Search,
) -> MaternCovariance:
    """argmin Σ_k |N_k| (γ_k / γ(h_k) − 1)², γ(h) = σ_ε² + s² − k(h) (Cressie, 1985).

    Args:
        distance: h, the mean distance of each lag's pairs   [length].
        semivariance: γ_k   [value²].
        pairs: |N_k|.
        variance: s², as (start, lowest, highest)   [value²].
        length_scale: ℓ, likewise   [length].
        noise_variance: σ_ε², likewise   [value²].

    Raises:
        RuntimeError: If the search does not converge.
    """
    share = pairs / np.sum(pairs)

    def cost(settings: np.ndarray) -> float:
        tried = MaternCovariance(*settings)
        unlike = 1.0 - _correlation(distance, tried.length_scale)
        model = tried.noise_variance + tried.variance * unlike
        return float(np.sum(share * (semivariance / model - 1.0) ** 2))

    found = least_in_logs(cost, [variance, length_scale, noise_variance])
    return MaternCovariance(*found.tolist())


def likeliest_covariance(
    positions: Float[np.ndarray, "element coord"],
    values: Float[np.ndarray, " element"],
    *,
    variance: Search,
    length_scale: Search,
    noise_variance: Search,
) -> MaternCovariance:
    """argmin ½ zᵀ K⁻¹ z + ½ log|K|, K = k(s, s) + σ_ε² I, for values of mean zero.

    Args:
        positions: s   [length].
        values: z   [value].
        variance: s², as (start, lowest, highest)   [value²].
        length_scale: ℓ, likewise   [length].
        noise_variance: σ_ε², likewise   [value²].

    Raises:
        RuntimeError: If the search does not converge.
    """

    distance = spatial.distance.cdist(positions, positions)

    def cost(settings: np.ndarray) -> float:
        tried = MaternCovariance(*settings)
        covariance = tried.variance * _correlation(distance, tried.length_scale)
        covariance += tried.noise_variance * np.eye(len(values))
        factor = np.linalg.cholesky(covariance)
        whitened = np.linalg.solve(factor, values)
        return float(whitened @ whitened / 2.0 + np.sum(np.log(np.diag(factor))))

    found = least_in_logs(cost, [variance, length_scale, noise_variance])
    return MaternCovariance(*found.tolist())
