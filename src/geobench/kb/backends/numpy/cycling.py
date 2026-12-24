"""A Kalman filter cycled over a section of boxes of which it reads a few at a time, and
the rule that chooses which, as the knowledge base's notation states it.

The filter runs many sections at once: the first axis of its arrays is the run.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np
from jaxtyping import Bool, Float, Int

from geobench.kb.backends.numpy import kernels


Covariances = Float[np.ndarray, "run cell cell"]
Boxes = Int[np.ndarray, "run visit"]
# the boxes to read in a cycle, from its number and the forecast covariance
Policy = Callable[[int, Covariances], Boxes]


@dataclasses.dataclass(frozen=True)
class SectionModel:
    """What the filter takes the ocean to do from one cycle to the next.

    x_t = φ x_{t−1} + η_t, η ~ 𝒩(0, diag(σ) C diag(σ)), read as y = x[a] + ε,
    ε ~ 𝒩(0, σ_ε²)

    Args:
        memory: φ, the share of a departure that is kept.
        correlation: C, of the noise between boxes.
        noise_variance: σ_ε², of a reading   [value²].
    """

    memory: float
    correlation: Float[np.ndarray, "cell cell"]
    noise_variance: float

    def model_noise(self, noise: Float[np.ndarray, "run cell"]) -> Covariances:
        """Σ_η = diag(σ) C diag(σ), one for each run."""
        return noise[:, :, None] * self.correlation * noise[:, None, :]


@dataclasses.dataclass(frozen=True)
class Cycled:
    """Every cycle of every run.

    Args:
        boxes: a, the boxes read.
        forecast: The mean before the readings.
        mean: The mean after them.
        variance: The variance the filter reports after them, its error bars squared.
        surprise: −log p(y_t | the readings before), of each cycle.
    """

    boxes: Int[np.ndarray, "run time visit"]
    forecast: Float[np.ndarray, "run time cell"]
    mean: Float[np.ndarray, "run time cell"]
    variance: Float[np.ndarray, "run time cell"]
    surprise: Float[np.ndarray, "run time"]


def nearby_correlation(
    cells: int, reach: float, jitter: float = 0.0
) -> Float[np.ndarray, "cell cell"]:
    """C_ij = exp(−½ ((i − j) / ℓ)²) + δ_ij jitter, along a line of boxes.

    Examples:
        >>> nearby_correlation(2, 1.0).round(2).tolist()
        [[1.0, 0.61], [0.61, 1.0]]
    """
    box = np.arange(cells, dtype=float)[:, None]
    kernel = kernels.SquaredExponential(amplitude=1.0, length_scale=reach, noise=0.0)
    return kernel.between(box, box) + jitter * np.eye(cells)


def rota(cycles: int, visits: int, cells: int, step: int, start: int = 0) -> np.ndarray:
    """The boxes of every cycle on a fixed round: box (start + n step) mod N at visit n.

    Raises:
        ValueError: If the round would leave a box out.

    Examples:
        >>> rota(2, 2, 5, 2).tolist()
        [[0, 2], [4, 1]]
    """
    if np.gcd(step, cells) != 1:
        raise ValueError(f"steps of {step} never reach some of {cells} boxes")
    visit = np.arange(cycles * visits).reshape(cycles, visits)
    return (start + visit * step) % cells


def _one_after_the_other(
    covariance: Float[np.ndarray, "cell cell"],
    visits: int,
    noise_variance: float,
    score: Callable[[np.ndarray], np.ndarray],
) -> Bool[np.ndarray, " cell"]:
    # the box with the best score of P, then P as if it had been read, and so on:
    # P ← P − P_{:j} P_{:j}ᵀ / (P_jj + σ_ε²)
    P, chosen = covariance.copy(), np.zeros(len(covariance), bool)
    for _ in range(visits):
        j = np.where(chosen, -np.inf, score(P)).argmax()
        chosen[j] = True
        P -= np.outer(P[:, j], P[:, j]) / (P[j, j] + noise_variance)
    return chosen


def visits_that_shrink_the_error(
    covariance: Float[np.ndarray, "cell cell"], visits: int, noise_variance: float
) -> Bool[np.ndarray, " cell"]:
    """The boxes whose readings would shrink the total error variance the most, one
    after the other.

    j* = argmax_j Σ_i P_ij² / (P_jj + σ_ε²), then
    P ← P − P_{:j*} P_{:j*}ᵀ / (P_{j*j*} + σ_ε²)

    Args:
        covariance: P, of the forecast   [value²].
        visits: How many boxes to choose.
        noise_variance: σ_ε²   [value²].

    Examples:
        >>> visits_that_shrink_the_error(np.diag([1.0, 3.0, 2.0]), 2, 1.0).tolist()
        [False, True, True]
    """

    def error_removed(P: np.ndarray) -> np.ndarray:
        return (P**2).sum(axis=0) / (P.diagonal() + noise_variance)

    return _one_after_the_other(covariance, visits, noise_variance, error_removed)


def largest_error_bars(
    covariance: Float[np.ndarray, "cell cell"], visits: int, noise_variance: float
) -> Bool[np.ndarray, " cell"]:
    """The boxes with the largest variance, one after the other, each as if read.

    Examples:
        >>> pair = np.array([[4.0, 4.0, 0.0], [4.0, 4.1, 0.0], [0.0, 0.0, 1.0]])
        >>> largest_error_bars(pair, 2, 0.1).tolist()
        [False, True, True]
    """
    return _one_after_the_other(covariance, visits, noise_variance, np.diagonal)


def cycle_filter(
    readable: Float[np.ndarray, "run time cell"],
    noise: Float[np.ndarray, "run cell"],
    start: Covariances,
    model: SectionModel,
    policy: Policy,
) -> Cycled:
    """Forecast, choose the boxes, read them, and update, cycle after cycle.

    μ ← φ μ, P ← φ² P + Σ_η; then for each box j read
    μ ← μ + P_{:j} (y − μ_j) / s, P ← P − P_{:j} P_{:j}ᵀ / s, with s = P_jj + σ_ε²

    Args:
        readable: What a visit would read in each box, about the model's mean   [value].
        noise: σ, of each box   [value].
        start: P before the first cycle   [value²].
        model: The filter's model.
        policy: Which boxes to read.

    Returns:
        The moments of every cycle, and how surprised the filter was.
    """
    runs, cycles, cells = readable.shape
    every = np.arange(runs)
    model_noise = model.model_noise(noise)
    mean, covariance = np.zeros((runs, cells)), start.copy()
    forecast, means, variances = (np.empty(readable.shape) for _ in range(3))
    surprise, visited = np.zeros((runs, cycles)), []
    for t in range(cycles):
        mean = model.memory * mean
        covariance = model.memory**2 * covariance + model_noise
        forecast[:, t] = mean
        boxes = policy(t, covariance)
        for j in boxes.T:
            column = covariance[every, :, j]
            spread = column[every, j] + model.noise_variance
            misfit = readable[every, t, j] - mean[every, j]
            mean = mean + column * (misfit / spread)[:, None]
            covariance = (
                covariance - column[:, :, None] * (column / spread[:, None])[:, None, :]
            )
            # −log 𝒩(r; 0, s); one box at a time, the terms add up to the cycle's
            surprise[:, t] += 0.5 * (misfit**2 / spread + np.log(2.0 * np.pi * spread))
        visited.append(boxes)
        means[:, t] = mean
        variances[:, t] = np.diagonal(covariance, axis1=1, axis2=2)
    return Cycled(np.stack(visited, axis=1), forecast, means, variances, surprise)
