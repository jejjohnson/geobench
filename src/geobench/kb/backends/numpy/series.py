"""Filling the gaps of one series and following it, written in NumPy as the knowledge
base's notation states them, and the fit and the dense check the bench needs beside the
first.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from jaxtyping import Float
from scipy import linalg, optimize, signal


@dataclasses.dataclass(frozen=True)
class ExponentialCovariance:
    """k(t, t′) = s² exp(−|t − t′| / τ) about a mean, read with white noise.

    Args:
        mean: The mean of the series   [value].
        variance: s²   [value²].
        time_scale: τ   [d].
        noise_variance: σ_ε², of the reading error   [value²].
    """

    mean: float
    variance: float
    time_scale: float
    noise_variance: float


@dataclasses.dataclass(frozen=True)
class Filtered:
    """The forward pass: moments before and after each time's reading."""

    forecast_mean: Float[np.ndarray, " time"]
    forecast_variance: Float[np.ndarray, " time"]
    mean: Float[np.ndarray, " time"]
    variance: Float[np.ndarray, " time"]
    decay: Float[np.ndarray, " time"]
    log_likelihood: float


def kalman_filter(
    times: Float[np.ndarray, " time"],
    values: Float[np.ndarray, " time"],
    prior: ExponentialCovariance,
) -> Filtered:
    """The state at each time given the readings up to it.

    m⁻ = a m, P⁻ = a² P + s² (1 − a²);  m = m⁻ + G (y − m⁻), P = (1 − G) P⁻, with
    a = exp(−Δ / τ) and G = P⁻ / (P⁻ + σ_ε²), or 0 where nothing was read

    Args:
        times: t, in order, one per state   [d].
        values: y, NaN where nothing was read   [value].
        prior: The covariance, its mean and the noise.

    Returns:
        The moments about the prior's mean, and log p(y).

    Examples:
        >>> prior = ExponentialCovariance(0.0, 1.0, 5.0, 0.0)
        >>> out = kalman_filter(np.array([0.0, 1.0]), np.array([2.0, np.nan]), prior)
        >>> bool(np.isclose(out.mean[1], 2.0 * np.exp(-0.2)))
        True
    """
    decay = np.exp(-np.diff(times, prepend=times[0]) / prior.time_scale)
    # the first state is drawn from the stationary distribution
    decay[0] = 0.0
    anomalies = (values - prior.mean).tolist()
    count = times.size
    forecast_mean, forecast_variance = np.empty(count), np.empty(count)
    filtered_mean, filtered_variance = np.empty(count), np.empty(count)
    mean, variance, log_likelihood = 0.0, prior.variance, 0.0
    for k, (kept, anomaly) in enumerate(zip(decay.tolist(), anomalies, strict=True)):
        mean = kept * mean
        variance = kept**2 * variance + prior.variance * (1.0 - kept**2)
        forecast_mean[k], forecast_variance[k] = mean, variance
        # NaN is the one number that differs from itself
        if anomaly == anomaly:
            spread = variance + prior.noise_variance
            surprise = anomaly - mean
            gain = variance / spread
            mean += gain * surprise
            variance *= 1.0 - gain
            log_likelihood -= 0.5 * (np.log(2 * np.pi * spread) + surprise**2 / spread)
        filtered_mean[k], filtered_variance[k] = mean, variance
    return Filtered(
        forecast_mean,
        forecast_variance,
        filtered_mean,
        filtered_variance,
        decay,
        float(log_likelihood),
    )


def kalman_smoother(
    times: Float[np.ndarray, " time"],
    values: Float[np.ndarray, " time"],
    prior: ExponentialCovariance,
) -> tuple[Float[np.ndarray, " time"], Float[np.ndarray, " time"]]:
    """The series at each time given every reading, before and after it.

    μ_k = m_k + J (μ_{k+1} − m⁻_{k+1}), v_k = P_k + J² (v_{k+1} − P⁻_{k+1}), with
    J = a_{k+1} P_k / P⁻_{k+1}

    Args:
        times: t, in order   [d].
        values: y, NaN where nothing was read   [value].
        prior: The covariance, its mean and the noise.

    Returns:
        The mean, and the variance of the series itself (without the reading error).

    Examples:
        >>> prior = ExponentialCovariance(0.0, 1.0, 5.0, 1e-9)
        >>> readings = np.array([1.0, np.nan, 1.0])
        >>> mean, _ = kalman_smoother(np.arange(3.0), readings, prior)
        >>> bool(mean[1] < 1.0)
        True
    """
    passed = kalman_filter(times, values, prior)
    mean, variance = passed.mean.copy(), passed.variance.copy()
    for k in range(times.size - 2, -1, -1):
        after = k + 1
        back = (
            passed.decay[after] * passed.variance[k] / passed.forecast_variance[after]
        )
        mean[k] += back * (mean[after] - passed.forecast_mean[after])
        variance[k] += back**2 * (variance[after] - passed.forecast_variance[after])
    return prior.mean + mean, variance


def smoother_paths(
    times: Float[np.ndarray, " time"],
    values: Float[np.ndarray, " time"],
    prior: ExponentialCovariance,
    count: int,
    rng: np.random.Generator,
) -> Float[np.ndarray, "draw time"]:
    """Whole series drawn given every reading, from the last time back to the first.

    x_K ~ N(m_K, P_K), then x_k = m_k + J (x_{k+1} − m⁻_{k+1}) + √(P_k − J² P⁻_{k+1}) ε,
    with J as in ``kalman_smoother``, whose mean and variance the draws have.

    Args:
        times: t, in order   [d].
        values: y, NaN where nothing was read   [value].
        prior: The covariance, its mean and the noise.
        count: How many series to draw.
        rng: Gives ε.

    Returns:
        The series itself, without the reading error.
    """
    passed = kalman_filter(times, values, prior)
    paths = rng.standard_normal((count, times.size))
    paths[:, -1] = passed.mean[-1] + np.sqrt(passed.variance[-1]) * paths[:, -1]
    for k in range(times.size - 2, -1, -1):
        after = k + 1
        forecast = passed.forecast_variance[after]
        back = passed.decay[after] * passed.variance[k] / forecast
        # P_k − J² P⁻ is zero where a perfect reading fixes the state
        left = max(passed.variance[k] - back**2 * forecast, 0.0)
        ahead = paths[:, after] - passed.forecast_mean[after]
        paths[:, k] = passed.mean[k] + back * ahead + np.sqrt(left) * paths[:, k]
    return prior.mean + paths


def gaussian_process(
    times: Float[np.ndarray, " time"],
    values: Float[np.ndarray, " time"],
    prior: ExponentialCovariance,
) -> tuple[Float[np.ndarray, " time"], Float[np.ndarray, " time"]]:
    """The same posterior as the smoother's, from the dense kernel matrix.

    μ_* = K_*X (K_XX + σ_ε² I)⁻¹ y, v_* = s² − diag(K_*X (K_XX + σ_ε² I)⁻¹ K_X*)

    Written without the recursion, so that it can check it; cubic in the readings.
    """
    seen = np.isfinite(values)
    kernel = prior.variance * np.exp(
        -np.abs(np.subtract.outer(times, times[seen])) / prior.time_scale
    )
    gram = kernel[seen] + prior.noise_variance * np.eye(int(seen.sum()))
    factor = linalg.cho_factor(gram, lower=True)
    mean = prior.mean + kernel @ linalg.cho_solve(factor, values[seen] - prior.mean)
    solved = linalg.cho_solve(factor, kernel.T)
    variance = prior.variance - np.sum(kernel * solved.T, axis=1)
    return mean, variance


def fit_covariance(
    times: Float[np.ndarray, " time"],
    values: Float[np.ndarray, " time"],
    *,
    time_scale: tuple[float, float, float],
    variance_share: tuple[float, float, float],
    noise_share: tuple[float, float, float],
) -> ExponentialCovariance:
    """The s², τ and σ_ε² that make the readings most likely, the mean held at theirs.

    Without limits the search can run off to a random walk (s² and τ without end) when
    the readings carry almost no noise.

    Args:
        times: t, in order   [d].
        values: y, NaN where nothing was read   [value].
        time_scale: Where the search for τ starts, and its limits   [d].
        variance_share: The same for s², as a share of the variance of the readings.
        noise_share: The same for σ_ε², as a share of the variance of the readings.

    Returns:
        The fitted covariance.

    Raises:
        RuntimeError: If the search does not converge.
    """
    mean, spread = float(np.nanmean(values)), float(np.nanvar(values))

    def prior_of(logs: np.ndarray) -> ExponentialCovariance:
        share, scale, noise = (float(value) for value in np.exp(logs))
        return ExponentialCovariance(mean, share * spread, scale, noise * spread)

    searched = np.log([variance_share, time_scale, noise_share])
    found = optimize.minimize(
        lambda logs: -kalman_filter(times, values, prior_of(logs)).log_likelihood,
        searched[:, 0],
        method="L-BFGS-B",
        bounds=searched[:, 1:],
    )
    if not found.success:
        raise RuntimeError(f"the covariance fit did not converge: {found.message}")
    return prior_of(found.x)


def exponential_smoothing(
    series: Float[np.ndarray, " time"], alpha: float
) -> Float[np.ndarray, " time"]:
    """s_t = α x_t + (1 − α) s_{t−1}, from s_0 = x_0.

    Args:
        series: x, with no gap   [value].
        alpha: α, the weight on the newest value.

    Examples:
        >>> exponential_smoothing(np.array([4.0, 0.0, 0.0]), 0.5).tolist()
        [4.0, 2.0, 1.0]
    """
    if series.size == 0:
        return series
    before = [(1.0 - alpha) * series[0]]
    return signal.lfilter([alpha], [1.0, alpha - 1.0], series, zi=before)[0]
