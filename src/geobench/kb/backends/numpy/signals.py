"""A series read so often that its readings are taken as one signal, smoothed by the
equations of its estimate in continuous time, as the knowledge base states them."""

from __future__ import annotations

import numpy as np
from jaxtyping import Float

from geobench.kb.backends.numpy.series import ExponentialCovariance


def continuous_time_smoother(
    times: Float[np.ndarray, " time"],
    values: Float[np.ndarray, " time"],
    prior: ExponentialCovariance,
) -> tuple[Float[np.ndarray, " time"], Float[np.ndarray, " time"]]:
    """The series at each reading given all of them, by stepping rates of change.

    dm/dt = −m / τ + (P / r)(y − m), dP/dt = −2P / τ + q − P² / r, from m = 0, P = s²;
    back, dμ/dt = −μ / τ + (q / P)(μ − m), dv/dt = 2 (q / P − 1 / τ) v − q, with
    r = σ_ε² Δ and q = 2 s² / τ, each from reading to reading by Heun's rule

    Args:
        times: t, evenly spaced and in order.
        values: y, with no gaps.
        prior: The covariance, its mean and the noise.

    Returns:
        The mean, and the variance of the series itself (without the reading error).

    Examples:
        >>> prior = ExponentialCovariance(1.0, 1.0, 1.0, 400.0)
        >>> mean, _ = continuous_time_smoother(np.arange(50) / 100, np.ones(50), prior)
        >>> bool(np.allclose(mean, 1.0))
        True
    """
    spacing = float(times[1] - times[0])
    scale = prior.time_scale
    noise = prior.noise_variance * spacing
    gain = 2.0 * prior.variance / scale
    signal = values - prior.mean

    def ahead(m: float, p: float, y: float) -> tuple[float, float]:
        return -m / scale + p / noise * (y - m), -2.0 * p / scale + gain - p**2 / noise

    def back(mu: float, v: float, m: float, p: float) -> tuple[float, float]:
        return (
            -mu / scale + gain / p * (mu - m),
            2.0 * (gain / p - 1.0 / scale) * v - gain,
        )

    count = times.size
    filtered, spread = np.empty(count), np.empty(count)
    filtered[0], spread[0] = 0.0, prior.variance
    for k in range(count - 1):
        m, p = filtered[k], spread[k]
        # Heun's rule: the mean of the rates at the two ends of the step
        first = ahead(m, p, signal[k])
        second = ahead(m + spacing * first[0], p + spacing * first[1], signal[k + 1])
        filtered[k + 1] = m + 0.5 * spacing * (first[0] + second[0])
        spread[k + 1] = p + 0.5 * spacing * (first[1] + second[1])
    mean, variance = filtered.copy(), spread.copy()
    for k in range(count - 1, 0, -1):
        mu, v = mean[k], variance[k]
        first = back(mu, v, filtered[k], spread[k])
        second = back(
            mu - spacing * first[0],
            v - spacing * first[1],
            filtered[k - 1],
            spread[k - 1],
        )
        mean[k - 1] = mu - 0.5 * spacing * (first[0] + second[0])
        variance[k - 1] = v - 0.5 * spacing * (first[1] + second[1])
    return prior.mean + mean, variance
